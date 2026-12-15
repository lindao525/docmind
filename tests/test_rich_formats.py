"""Parser quality, source fidelity and rejection behavior for real synthetic files."""

import sys
import time
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from app.config import Settings
from app.documents.models import ParsedDocument, ParsedSection
from app.documents.parse_worker import IsolatedParser, ParserRunner, ParsingLimits
from app.documents.parsing_errors import ParsingError
from app.documents.rich_formats import parse_docx, parse_pdf
from app.documents.storage import parsed_digest
from app.main import create_app
from scripts.build_document_samples import docx_bytes, pdf_bytes


@pytest.fixture(scope="module")
def limits():
    return ParsingLimits()


@pytest.mark.parametrize("content", [b"", b"PKbroken", b"PK" + b"x" * 19])
def test_impossible_docx_container_is_rejected_without_starting_worker(
    content, limits, monkeypatch
):
    runner = ParserRunner(limits)

    def unexpected_worker(*args):
        raise AssertionError("An impossible ZIP must be rejected before process startup")

    monkeypatch.setattr(runner, "run", unexpected_worker)
    with pytest.raises(ParsingError) as error:
        IsolatedParser("docx", runner).parse(content)
    assert error.value.code == "invalid_docx"


def save_docx(document) -> bytes:
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def rewrite_package(content: bytes, changes: dict[str, bytes]) -> bytes:
    stream = BytesIO()
    with ZipFile(BytesIO(content)) as original, ZipFile(stream, "w", ZIP_DEFLATED) as output:
        for item in original.infolist():
            output.writestr(item.filename, changes.get(item.filename, original.read(item)))
        for name, payload in changes.items():
            if name not in original.namelist():
                output.writestr(name, payload)
    return stream.getvalue()


def image_pdf(mixed=False, text_on_image=False) -> bytes:
    output = BytesIO()
    canvas = Canvas(output, invariant=1)
    if mixed:
        canvas.drawString(20, 700, "First page")
        canvas.showPage()
    canvas.drawImage(ImageReader(Image.new("RGB", (10, 10), "black")), 20, 500, 100, 100)
    if text_on_image:
        canvas.drawString(20, 700, "Caption")
    canvas.showPage()
    canvas.save()
    return output.getvalue()


def test_pdf_chinese_text_and_original_page_numbers(limits) -> None:
    parsed = parse_pdf(pdf_bytes(["住宿上限 500 元", "申请材料：发票"]), limits)
    assert [section.page_number for section in parsed.sections] == [1, 2]
    assert [section.source.index for section in parsed.sections] == [1, 2]
    assert "500 元" in parsed.sections[0].text
    assert "发票" in parsed.sections[1].text
    assert all(section.heading is None for section in parsed.sections)


def test_blank_page_does_not_renumber_later_evidence(limits) -> None:
    parsed = parse_pdf(pdf_bytes(["First", "", "Third"]), limits)
    assert [section.page_number for section in parsed.sections] == [1, 3]
    assert [(notice.code, notice.page_number) for notice in parsed.warnings] == [
        ("pdf_blank_page", 2)
    ]


@pytest.mark.parametrize("mixed", [False, True])
def test_image_only_page_requires_ocr_without_partial_success(limits, mixed) -> None:
    with pytest.raises(ParsingError) as error:
        parse_pdf(image_pdf(mixed=mixed), limits)
    assert error.value.code == "ocr_required"
    assert str(2 if mixed else 1) in str(error.value)


def test_images_with_text_are_disclosed(limits) -> None:
    parsed = parse_pdf(image_pdf(text_on_image=True), limits)
    assert "Caption" in parsed.text
    assert parsed.warnings[0].code == "pdf_images_not_ocr"


def test_encrypted_pdf_requires_authorized_unencrypted_input(limits) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("fixture-only", algorithm="RC4-128")
    output = BytesIO()
    writer.write(output)
    with pytest.raises(ParsingError) as error:
        parse_pdf(output.getvalue(), limits)
    assert error.value.code == "encrypted_pdf"


@pytest.mark.parametrize("content", [b"not pdf", b"%PDF-1.7", b"%PDF-1.7\n%%EOF"])
def test_corrupt_or_disguised_pdf(limits, content) -> None:
    with pytest.raises(ParsingError) as error:
        parse_pdf(content, limits)
    assert error.value.code == "invalid_pdf"


@pytest.mark.parametrize(
    "field,value", [("max_pages", 1), ("max_pdf_stream_bytes", 8), ("max_chars", 2)]
)
def test_pdf_resource_budgets(limits, field, value) -> None:
    with pytest.raises(ParsingError) as error:
        parse_pdf(pdf_bytes(["first page", "second page"]), replace(limits, **{field: value}))
    assert error.value.code == "document_resource_limit"


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_text_budget_includes_separators_between_source_units(limits, kind) -> None:
    if kind == "pdf":
        content, parser, exact = pdf_bytes(["A", "B"]), parse_pdf, 6
    else:
        document = Document()
        document.add_paragraph("A")
        document.add_paragraph("B")
        content, parser, exact = save_docx(document), parse_docx, 4
    assert len(parser(content, replace(limits, max_chars=exact)).text) == exact
    with pytest.raises(ParsingError) as error:
        parser(content, replace(limits, max_chars=exact - 1))
    assert error.value.code == "document_resource_limit"


def test_docx_body_order_headings_and_table_grid(limits) -> None:
    parsed = parse_docx(docx_bytes(), limits)
    assert len(parsed.sections) == 7
    assert [section.source.index for section in parsed.sections] == list(range(1, 8))
    assert parsed.sections[0].heading_level == 0
    table = parsed.sections[4]
    assert table.source.kind == "table"
    assert table.page_number is None
    assert table.heading == "示例员工报销制度 / 住宿费用"
    assert table.table_rows == (
        ("城市", "每日上限"),
        ("一线城市", "500 元"),
        ("其他城市", "350 元"),
    )
    assert parsed.text.index("500 元") < parsed.text.index("申请材料")
    assert parsed.sections[5].heading == "示例员工报销制度 / 申请材料"


def test_docx_auxiliary_stories_and_images_are_not_silently_omitted(limits) -> None:
    document = Document(BytesIO(docx_bytes()))
    document.sections[0].header.paragraphs[0].text = "Header note"
    document.add_paragraph("List item", style="List Bullet")
    picture = BytesIO()
    Image.new("RGB", (2, 2), "black").save(picture, format="PNG")
    picture.seek(0)
    document.add_picture(picture)
    parsed = parse_docx(save_docx(document), limits)
    codes = {warning.code for warning in parsed.warnings}
    assert {
        "docx_auxiliary_parts_omitted",
        "docx_images_not_ocr",
        "docx_list_labels_not_rendered",
    } <= codes
    assert "Header note" not in parsed.text
    assert "List item" in parsed.text


def test_nested_and_merged_tables_keep_text_and_report_layout_change(limits) -> None:
    document = Document()
    table = document.add_table(rows=1, cols=2)
    cell = table.cell(0, 0).merge(table.cell(0, 1))
    cell.text = "Merged"
    nested = cell.add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Nested evidence"
    parsed = parse_docx(save_docx(document), limits)
    assert "Nested evidence" in parsed.text
    assert {notice.code for notice in parsed.warnings} >= {
        "docx_nested_table_linearized",
        "docx_merged_cells_expanded",
    }


@pytest.mark.parametrize(
    "field,value",
    [("max_zip_members", 1), ("max_expanded_bytes", 32), ("max_sections", 1), ("max_chars", 2)],
)
def test_docx_resource_budgets(limits, field, value) -> None:
    with pytest.raises(ParsingError) as error:
        parse_docx(docx_bytes(), replace(limits, **{field: value}))
    assert error.value.code == "document_resource_limit"


@pytest.mark.parametrize(
    "content,code",
    [
        (b"not docx", "invalid_docx"),
        (b"PKbroken", "invalid_docx"),
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "unsupported_docx_container"),
    ],
)
def test_invalid_docx_containers(limits, content, code) -> None:
    with pytest.raises(ParsingError) as error:
        parse_docx(content, limits)
    assert error.value.code == code


def test_docx_dtd_and_external_entities_rejected_before_loading(limits) -> None:
    malicious = (
        b'<!DOCTYPE document [<!ENTITY leak SYSTEM "file:///not-read">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>&leak;</w:t></w:r></w:p></w:body></w:document>"
    )
    with pytest.raises(ParsingError) as error:
        parse_docx(rewrite_package(docx_bytes(), {"word/document.xml": malicious}), limits)
    assert error.value.code == "unsafe_docx_xml"


def test_docx_macros_rejected(limits) -> None:
    with pytest.raises(ParsingError) as error:
        parse_docx(rewrite_package(docx_bytes(), {"word/vbaProject.bin": b"fixture"}), limits)
    assert error.value.code == "active_content_not_supported"


def test_tracked_changes_require_a_business_version_decision(limits) -> None:
    with ZipFile(BytesIO(docx_bytes())) as archive:
        original = archive.read("word/document.xml")
    changed = original.replace(b"<w:body>", b'<w:body><w:ins w:id="1"><w:p/></w:ins>', 1)
    with pytest.raises(ParsingError) as error:
        parse_docx(rewrite_package(docx_bytes(), {"word/document.xml": changed}), limits)
    assert error.value.code == "docx_revision_decision_required"


def test_legacy_text_fingerprint_remains_compatible() -> None:
    legacy = (
        b'{"format":"markdown","parser":"utf8-text-v1",'
        b'"sections":[{"heading":null,"page_number":null,"text":"original text"}]}'
    )
    parsed = ParsedDocument("markdown", "utf8-text-v1", (ParsedSection(text="original text"),))
    assert parsed_digest(parsed) == sha256(legacy).hexdigest()


@pytest.mark.parametrize(
    "kind,build", [("pdf", lambda: pdf_bytes(["Preview 500"])), ("docx", docx_bytes)]
)
def test_real_worker_and_api_preview_contract(kind, build) -> None:
    settings = Settings(_env_file=None, storage_enabled=False)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/documents/preview", files={"file": (f"policy.{kind}", build())}
        )
    assert response.status_code == 200, response.text
    assert response.json()["format"] == kind
    assert response.json()["persisted"] is False
    assert response.json()["warnings"] == []


def test_worker_timeout_kills_waits_and_cleans_job_files(limits) -> None:
    runner = ParserRunner(
        replace(limits, timeout_seconds=1),
        command_prefix=(sys.executable, "-c", "import time; time.sleep(30)"),
    )
    started = time.monotonic()
    with pytest.raises(ParsingError) as error:
        runner.run("pdf", b"fixture")
    assert error.value.code == "parse_timeout"
    assert time.monotonic() - started < 8
    assert runner.slots.acquire(blocking=False)
    runner.slots.release()


def test_worker_failure_is_not_a_successful_partial_parse(limits) -> None:
    runner = ParserRunner(limits, command_prefix=(sys.executable, "-c", "raise SystemExit(3)"))
    with pytest.raises(ParsingError) as error:
        runner.run("docx", b"fixture")
    assert error.value.code == "parser_worker_failed"
    assert error.value.status_code == 503


def test_busy_worker_pool_rejects_instead_of_unbounded_queueing(limits) -> None:
    runner = ParserRunner(replace(limits, max_parallel=1))
    runner.slots.acquire()
    try:
        with pytest.raises(ParsingError) as error:
            runner.run("pdf", b"fixture")
        assert error.value.code == "parser_busy"
        assert error.value.status_code == 503
    finally:
        runner.slots.release()
