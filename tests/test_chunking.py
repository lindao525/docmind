"""Chunk invariants: bounded text, exact source spans, coverage and deterministic identity."""

import random
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import (
    ChunkEngine,
    chunk_set_identity,
    clean_text,
    markdown_ranges,
    split_ranges,
)
from app.documents.models import SectionContent, SectionSource
from app.errors import APIError


def build(sections, *, kind="text", size=80, overlap=8, heading=True, header_rows=1, maximum=5000):
    policy = ChunkPolicy(
        max_chars=size,
        overlap_chars=overlap,
        include_heading=heading,
        table_header_rows=header_rows,
    )
    identifier = chunk_set_identity(UUID(int=1), "a" * 64, policy)
    return ChunkEngine(policy, maximum).build(identifier, sections, kind)


def verify_quotes(chunks, sections):
    covered = [set() for _ in sections]
    for chunk in chunks:
        assert chunk.char_count == len(chunk.text)
        assert chunk.body_text.strip()
        assert (
            chunk.text
            == (chunk.context_text + "\n\n" if chunk.context_text else "") + chunk.body_text
        )
        assert chunk.citations
        for citation in chunk.citations:
            original = sections[citation.section_index - 1].text
            assert 0 <= citation.start_char < citation.end_char <= len(original)
            source = (
                original[citation.start_char : citation.end_char]
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
            quoted = chunk.text[citation.chunk_start_char : citation.chunk_end_char]
            assert source == quoted, (source, quoted, citation)
            covered[citation.section_index - 1].update(
                range(citation.start_char, citation.end_char)
            )
    for index, section in enumerate(sections):
        for position, char in enumerate(section.text):
            if not char.isspace() and not (position == 0 and char == "\ufeff"):
                assert position in covered[index], (index, position, char)


def test_cleaning_keeps_indentation_and_exact_crlf_mapping() -> None:
    original = "\ufeff \r\n    code  \r\n下一行\r\n \r\n"
    cleaned = clean_text(original)
    assert cleaned.text == "    code  \n下一行"
    for start in range(len(cleaned.text)):
        for end in range(start + 1, len(cleaned.text) + 1):
            raw = original[cleaned.original_boundary(start) : cleaned.original_boundary(end)]
            assert raw.replace("\r\n", "\n").replace("\r", "\n") == cleaned.text[start:end]


@pytest.mark.parametrize(
    "text",
    [
        "中文。" * 90,
        "a" * 271,
        "  code\n    next\n" * 30,
        "\ufeff\nAlpha\r\nBeta\rGamma\n" * 12,
        "A" + " " * 400 + "Z",
    ],
)
def test_windows_preserve_nonblank_content_and_source_locations(text) -> None:
    sections = [SectionContent(text=text)]
    chunks, _ = build(sections)
    assert max(chunk.char_count for chunk in chunks) <= 80
    verify_quotes(chunks, sections)


def test_same_heading_paragraphs_pack_but_different_headings_do_not() -> None:
    sections = [
        SectionContent(
            text="第一段", heading="住宿", source=SectionSource(kind="paragraph", index=1)
        ),
        SectionContent(
            text="第二段", heading="住宿", source=SectionSource(kind="paragraph", index=2)
        ),
        SectionContent(
            text="第三段", heading="材料", source=SectionSource(kind="paragraph", index=3)
        ),
    ]
    chunks, _ = build(sections)
    assert len(chunks) == 2
    assert chunks[0].body_text == "第一段\n\n第二段"
    assert {citation.section_index for citation in chunks[0].citations} == {1, 2}
    verify_quotes(chunks, sections)


def test_pdf_page_boundary_stays_explicit() -> None:
    sections = [
        SectionContent(text="Page one", page_number=1),
        SectionContent(text="Page three", page_number=3),
    ]
    chunks, _ = build(sections, kind="pdf")
    assert len(chunks) == 2
    assert [chunk.citations[0].page_number for chunk in chunks] == [1, 3]
    verify_quotes(chunks, sections)


def test_markdown_headings_ignore_fenced_code_and_preserve_original_positions() -> None:
    text = (
        "# Rules\nIntro\n## Lodging\n500 元\n```python\n# not a heading\n```\n## Receipts\nInvoice"
    )
    headings = [heading for _, _, heading in markdown_ranges(text, None)]
    assert headings == ["Rules", "Rules / Lodging", "Rules / Receipts"]
    sections = [SectionContent(text=text)]
    chunks, _ = build(sections, kind="markdown", size=120)
    assert len(chunks) == 3
    verify_quotes(chunks, sections)


def table_section(rows, heading="住宿"):
    return SectionContent(
        text="\n".join("\t".join(row) for row in rows),
        table_rows=rows,
        heading=heading,
        source=SectionSource(kind="table", index=5),
    )


def test_table_chunks_repeat_header_and_preserve_row_spans() -> None:
    rows = [["城市", "上限"]] + [[f"地区{i}", f"{i}00 元"] for i in range(12)]
    sections = [table_section(rows)]
    chunks, notices = build(sections, size=50, overlap=0)
    assert len(chunks) > 1
    assert notices[0].code == "table_header_assumption"
    for chunk in chunks:
        assert "城市\t上限" in chunk.context_text
        assert chunk.char_count <= 50
        assert chunk.citations[0].role == "table_header"
        assert chunk.citations[0].table_row_start == 0
        assert all(citation.table_row_start is not None for citation in chunk.citations)
    verify_quotes(chunks, sections)


def test_oversized_row_splits_without_losing_cells_and_keeps_header() -> None:
    sections = [table_section([["name", "rule"], ["item", "限制说明" * 80]])]
    chunks, notices = build(sections, size=64, overlap=0)
    assert len(chunks) > 2
    assert "table_row_split" in {notice.code for notice in notices}
    assert all("name\trule" in chunk.context_text for chunk in chunks)
    verify_quotes(chunks, sections)


@pytest.mark.parametrize("rows", [[["Header"]], [["Header"], [""]], [["H1", "H2"], ["", ""]]])
def test_header_only_tables_are_not_dropped(rows) -> None:
    sections = [table_section(rows)]
    chunks, _ = build(sections, size=64, overlap=0)
    verify_quotes(chunks, sections)
    assert "Header" in chunks[0].text or "H1" in chunks[0].text


def test_explicit_zero_header_policy_does_not_invent_headers() -> None:
    sections = [table_section([["data", "value"], ["other", "123"]])]
    chunks, notices = build(sections, header_rows=0)
    assert not notices
    assert all(citation.role == "body" for chunk in chunks for citation in chunk.citations)
    verify_quotes(chunks, sections)


def test_header_policy_does_not_silently_clamp_row_count() -> None:
    with pytest.raises(APIError) as error:
        build([table_section([["One row"]])], header_rows=2)
    assert error.value.code == "table_header_count_invalid"


@pytest.mark.parametrize("size,overlap", [(64, 64), (64, 65), (0, 0), (64, -1)])
def test_invalid_policies_rejected(size, overlap) -> None:
    with pytest.raises(ValidationError):
        ChunkPolicy(max_chars=size, overlap_chars=overlap)


def test_context_and_effective_overlap_fail_instead_of_silent_truncation() -> None:
    with pytest.raises(APIError) as error:
        build([SectionContent(text="Body", heading="x" * 80)], size=64)
    assert error.value.code == "chunk_context_too_large"
    with pytest.raises(APIError) as error:
        build([SectionContent(text="Body" * 80, heading="x" * 48)], size=64, overlap=20)
    assert error.value.code == "chunk_overlap_exceeds_body_budget"


def test_chunk_count_budget_and_empty_document_are_explicit() -> None:
    with pytest.raises(APIError) as error:
        build([SectionContent(text="a" * 500)], size=64, maximum=1)
    assert error.value.code == "chunk_count_limit"
    with pytest.raises(APIError) as error:
        build([SectionContent(text=" \n\t")])
    assert error.value.code == "no_chunkable_text"


def test_stable_ids_are_scoped_to_input_policy_and_document() -> None:
    policy = ChunkPolicy()
    document = uuid4()
    original = chunk_set_identity(document, "a" * 64, policy)
    assert chunk_set_identity(document, "a" * 64, policy) == original
    assert chunk_set_identity(uuid4(), "a" * 64, policy) != original
    assert chunk_set_identity(document, "b" * 64, policy) != original
    assert chunk_set_identity(document, "a" * 64, ChunkPolicy(max_chars=900)) != original
    section = [SectionContent(text="A sentence. " * 60)]
    engine = ChunkEngine(policy)
    first, _ = engine.build(original, section, "text")
    second, _ = engine.build(original, section, "text")
    assert first == second
    assert len({chunk.id for chunk in first}) == len(first)


def test_seeded_mixed_text_invariants() -> None:
    rng = random.Random(20261023)
    alphabet = "中文alpha  。！\n\t\r123"
    for _ in range(45):
        sections = [
            SectionContent(text="".join(rng.choice(alphabet) for _ in range(rng.randint(80, 400))))
        ]
        chunks, _ = build(sections, size=rng.randint(32, 96), overlap=rng.randint(0, 8))
        verify_quotes(chunks, sections)


def test_splitter_has_progress_and_bounded_windows() -> None:
    ranges = list(split_ranges("x" * 201, 32, 8))
    assert ranges[0] == (0, 32)
    assert ranges[-1][1] == 201
    assert all(0 < end - start <= 32 for start, end in ranges)
    assert all(a < b for (a, _), (b, _) in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("field,value", [("max_output_chars", 100), ("max_citations", 1)])
def test_total_output_budget_rejects_excessive_expansion(field, value) -> None:
    engine = ChunkEngine(ChunkPolicy(max_chars=64, overlap_chars=32), **{field: value})
    with pytest.raises(APIError) as error:
        engine.build(uuid4(), [SectionContent(text="text" * 100)], "text")
    assert error.value.code == "chunk_output_limit"
