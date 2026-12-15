"""Rich-format extraction executed only inside disposable parser worker processes."""

from importlib.metadata import version
from io import BytesIO
from typing import TYPE_CHECKING
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from lxml.etree import XMLSyntaxError

from app.documents.parsed_types import ParsedDocument, ParsedSection, ParsingNotice, SourceLocation
from app.documents.parsing_errors import ParsingError

if TYPE_CHECKING:
    from docx.table import Table

WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": WORD, "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def resource_limit(message: str) -> ParsingError:
    return ParsingError("document_resource_limit", message)


def _has_images(resources, seen=None, depth=0) -> bool:
    if depth > 4:
        return True  # Unresolved nested graphics should still be disclosed.
    seen = set() if seen is None else seen
    resources = resources.get_object() if hasattr(resources, "get_object") else resources
    xobjects = resources.get("/XObject", {})
    xobjects = xobjects.get_object() if hasattr(xobjects, "get_object") else xobjects
    for reference in xobjects.values():
        obj = reference.get_object()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if obj.get("/Subtype") == "/Image":
            return True
        if obj.get("/Subtype") == "/Form" and _has_images(
            obj.get("/Resources", {}), seen, depth + 1
        ):
            return True
    return False


def parse_pdf(content: bytes, limits) -> ParsedDocument:
    if not content.startswith(b"%PDF-"):
        raise ParsingError("invalid_pdf", "文件不包含有效的 PDF 签名。")
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(content), strict=True)
        if reader.is_encrypted:
            raise ParsingError("encrypted_pdf", "PDF 已加密；请提供有权访问的未加密版本。")
        if len(reader.pages) > limits.max_pages:
            raise resource_limit("PDF 页数超过当前解析预算。")
        sections, warnings = [], []
        expanded = characters = 0
        paints = {
            b"Do",
            b"S",
            b"s",
            b"f",
            b"f*",
            b"B",
            b"B*",
            b"b",
            b"b*",
            b"sh",
            b"Tj",
            b"TJ",
            b"'",
            b'"',
        }
        for number, page in enumerate(reader.pages, 1):
            stream = page.get_contents()
            stream_size = len(stream.get_data()) if stream is not None else 0
            expanded += stream_size
            if stream_size > limits.max_pdf_stream_bytes or expanded > limits.max_expanded_bytes:
                raise resource_limit("PDF 解压后的内容流超过当前解析预算。")
            text = (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n")
            images = _has_images(page.get("/Resources", {}))
            if not text.strip():
                drawing = stream is not None and any(op in paints for _, op in stream.operations)
                if images or drawing:
                    raise ParsingError(
                        "ocr_required",
                        f"PDF 第 {number} 页有可视内容但没有可提取文字，需要 OCR 或人工确认。",
                    )
                warnings.append(ParsingNotice("pdf_blank_page", "空白页未生成文本单元。", number))
                continue
            characters += len(text) + (2 if sections else 0)
            if characters > limits.max_chars or len(sections) >= limits.max_sections:
                raise resource_limit("PDF 提取的文字或来源单元超过当前解析预算。")
            if images:
                warnings.append(
                    ParsingNotice(
                        "pdf_images_not_ocr", "本页含图像资源，未识别其中的文字。", number
                    )
                )
            if "\ufffd" in text:
                warnings.append(
                    ParsingNotice(
                        "pdf_text_mapping_issue", "本页含替换字符，请核对字体映射与原文。", number
                    )
                )
            sections.append(
                ParsedSection(text=text, page_number=number, source=SourceLocation("page", number))
            )
        if not sections:
            raise ParsingError("empty_document", "PDF 中没有可用文字。")
        return ParsedDocument(
            "pdf", f"pypdf-{version('pypdf')}-page-v1", tuple(sections), tuple(warnings)
        )
    except ParsingError:
        raise
    except (
        PyPdfError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise ParsingError("invalid_pdf", "PDF 结构损坏或无法按当前规则解析。") from exc


def _preflight_docx(content: bytes, limits):
    if content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise ParsingError(
            "unsupported_docx_container", "文件可能是加密 DOCX 或旧版 DOC，请提供未加密的 DOCX。"
        )
    if not content.startswith(b"PK"):
        raise ParsingError("invalid_docx", "DOCX 必须是有效的 Office Open XML 包。")
    roots = {}
    with ZipFile(BytesIO(content)) as archive:
        members = archive.infolist()
        if (
            len(members) > limits.max_zip_members
            or sum(item.file_size for item in members) > limits.max_expanded_bytes
        ):
            raise resource_limit("DOCX 包成员数量或声明解压大小超过当前预算。")
        seen, total = set(), 0
        for item in members:
            name = item.filename
            normalized = name.lower()
            if (
                normalized in seen
                or "\\" in name
                or name.startswith("/")
                or ".." in name.split("/")
            ):
                raise ParsingError("invalid_docx", "DOCX 包含重复或不安全的成员路径。")
            seen.add(normalized)
            if item.flag_bits & 1:
                raise ParsingError("encrypted_docx", "DOCX 包含加密成员，请提供未加密版本。")
            if item.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
                raise ParsingError("invalid_docx", "DOCX 使用了不支持的压缩方式。")
            if "vbaproject" in normalized or normalized.startswith("word/activex/"):
                raise ParsingError(
                    "active_content_not_supported", "当前入口不接收包含宏或 ActiveX 的文档。"
                )
            if item.is_dir():
                continue
            is_xml = normalized.endswith((".xml", ".rels"))
            chunks = []
            with archive.open(item) as stream:
                while chunk := stream.read(64 * 1024):
                    total += len(chunk)
                    if total > limits.max_expanded_bytes:
                        raise resource_limit("DOCX 实际解压数据超过当前预算。")
                    if is_xml:
                        chunks.append(chunk)
            if is_xml:
                # Check every XML part before python-docx: no DTD or external entities.
                root = ElementTree.fromstring(
                    b"".join(chunks), forbid_dtd=True, forbid_entities=True, forbid_external=True
                )
                if name == "word/document.xml":
                    roots[name] = root
        if "[content_types].xml" not in seen or "word/document.xml" not in roots:
            raise ParsingError("invalid_docx", "DOCX 缺少必要的内容类型或正文部分。")
        main = roots["word/document.xml"]
        if main.tag != f"{{{WORD}}}document":
            raise ParsingError("invalid_docx", "DOCX 正文根结构无效。")
        return main, seen


def _heading_level(paragraph):
    direct = paragraph._p.xpath("./w:pPr/w:outlineLvl")
    if direct:
        value = int(direct[0].get(f"{{{WORD}}}val"))
        return value + 1 if value < 9 else None
    style, seen = paragraph.style, set()
    for _ in range(12):
        if style is None or style.style_id in seen:
            break
        seen.add(style.style_id)
        if style.style_id == "Title":
            return 0
        outline = style.element.xpath("./w:pPr/w:outlineLvl")
        if outline:
            value = int(outline[0].get(f"{{{WORD}}}val"))
            return value + 1 if value < 9 else None
        style = style.base_style
    return None


def _table_rows(table: "Table", limits, notices: dict, budget: list[int], depth=0):
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    if depth > 4:
        raise resource_limit("DOCX 嵌套表格深度超过当前预算。")
    output, seen, length = [], set(), 0
    for row in table.rows:
        values = [""] * row.grid_cols_before
        for cell in row.cells:
            budget[0] += 1
            if budget[0] > limits.max_sections * 20:
                raise resource_limit("DOCX 表格网格超过当前预算。")
            if cell._tc in seen:
                notices["docx_merged_cells_expanded"] = ParsingNotice(
                    "docx_merged_cells_expanded", "合并单元格按网格展开，保留值但不重建原始跨度。"
                )
            seen.add(cell._tc)
            texts = []
            for block in cell.iter_inner_content():
                if isinstance(block, Paragraph):
                    texts.append(block.text)
                elif isinstance(block, Table):
                    nested = _table_rows(block, limits, notices, budget, depth + 1)
                    texts.append("\n".join("\t".join(line) for line in nested))
                    notices["docx_nested_table_linearized"] = ParsingNotice(
                        "docx_nested_table_linearized",
                        "嵌套表格内容保留为父单元格文本，内部网格层级未重建。",
                    )
            value = "\n".join(texts)
            length += len(value)
            if length > limits.max_chars:
                raise resource_limit("DOCX 表格文字超过当前预算。")
            values.append(value)
        values.extend([""] * row.grid_cols_after)
        output.append(tuple(values))
    return tuple(output)


def parse_docx(content: bytes, limits) -> ParsedDocument:
    try:
        main, parts = _preflight_docx(content, limits)
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        if any(
            main.find(f".//w:{name}", NS) is not None
            for name in ("ins", "del", "moveFrom", "moveTo")
        ):
            raise ParsingError(
                "docx_revision_decision_required",
                "文档含修订；请明确接受或拒绝修订后的版本再导入。",
            )
        notices = {}
        checks = [
            (
                main.find(".//w:txbxContent", NS) is not None,
                "docx_textboxes_omitted",
                "文本框未纳入正文解析，请核对内容。",
            ),
            (
                main.find(".//w:sdt", NS) is not None,
                "docx_content_controls_omitted",
                "内容控件未纳入正文解析，请核对内容。",
            ),
            (
                main.find(".//w:altChunk", NS) is not None,
                "docx_altchunk_omitted",
                "外部格式内容块未纳入正文解析。",
            ),
            (
                main.find(".//w:instrText", NS) is not None,
                "docx_fields_not_evaluated",
                "未执行域计算，只读取已有正文缓存文字。",
            ),
            (
                any(
                    name.startswith(
                        (
                            "word/header",
                            "word/footer",
                            "word/footnotes",
                            "word/endnotes",
                            "word/comments",
                        )
                    )
                    for name in parts
                ),
                "docx_auxiliary_parts_omitted",
                "页眉、页脚、脚注、尾注或批注未纳入正文解析。",
            ),
        ]
        has_images = (
            main.find(".//a:blip", NS) is not None or main.find(".//w:pict", NS) is not None
        )
        if has_images:
            notices["docx_images_not_ocr"] = ParsingNotice(
                "docx_images_not_ocr", "文档含图片，未识别其中的文字。"
            )
        for present, code, message in checks:
            if present:
                notices[code] = ParsingNotice(code, message)
        document = Document(BytesIO(content))
        sections, headings, characters, table_budget = [], {}, 0, [0]
        for index, block in enumerate(document.iter_inner_content(), 1):
            if isinstance(block, Paragraph):
                text = block.text
                if not text.strip():
                    continue
                level = _heading_level(block)
                if level is not None:
                    headings = {key: value for key, value in headings.items() if key < level}
                    headings[level] = text
                heading = " / ".join(headings[key] for key in sorted(headings)) or None
                section = ParsedSection(
                    text=text,
                    heading=heading,
                    heading_level=level,
                    source=SourceLocation("paragraph", index),
                )
                if block._p.xpath("./w:pPr/w:numPr") or block.style.name.startswith("List "):
                    notices["docx_list_labels_not_rendered"] = ParsingNotice(
                        "docx_list_labels_not_rendered",
                        "列表正文已提取，自动编号和项目符号未重新计算。",
                    )
            elif isinstance(block, Table):
                rows = _table_rows(block, limits, notices, table_budget)
                text = "\n".join("\t".join(row) for row in rows)
                if not text.strip():
                    continue
                heading = " / ".join(headings[key] for key in sorted(headings)) or None
                section = ParsedSection(
                    text=text,
                    heading=heading,
                    source=SourceLocation("table", index),
                    table_rows=rows,
                )
            else:
                continue
            characters += len(section.text) + (2 if sections else 0)
            if characters > limits.max_chars or len(sections) >= limits.max_sections:
                raise resource_limit("DOCX 文字或来源单元超过当前预算。")
            sections.append(section)
        if not sections:
            if has_images:
                raise ParsingError("ocr_required", "DOCX 只有图片内容，需要 OCR 后才能导入文字。")
            raise ParsingError("empty_document", "DOCX 正文没有可用文字。")
        return ParsedDocument(
            "docx",
            f"python-docx-{version('python-docx')}-body-v1",
            tuple(sections),
            tuple(notices.values()),
        )
    except ParsingError:
        raise
    except DefusedXmlException as exc:
        raise ParsingError("unsafe_docx_xml", "DOCX XML 包含不允许的 DTD 或实体声明。") from exc
    except (
        BadZipFile,
        XMLSyntaxError,
        ElementTree.ParseError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        RecursionError,
        RuntimeError,
        EOFError,
    ) as exc:
        raise ParsingError("invalid_docx", "DOCX 包结构或正文损坏，无法解析。") from exc
