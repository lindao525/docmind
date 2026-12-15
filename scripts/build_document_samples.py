"""Generate synthetic rich-format parser fixtures and clearly labeled demo inputs."""

from io import BytesIO
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas


def pdf_bytes(pages: list[str]) -> bytes:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=A4, invariant=1)
    for text in pages:
        canvas.setFont("STSong-Light", 12)
        for index, line in enumerate(text.splitlines()):
            canvas.drawString(50, A4[1] - 60 - index * 22, line)
        canvas.showPage()
    canvas.save()
    return stream.getvalue()


def docx_bytes() -> bytes:
    document = Document()
    document.add_heading("示例员工报销制度", 0)
    document.add_paragraph("仅用于 DocMind 解析演示，不代表真实企业制度。")
    document.add_heading("住宿费用", 1)
    document.add_paragraph("审批通过后，按城市类别报销住宿费用。")
    table = document.add_table(rows=3, cols=2)
    values_by_row = [("城市", "每日上限"), ("一线城市", "500 元"), ("其他城市", "350 元")]
    for row, values in zip(table.rows, values_by_row, strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    document.add_heading("申请材料", 1)
    document.add_paragraph("提交发票、出差审批单和费用明细。")
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def main():
    directory = Path(__file__).resolve().parents[1] / "examples"
    directory.mkdir(exist_ok=True)
    (directory / "expense-policy.pdf").write_bytes(
        pdf_bytes(
            [
                "示例员工报销制度\n仅用于 DocMind 解析演示。\n"
                "住宿费用\n一线城市住宿上限为每日 500 元。",
                "申请材料\n员工需要提交发票、审批单和费用明细。",
            ]
        )
    )
    (directory / "expense-policy.docx").write_bytes(docx_bytes())
    print("Synthetic PDF and DOCX demo inputs written to the project examples directory.")


if __name__ == "__main__":
    main()
