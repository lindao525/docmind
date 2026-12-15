"""Bound rich-format parsing in disposable processes with D-drive job files."""

import json
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.documents.parsed_types import ParsedDocument, ParsedSection, ParsingNotice, SourceLocation
from app.documents.parsing_errors import ParsingError

if TYPE_CHECKING:
    from app.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ParsingLimits:
    timeout_seconds: int = 20
    max_parallel: int = 2
    max_pages: int = 200
    max_sections: int = 5000
    max_chars: int = 1_000_000
    max_expanded_bytes: int = 32 * 1024 * 1024
    max_pdf_stream_bytes: int = 2 * 1024 * 1024
    max_zip_members: int = 2000

    @classmethod
    def from_settings(cls, settings: "Settings") -> "ParsingLimits":
        return cls(
            **{name: getattr(settings, f"parse_{name}") for name in cls.__dataclass_fields__}
        )


def decode_result(payload: dict) -> ParsedDocument:
    sections = []
    for item in payload["sections"]:
        item = dict(item)
        if item.get("source") is not None:
            item["source"] = SourceLocation(**item["source"])
        if item.get("table_rows") is not None:
            item["table_rows"] = tuple(tuple(row) for row in item["table_rows"])
        sections.append(ParsedSection(**item))
    return ParsedDocument(
        format=payload["format"],
        parser=payload["parser"],
        sections=tuple(sections),
        warnings=tuple(ParsingNotice(**warning) for warning in payload.get("warnings", [])),
    )


class ParserRunner:
    def __init__(
        self, limits: ParsingLimits, command_prefix: tuple[str, ...] | None = None
    ) -> None:
        self.limits = limits
        self.slots = threading.BoundedSemaphore(limits.max_parallel)
        self.command_prefix = command_prefix or (sys.executable, "-m", "app.documents.parse_worker")

    def run(self, kind: str, content: bytes) -> ParsedDocument:
        if not self.slots.acquire(blocking=False):
            raise ParsingError("parser_busy", "当前解析并发已达到上限，请稍后重试。", 503)
        directory = PROJECT_ROOT / "data" / "parse-jobs"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="job-", dir=directory) as temporary:
                job = Path(temporary).resolve()
                if not job.is_relative_to(directory.resolve()):
                    raise RuntimeError("Parser job must stay inside the configured workspace")
                (job / "input.bin").write_bytes(content)
                (job / "limits.json").write_text(json.dumps(asdict(self.limits)), encoding="utf-8")
                try:
                    process = subprocess.run(
                        [*self.command_prefix, kind, str(job)],
                        cwd=PROJECT_ROOT,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=self.limits.timeout_seconds,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                    )
                except subprocess.TimeoutExpired as exc:
                    # subprocess.run kills and waits for the child before returning this error.
                    raise ParsingError(
                        "parse_timeout", "文档解析超过当前时限，未返回部分结果。"
                    ) from exc
                result_path = job / "result.json"
                if process.returncode or not result_path.is_file():
                    raise ParsingError(
                        "parser_worker_failed", "解析进程异常退出，请检查服务状态。", 503
                    )
                maximum = self.limits.max_expanded_bytes * 2
                if result_path.stat().st_size > maximum:
                    raise ParsingError("document_resource_limit", "解析输出超过当前资源预算。")
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                if "error" in payload:
                    error = payload["error"]
                    raise ParsingError(
                        error["code"], error["message"], error.get("status_code", 422)
                    )
                return decode_result(payload["document"])
        finally:
            self.slots.release()


class IsolatedParser:
    def __init__(self, kind: str, runner: ParserRunner) -> None:
        self.extensions = (f".{kind}",)
        self.kind = kind
        self.runner = runner

    def parse(self, content: bytes) -> ParsedDocument:
        # A ZIP needs at least its 22-byte end record. Reject impossible OOXML
        # containers before process startup; preserve the worker's OLE classification.
        if (
            self.kind == "docx"
            and len(content) < 22
            and not content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        ):
            raise ParsingError("invalid_docx", "文件不是有效的 DOCX 容器。")
        return self.runner.run(self.kind, content)


def main() -> None:
    from app.documents.rich_formats import parse_docx, parse_pdf

    kind, directory = sys.argv[1:]
    job = Path(directory)
    limits = ParsingLimits(**json.loads((job / "limits.json").read_text(encoding="utf-8")))
    try:
        content = (job / "input.bin").read_bytes()
        parser = {"pdf": parse_pdf, "docx": parse_docx}[kind]
        payload = {"document": asdict(parser(content, limits))}
    except ParsingError as exc:
        payload = {"error": {"code": exc.code, "message": str(exc), "status_code": exc.status_code}}
    (job / "result.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
