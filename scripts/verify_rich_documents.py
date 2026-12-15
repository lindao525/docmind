"""Real HTTP PDF/DOCX import and app-restart checks with D-drive evidence."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.verify_persistence import read, server, wait_for_storage

root = Path(__file__).resolve().parents[1]


def upload(base: str, route: str, filename: str, content: bytes) -> tuple[int, dict]:
    boundary = "docmind-rich-format-verification"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        + content
        + f"\r\n--{boundary}--\r\n".encode()
    )
    request = Request(
        base + route,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urlopen(request, timeout=40) as response:
        return response.status, json.load(response)


def main() -> None:
    wait_for_storage()
    reports = []
    snapshots = {}
    with server() as base:
        for kind in ("pdf", "docx"):
            filename = f"expense-policy.{kind}"
            original = (root / "examples" / filename).read_bytes()
            status, preview = upload(base, "/api/v1/documents/preview", filename, original)
            assert status == 200 and preview["persisted"] is False
            status, metadata = upload(base, "/api/v1/documents", filename, original)
            assert status == 201 and metadata["persisted"] is True
            prefix = f"/api/v1/documents/{metadata['id']}"
            content = json.loads(read(base, prefix + "/content"))
            assert "500" in content["text"]
            assert read(base, prefix + "/original") == original
            if kind == "pdf":
                assert [section["page_number"] for section in content["sections"]] == [1, 2]
            else:
                table = next(
                    section for section in content["sections"] if section["table_rows"] is not None
                )
                assert table["table_rows"][1] == ["一线城市", "500 元"]
            snapshots[kind] = (prefix, metadata, content, original)
            reports.append(
                {
                    "format": kind,
                    "document_id": metadata["id"],
                    "preview_http_status": 200,
                    "create_http_status": 201,
                    "size_bytes": len(original),
                    "section_count": metadata["section_count"],
                    "char_count": metadata["char_count"],
                    "parser": metadata["parser"],
                    "warnings": metadata["warnings"],
                    "original_sha256": sha256(original).hexdigest(),
                }
            )
        legacy = root / "data" / "lesson03-verification.json"
        legacy_verified = False
        if legacy.exists():
            previous = json.loads(legacy.read_text(encoding="utf-8"))
            try:
                data = read(base, f"/api/v1/documents/{previous['document_id']}/original")
                assert sha256(data).hexdigest() == previous["original_sha256"]
                legacy_verified = True
            except HTTPError as exc:
                if exc.code != 404:
                    raise
    with server() as base:
        for kind, (prefix, metadata, content, original) in snapshots.items():
            assert json.loads(read(base, prefix)) == metadata
            assert json.loads(read(base, prefix + "/content")) == content
            assert read(base, prefix + "/original") == original
    report = {
        "documents": reports,
        "application_restarted": True,
        "sources_and_warnings_unchanged": True,
        "original_bytes_unchanged": True,
        "legacy_lesson03_original_verified": legacy_verified,
    }
    path = root / "data" / "lesson04-verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    print("Verification APIs stopped; demo documents and development storage retained on D drive.")


if __name__ == "__main__":
    main()
