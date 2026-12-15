"""Verify chunk versions, exact citations and restart persistence over real local HTTP."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

from scripts.verify_persistence import read, server, wait_for_storage
from scripts.verify_rich_documents import upload

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {"max_chars": 64, "overlap_chars": 8}


def post(base, route, values):
    request = Request(
        base + route, data=json.dumps(values).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=40) as response:
        return response.status, json.load(response)


def read_chunks(base, path):
    cursor, items = 0, []
    while True:
        page = json.loads(read(base, f"{path}/chunks?limit=2&after_ordinal={cursor}"))
        items.extend(page["items"])
        if page["next_after_ordinal"] is None:
            break
        cursor = page["next_after_ordinal"]
    return items


def verify_quotes(chunks, snapshot):
    count = 0
    for chunk in chunks:
        assert chunk["char_count"] == len(chunk["text"]) <= OPTIONS["max_chars"]
        for citation in chunk["citations"]:
            original = snapshot["sections"][citation["section_index"] - 1]["text"]
            raw = original[citation["start_char"] : citation["end_char"]]
            quoted = chunk["text"][citation["chunk_start_char"] : citation["chunk_end_char"]]
            assert raw.replace("\r\n", "\n").replace("\r", "\n") == quoted
            count += 1
    return count


def main():
    wait_for_storage()
    cases, snapshots = [], {}
    with server() as base:
        for extension in ("md", "pdf", "docx"):
            filename = f"expense-policy.{extension}"
            data = (ROOT / "examples" / filename).read_bytes()
            status, document = upload(base, "/api/v1/documents", filename, data)
            assert status == 201
            path = f"/api/v1/documents/{document['id']}/chunk-sets"
            status, created = post(base, path, OPTIONS)
            assert status == 201 and not created["reused"]
            info = created["chunk_set"]
            version_path = f"{path}/{info['id']}"
            status, reused = post(base, path, OPTIONS)
            assert status == 200 and reused["reused"] and reused["chunk_set"] == info
            source = json.loads(read(base, version_path + "/source"))
            chunks = read_chunks(base, version_path)
            assert len(chunks) == info["chunk_count"]
            assert [item["ordinal"] for item in chunks] == list(range(1, len(chunks) + 1))
            quotes = verify_quotes(chunks, source)
            status, alternative = post(base, path, {"max_chars": 96, "overlap_chars": 8})
            assert status == 201
            assert alternative["chunk_set"]["id"] != info["id"]
            listing = json.loads(read(base, path + "?limit=1"))
            assert listing["next_cursor"] is not None
            older = json.loads(read(base, path + "?limit=1&before=" + listing["next_cursor"]))
            assert older["items"][0]["id"] == info["id"]
            snapshots[extension] = (path, info, source, chunks)
            cases.append(
                {
                    "format": document["format"],
                    "document_id": document["id"],
                    "chunk_set_id": info["id"],
                    "alternative_chunk_set_id": alternative["chunk_set"]["id"],
                    "first_build_http_status": 201,
                    "same_policy_http_status": 200,
                    "chunk_count": len(chunks),
                    "quotes_verified": quotes,
                    "maximum_chunk_chars": max(item["char_count"] for item in chunks),
                    "warnings": info["warnings"],
                    "parse_warnings": info["parse_warnings"],
                }
            )
    with server() as base:
        for extension, (path, info, source, chunks) in snapshots.items():
            version = f"{path}/{info['id']}"
            assert json.loads(read(base, version)) == info
            assert json.loads(read(base, version + "/source")) == source
            assert read_chunks(base, version) == chunks
            status, reused = post(base, path, OPTIONS)
            assert status == 200 and reused["chunk_set"] == info
    report = {
        "policy_overrides": OPTIONS,
        "cases": cases,
        "application_restarted": True,
        "stable_versions_and_chunk_ids": True,
        "source_snapshots_unchanged": True,
        "all_citations_verified": True,
    }
    path = ROOT / "data" / "lesson05-verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    print("Verification APIs stopped; demo documents and chunk versions retained on D drive.")


if __name__ == "__main__":
    main()
