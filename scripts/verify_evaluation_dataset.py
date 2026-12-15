"""Audit labels against the real parser, two chunk policies and live preview HTTP."""

import json
from uuid import NAMESPACE_URL, uuid4, uuid5

from app.config import Settings
from app.database import Database, DocumentRow, ModelCallRow
from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import ChunkEngine
from app.documents.models import SectionContent
from app.evaluation.alignment import align_evidence
from app.evaluation.dataset import load_release, summarize
from scripts.build_evaluation_dataset import DESTINATION, ROOT
from scripts.verify_embeddings import save
from scripts.verify_persistence import read, server


def chunk_document(release, document, max_chars):
    settings = Settings(_env_file=None)
    policy = ChunkPolicy(max_chars=max_chars, overlap_chars=4, include_heading=False)
    engine = ChunkEngine(
        policy,
        max_chunks=settings.chunk_max_chunks,
        max_output_chars=settings.chunk_max_output_chars,
        max_citations=settings.chunk_max_citations,
    )
    chunks, _ = engine.build(
        uuid5(NAMESPACE_URL, f"eval:{document.document_key}:{max_chars}"),
        [SectionContent(text=t) for t in release.sections[document.document_key]],
        "markdown",
    )
    return chunks


def main():
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    mappings = {}
    for size in (64, 160):
        chunks = {doc.document_key: chunk_document(release, doc, size) for doc in release.documents}
        total = 0
        for case in release.cases:
            selected = {k: chunks[k] for k in case.requested_documents}
            aligned = align_evidence(release, case, selected)
            assert all(e["fully_covered"] for e in aligned.values())
            total += len(aligned)
        mappings[str(size)] = {
            "evidence_labels_fully_covered": total,
            "total_chunks": sum(len(c) for c in chunks.values()),
        }
    settings = Settings()
    database = Database.for_local_cli(settings)
    from sqlalchemy import func, select

    def counts():
        with database.sessions() as session:
            return (
                session.scalar(select(func.count()).select_from(ModelCallRow)),
                session.scalar(select(func.count()).select_from(DocumentRow)),
            )

    before = counts()
    previews = []
    try:
        with server(startup_timeout_seconds=60) as base:
            from urllib.request import Request, urlopen

            for document in release.documents:
                raw = (DESTINATION / document.source_path).read_bytes()
                boundary = "evaluation-preview-" + uuid4().hex
                header = (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                    f'filename="{document.document_key}.md"\r\nContent-Type: text/markdown\r\n\r\n'
                ).encode()
                body = header + raw + f"\r\n--{boundary}--\r\n".encode()
                request = Request(
                    base + "/api/v1/documents/preview",
                    data=body,
                    headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
                )
                with urlopen(request, timeout=30) as response:
                    assert response.status == 200
                    preview = json.load(response)
                text = release.sections[document.document_key][0]
                assert preview["sha256"] == document.original_sha256
                assert preview["char_count"] == len(text)
                assert preview["preview"] == text[: settings.preview_chars]
                previews.append(
                    {
                        "document_key": document.document_key,
                        "http_status": 200,
                        "char_count": len(text),
                        "sha256": preview["sha256"],
                    }
                )
            assert json.loads(read(base, "/health"))["status"] == "ok"
        after = counts()
        assert before == after
    finally:
        database.close()
    report = summarize(release)
    report.update(
        status="verified",
        http_previews=previews,
        chunk_alignment=mappings,
        model_call_rows_added=after[0] - before[0],
        document_rows_added=after[1] - before[1],
        heldout_checks="structure/evidence only; no model execution or tuning",
        corpus_indexed=False,
        quality_metrics_computed=False,
    )
    save("lesson11-verification.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "http_previews"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
