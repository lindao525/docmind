"""Real local HTTP, TLS/authorization and persistent keyword retrieval checks."""

import json
import socket
import ssl
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

import httpx2
from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.embeddings.budget import embedding_cost, micro_cny
from app.evaluation.artifacts import read_json, write_json
from app.keywords.opensearch import OpenSearchStore
from scripts.build_evaluation_dataset import ROOT
from scripts.verify_persistence import read, server
from scripts.verify_retrieval import check_evidence


def post(base, path, payload):
    request = Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def security(settings):
    context = ssl.create_default_context(cafile=settings.opensearch_ca_file)
    credentials = (settings.opensearch_username, settings.opensearch_password.get_secret_value())
    admin_context = ssl.create_default_context(cafile=settings.opensearch_ca_file)
    certificates = ROOT / "data/opensearch/certs"
    admin_context.load_cert_chain(certificates / "admin.pem", certificates / "admin-key.pem")
    # Real existing test data outside docmind_* proves index authorization rather
    # than merely observing that a nonexistent index cannot be read.
    probe_index = "docmindpermission_test_" + uuid4().hex
    assert not probe_index.startswith("docmind_")
    with httpx2.Client(verify=admin_context, trust_env=False, timeout=30) as admin:
        created = admin.put(
            settings.opensearch_url + "/" + probe_index,
            json={"settings": {"number_of_shards": 1, "number_of_replicas": 0}},
        )
        assert created.status_code == 200
        try:
            inserted = admin.put(
                settings.opensearch_url + "/" + probe_index + "/_doc/probe?refresh=wait_for",
                json={"text": "fictional authorization probe"},
            )
            assert inserted.status_code == 201
            with httpx2.Client(verify=context, trust_env=False, timeout=20) as client:
                denied_search = client.get(
                    settings.opensearch_url + "/" + probe_index + "/_search", auth=credentials
                )
                assert denied_search.status_code == 403
                batch = client.post(
                    settings.opensearch_url + "/_mget",
                    auth=credentials,
                    json={"docs": [{"_index": probe_index, "_id": "probe"}]},
                )
                if batch.status_code != 403:
                    assert batch.status_code == 200
                    denied = batch.json()["docs"]
                    assert len(denied) == 1
                    assert denied[0]["error"]["type"] == "security_exception"
        finally:
            # Only this function's fresh, exact, project-owned test index.
            assert probe_index.startswith("docmindpermission_test_")
            assert admin.delete(settings.opensearch_url + "/" + probe_index).status_code == 200
    with httpx2.Client(verify=context, trust_env=False, timeout=20) as client:
        assert client.get(settings.opensearch_url).status_code == 401
        assert (
            client.get(
                settings.opensearch_url, auth=(settings.opensearch_username, "invalid")
            ).status_code
            == 401
        )
        assert (
            client.get(
                settings.opensearch_url + "/other_project_forbidden/_search",
                auth=credentials,
            ).status_code
            == 403
        )
    with socket.create_connection(("127.0.0.1", 19200), timeout=10) as connection:
        try:
            with context.wrap_socket(connection, server_hostname="invalid.example"):
                raise AssertionError("TLS must reject the incorrect hostname")
        except ssl.SSLCertVerificationError:
            pass
    store = OpenSearchStore(settings)
    try:
        store.check()
        health = store.request("GET", "_cluster/health")
        assert health["status"] in ("green", "yellow")
        version = store.request("GET", "")["version"]["number"]
    finally:
        store.close()
    return {
        "version": version,
        "tls_ca_and_hostname_verified": True,
        "incorrect_hostname_rejected": True,
        "anonymous_http_status": 401,
        "incorrect_password_http_status": 401,
        "outside_index_prefix_http_status": 403,
        "coordinating_mget_cannot_read_outside_prefix": True,
        "cluster_status": health["status"],
    }


def main():
    settings = Settings()
    assert settings.keyword_enabled
    assert 2 * embedding_cost(8192) <= micro_cny(settings.model_verification_budget_cny)
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(prior["run_dir"]) / "binding.json")
    item = binding["documents"]["travel-policy"]
    source = {key: item[key] for key in ("document_id", "chunk_set_id", "index_id")}
    payload = {
        "question": "出差住宿报销标准是什么？",
        "sources": [source],
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
    }
    report = {"status": "running", "security": security(settings), "responses": {}}
    target = ROOT / "data/lesson13-http-verification.json"
    write_json(target, report)
    allowed = {tuple(source[k] for k in ("document_id", "chunk_set_id", "index_id"))}
    quotes = 0
    with server(startup_timeout_seconds=90) as base:
        report["ready"] = json.loads(read(base, "/ready"))
        assert report["ready"]["keyword_store"] == "ok"
        for mode, kind in (("dense", "cosine"), ("keyword", "bm25"), ("hybrid", "rrf")):
            status, body = post(
                base, "/api/v1/retrieval/search", payload | {"retrieval_mode": mode}
            )
            assert status == 200, body
            assert body["status"] == "evidence" and body["score_kind"] == kind
            assert body["model_requests"] == (0 if mode == "keyword" else 1)
            quotes += check_evidence(base, body, allowed)
            report["responses"][mode] = body
            write_json(target, report)
        invalid = source | {"document_id": str(uuid4())}
        status, body = post(
            base,
            "/api/v1/retrieval/search",
            payload | {"sources": [invalid], "retrieval_mode": "hybrid"},
        )
        assert status == 404, body
        report["invalid_scope"] = body
        path = (
            f"/api/v1/documents/{source['document_id']}/chunk-sets/{source['chunk_set_id']}"
            f"/indexes/{source['index_id']}/keyword-index/reconcile"
        )
        status, rebuilt = post(base, path, {})
        assert status == 200 and rebuilt["state"] == "ready", rebuilt
        report["reconcile"] = rebuilt
    # A fresh application process must read the same persistent keyword publication.
    with server(startup_timeout_seconds=90) as base:
        status, body = post(
            base, "/api/v1/retrieval/search", payload | {"retrieval_mode": "keyword"}
        )
        assert status == 200 and body["model_requests"] == 0, body
        assert [e["text_sha256"] for e in body["evidence"]] == [
            e["text_sha256"] for e in report["responses"]["keyword"]["evidence"]
        ]
        quotes += check_evidence(base, body, allowed)
        report["after_application_restart"] = body
    request_ids = {UUID(value["request_id"]) for value in report["responses"].values()} | {
        UUID(report["invalid_scope"]["error"]["context"]["request_id"])
    }
    database = Database.for_local_cli(settings)
    try:
        with database.sessions() as session:
            rows = session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id.in_(request_ids))
            ).all()
            assert len(rows) == 2 and all(row.status == "succeeded" for row in rows)
            report["ledger"] = [
                {
                    "call_id": str(row.id),
                    "request_id": str(row.job_id),
                    "operation": row.operation,
                    "status": row.status,
                    "amount_micro_cny": row.amount_micro_cny,
                }
                for row in rows
            ]
    finally:
        database.close()
    report.update(status="verified", quote_slices_checked=quotes, new_model_calls=2)
    write_json(target, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("status", "security", "quote_slices_checked", "new_model_calls")
            }
        )
    )


if __name__ == "__main__":
    main()
