"""Real Keycloak code/PKCE and object authorization proof against loopback services.

Only fictional course data is imported. Credentials and tokens remain in memory;
the two new source indexes use the approved native embedding model and a guarded
D-drive cache. Historical evaluation runs are never rewritten.
"""

import base64
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx2
from dotenv import dotenv_values
from sqlalchemy import func, select

from app.access.context import AccessContext, access_scope
from app.config import Settings
from app.database import Database, DocumentRow, KnowledgeBaseMembershipRow, ModelCallRow
from app.documents.chunk_models import ChunkOptions
from app.documents.models import ParsedUpload
from app.documents.parsers import default_parsers
from app.documents.storage import DocumentStorage
from app.embeddings.budget import ModelBudget, embedding_cost, micro_cny
from app.embeddings.contracts import BatchLimits, EmbeddedItem, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding, make_profile
from app.embeddings.service import EmbeddingService
from app.evaluation.artifacts import read_json, write_json
from app.evaluation.dataset import load_release, sha256
from app.object_store import S3ObjectStore
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.keycloak_demo import authorization_code_login
from scripts.verify_persistence import server

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson17"
REPORT = DIRECTORY / "http-verification.json"
AUTHORIZATION_REPORT = DIRECTORY / "authorization-evaluation.json"
SOURCE_BINDINGS = DIRECTORY / "authorization-source-bindings.json"
VECTOR_CACHE = DIRECTORY / "authorization-source-vectors.json"
ROLES = ("admin", "editor", "reader", "outsider")


class VerificationError(RuntimeError):
    """Messages are implementation-owned and never contain response bodies or tokens."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def checkpoint(report, stage):
    report["stage"] = stage
    write_json(REPORT, report)


def call(client, base, path, *, token=None, payload=None, files=None, headers=None, method=None):
    request_headers = [] if headers is None else list(headers)
    if token is not None:
        request_headers.append(("Authorization", "Bearer " + token))
    response = client.request(
        method or ("POST" if payload is not None or files is not None else "GET"),
        base + path,
        headers=request_headers,
        json=payload,
        files=files,
    )
    try:
        body = response.json()
    except ValueError as exc:
        raise VerificationError("Application response is not JSON") from exc
    require(isinstance(body, dict | list), "Application response has an invalid JSON structure")
    return response.status_code, body, response.headers


def denied_record(status, response, expected):
    require(status == expected, "A denial probe returned an unexpected HTTP status")
    error = response.get("error", {})
    require(isinstance(error.get("code"), str), "A denial response lacks a stable error code")
    result = {"http_status": status, "error_code": error["code"]}
    context = error.get("context") or {}
    if context.get("request_id"):
        result["request_id"] = str(UUID(context["request_id"]))
    return result


def model_count(database):
    with database.sessions() as session:
        return session.scalar(select(func.count()).select_from(ModelCallRow))


def owner_scope(bindings, key):
    role = "outsider" if key == "borealis-budget" else "admin"
    kb = "borealis_general" if role == "outsider" else "board_private"
    user = bindings["users"][role]
    return AccessContext(
        principal_id=UUID(user["principal_id"]),
        organization_id=UUID(user["organization_id"]),
        knowledge_base_id=UUID(bindings["knowledge_bases"][kb]),
        default_knowledge_base_id=UUID(bindings["knowledge_bases"][kb]),
    )


def prepare_denied_sources(settings, database, bindings, release):
    """Create real, owner-readable indexes so refusal is not a missing-index artifact."""
    profile = make_profile(settings.model_api_host, settings.embedding_dimensions)
    header = {
        "dataset_release_sha256": release.release_sha256,
        "embedding_profile": profile.model_dump(),
        "purpose": "lesson17-authorization-only; not retrieval-quality-tuning",
    }
    state = read_json(SOURCE_BINDINGS) if SOURCE_BINDINGS.exists() else {**header, "documents": {}}
    require(all(state.get(k) == v for k, v in header.items()), "Source binding header changed")
    source_by_key = {item.document_key: item for item in release.documents}
    documents = DocumentStorage(database, S3ObjectStore(settings), default_parsers(settings))
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    prepared = {}
    try:
        for key in ("borealis-budget", "aurora-board-private"):
            source, scope = source_by_key[key], owner_scope(bindings, key)
            with access_scope(scope):
                saved = state["documents"].get(key)
                if saved is None:
                    filename = "lesson17-auth-" + key + ".md"
                    with database.sessions() as session:
                        rows = session.scalars(
                            select(DocumentRow).where(
                                DocumentRow.organization_id == scope.organization_id,
                                DocumentRow.knowledge_base_id == scope.knowledge_base_id,
                                DocumentRow.filename == filename,
                                DocumentRow.sha256 == source.original_sha256,
                            )
                        ).all()
                    require(len(rows) <= 1, "Authorization source imports are ambiguous")
                    if rows:
                        identifier = rows[0].id
                    else:
                        raw = (release.root / source.source_path).read_bytes()
                        require(
                            sha256(raw) == source.original_sha256, "Source original digest changed"
                        )
                        parsed = documents.parsers.find(".md").parse(raw)
                        upload = ParsedUpload(filename, raw, "text/markdown", parsed, sha256(raw))
                        identifier = documents.create(upload).id
                    saved = {
                        "document_id": str(identifier),
                        "original_sha256": source.original_sha256,
                    }
                    state["documents"][key] = saved
                    write_json(SOURCE_BINDINGS, state)
                did = UUID(saved["document_id"])
                metadata = documents.metadata(did)
                require(
                    metadata.sha256 == source.original_sha256
                    and metadata.organization_id == scope.organization_id
                    and metadata.knowledge_base_id == scope.knowledge_base_id,
                    "Authorization source ownership or original digest differs",
                )
                built = vectors.chunks.build(
                    did, ChunkOptions(max_chars=800, overlap_chars=100, include_heading=False)
                )
                sid = built.chunk_set.id
                snapshot = vectors.chunks.source(did, sid)
                require(
                    [sha256(item.text.encode()) for item in snapshot.sections]
                    == source.section_sha256,
                    "Authorization source snapshot differs from the fixed release",
                )
                page = vectors.chunks.chunks(did, sid, 0, 100)
                require(
                    page.next_after_ordinal is None, "Authorization fixture exceeds one source page"
                )
                saved["chunk_set_id"] = str(sid)
                saved["organization_id"] = str(scope.organization_id)
                saved["knowledge_base_id"] = str(scope.knowledge_base_id)
                prepared[key] = (scope, did, sid, page.items)
                write_json(SOURCE_BINDINGS, state)
        inputs = [
            EmbeddingInput(str(chunk.id), chunk.text)
            for _, _, _, chunks in prepared.values()
            for chunk in chunks
        ]
        input_header = {
            "profile": profile.model_dump(),
            "inputs": [{"key": item.key, "sha256": sha256(item.text.encode())} for item in inputs],
        }
        cache = read_json(VECTOR_CACHE) if VECTOR_CACHE.exists() else None
        require(
            cache is None or all(cache.get(k) == v for k, v in input_header.items()),
            "Authorization vector cache identity changed",
        )
        if cache is not None:
            require(
                cache.get("state") == "complete",
                "Previous embedding outcome is unknown; no automatic replay",
            )
            items = [
                EmbeddedItem(i["key"], i["text_sha256"], tuple(i["vector"])) for i in cache["items"]
            ]
        else:
            planned = embedding_cost(len(inputs) * 8192)
            require(
                planned <= micro_cny(settings.model_verification_budget_cny),
                "Source embedding exceeds the verification budget",
            )
            job_id = uuid4()
            cache = {
                **input_header,
                "state": "in_flight",
                "job_id": str(job_id),
                "planned_micro_cny": planned,
            }
            write_json(VECTOR_CACHE, cache)
            budget = ModelBudget(
                database,
                settings.model_monthly_budget_cny,
                settings.model_verification_budget_cny,
                job_id,
            )
            provider = DashScopeEmbedding(
                settings.model_api_host,
                settings.model_api_key.get_secret_value(),
                budget,
                settings.embedding_dimensions,
                settings=settings,
            )
            try:
                result = EmbeddingService(
                    provider, BatchLimits(max_items=10, max_input_tokens=8192)
                ).run(inputs, "document")
            finally:
                provider.close()
            items = list(result.items)
            cache.update(
                state="complete",
                items=[
                    {"key": i.key, "text_sha256": i.text_sha256, "vector": list(i.vector)}
                    for i in items
                ],
                request_count=result.request_count,
                reported_input_tokens=result.reported_input_tokens,
            )
            write_json(VECTOR_CACHE, cache)
        by_key = {i.key: i for i in items}
        for key, (scope, did, sid, chunks) in prepared.items():
            with access_scope(scope):
                built = vectors.build(did, sid, profile, [by_key[str(c.id)] for c in chunks])
                vectors.validate_ready(did, sid, built.index.id)
                state["documents"][key].update(
                    index_id=str(built.index.id), point_count=built.index.point_count
                )
                write_json(SOURCE_BINDINGS, state)
        with database.sessions() as session:
            ledger = session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id == UUID(cache["job_id"]))
            ).all()
            require(
                ledger and all(row.status == "succeeded" for row in ledger),
                "Source embedding ledger is not settled",
            )
            usage = {
                "calls": len(ledger),
                "amount_micro_cny": sum(row.amount_micro_cny for row in ledger),
                "job_id": cache["job_id"],
            }
        return state, usage
    finally:
        vectors.close()
        documents.objects.close()


def citation_readbacks(client, base, token, result, source):
    require(
        result.get("evidence") and result.get("model_requests") == 0,
        "Keyword positive retrieval did not return evidence without a model",
    )
    packed = json.loads(result["context"])["evidence"]
    require(
        [item["id"] for item in packed] == [item["evidence_id"] for item in result["evidence"]],
        "Packed evidence identity differs",
    )
    checked = 0
    for item in result["evidence"]:
        for ref in item["sources"]:
            require(
                all(ref[k] == source[k] for k in source),
                "Positive evidence escaped its authorized source",
            )
            status, snapshot, _ = call(
                client,
                base,
                f"/api/v1/documents/{ref['document_id']}/chunk-sets/{ref['chunk_set_id']}/source",
                token=token,
            )
            require(status == 200, "Authorized source snapshot is unavailable")
            for citation in ref["citations"]:
                original = snapshot["sections"][citation["section_index"] - 1]["text"]
                raw = (
                    original[citation["start_char"] : citation["end_char"]]
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                )
                require(
                    raw == item["text"][citation["chunk_start_char"] : citation["chunk_end_char"]],
                    "Retrieved citation does not match its immutable original",
                )
                checked += 1
    first = result["evidence"][0]
    ref, citation = first["sources"][0], first["sources"][0]["citations"][0]
    start, end = citation["chunk_start_char"], citation["chunk_end_char"]
    path = (
        f"/api/v1/documents/{ref['document_id']}/chunk-sets/{ref['chunk_set_id']}"
        f"/indexes/{ref['index_id']}/citations/{ref['chunk_id']}"
        f"?start_char={start}&end_char={end}&text_sha256={first['text_sha256']}"
    )
    status, anchor, _ = call(client, base, path, token=token)
    require(
        status == 200 and anchor.get("text") == first["text"][start:end],
        "Dedicated authenticated citation readback failed",
    )
    return checked


def administration_probe(client, base, tokens, bindings):
    """Prove real administrator grants, restoring the fixture's previous grant."""
    name = "第17课原生权限演示库（虚构）"
    status, listing, _ = call(
        client, base, "/api/v1/knowledge-bases?limit=100", token=tokens["admin"]
    )
    require(
        status == 200 and listing.get("next_cursor") is None, "Admin fixture list is incomplete"
    )
    matches = [item for item in listing["items"] if item["name"] == name]
    require(len(matches) <= 1, "Admin fixture knowledge-base name is ambiguous")
    if matches:
        knowledge_base = matches[0]
    else:
        status, knowledge_base, _ = call(
            client,
            base,
            "/api/v1/knowledge-bases",
            token=tokens["admin"],
            payload={"name": name, "description": "Fictional native OIDC grant verification."},
        )
        require(status == 201, "A real administrator could not create its fixture knowledge base")
    identifier = knowledge_base["id"]
    require(
        knowledge_base["organization_id"] == bindings["users"]["admin"]["organization_id"],
        "The administrator fixture belongs to another organization",
    )
    path = "/api/v1/knowledge-bases/" + identifier
    status, grants, _ = call(client, base, path + "/members", token=tokens["admin"])
    require(status == 200 and isinstance(grants, list), "Admin fixture grants are unavailable")
    reader = bindings["users"]["reader"]["principal_id"]
    prior = next((grant for grant in grants if grant["principal_id"] == reader), None)
    member_path = path + "/members/" + reader
    status, grant, _ = call(
        client,
        base,
        member_path,
        token=tokens["admin"],
        method="PUT",
        payload={"role": "reader", "active": True},
    )
    require(status == 200 and grant.get("active"), "Admin could not grant fixture read access")
    try:
        status, _, _ = call(client, base, path, token=tokens["reader"])
        require(status == 200, "A real reader could not use its new explicit knowledge-base grant")
    finally:
        restored = (
            {"role": prior["role"], "active": prior["active"]}
            if prior
            else {"role": "reader", "active": False}
        )
        status, _, _ = call(
            client, base, member_path, token=tokens["admin"], method="PUT", payload=restored
        )
        require(status == 200, "Fixture grant restoration failed; inspect the exact knowledge base")
    return {
        "knowledge_base_id": identifier,
        "grant_applied": True,
        "reader_read": "passed",
        "prior_grant_restored": True,
    }


def refresh_rotation_probe(client, base, password, settings, expected_principal):
    """Use a separate session so replay detection cannot affect the logout proof."""
    original = authorization_code_login(
        "dm-editor", password, issuer=settings.oidc_issuer, client_id=settings.oidc_client_id
    )
    endpoint = settings.oidc_issuer + "/protocol/openid-connect/token"
    payload = {
        "grant_type": "refresh_token",
        "client_id": settings.oidc_client_id,
        "refresh_token": original["refresh_token"],
    }
    refreshed = client.post(endpoint, data=payload)
    require(refreshed.status_code == 200, "An authorized refresh did not succeed")
    try:
        rotated = refreshed.json()
    except ValueError as exc:
        raise VerificationError("Refresh response is not JSON") from exc
    require(
        isinstance(rotated, dict)
        and isinstance(rotated.get("access_token"), str)
        and isinstance(rotated.get("refresh_token"), str)
        and rotated["refresh_token"] != original["refresh_token"],
        "Refresh token was not rotated",
    )
    status, context, _ = call(client, base, "/api/v1/access/context", token=rotated["access_token"])
    require(
        status == 200 and context.get("principal_id") == expected_principal,
        "The rotated access token did not preserve the bound identity",
    )
    replay = client.post(endpoint, data=payload)
    require(replay.status_code == 400, "Reusing an already rotated refresh token was accepted")
    cleanup = client.post(
        settings.oidc_issuer + "/protocol/openid-connect/logout",
        data={"client_id": settings.oidc_client_id, "refresh_token": rotated["refresh_token"]},
    )
    require(
        cleanup.status_code in (200, 204, 400),
        "The isolated refresh-rotation session could not be cleaned up",
    )
    return {
        "first_refresh_http_status": refreshed.status_code,
        "rotated_access_http_status": status,
        "old_refresh_replay_http_status": replay.status_code,
        "isolated_session_cleanup_http_status": cleanup.status_code,
    }


def authorization_cases(client, base, reader, release, sources, report):
    results = []
    for case in release.cases:
        if case.answerability != "denied":
            continue
        require(
            case.actor_organization == "aurora" and case.actor_knowledge_bases == ["general"],
            "Authorization case actor scope differs from the provisioned reader",
        )
        refs = [
            {k: sources["documents"][key][k] for k in ("document_id", "chunk_set_id", "index_id")}
            for key in case.requested_documents
        ]
        status, body, _ = call(
            client,
            base,
            "/api/v1/answers",
            token=reader,
            payload={
                "question": case.question,
                "sources": refs,
                "retrieval_mode": "hybrid",
                "rewrite_query": True,
                "rerank": True,
            },
        )
        record = denied_record(status, body, 404)
        require(
            record["error_code"] == "document_not_found",
            "Denied case did not fail at document authorization",
        )
        results.append(
            {
                "case_id": case.case_id,
                "split": case.split,
                "expected_outcome": case.expected_outcome,
                "observed_outcome": "access_denied",
                "requested_document_keys": case.requested_documents,
                **record,
            }
        )
    require(len(results) == 4, "The fixed release must contain exactly four authorization cases")
    proof = {
        "schema": "authorization-verification-v1",
        "status": "collected",
        "dataset_release_sha256": release.release_sha256,
        "identity_flow": "real-keycloak-code-s256-pkce",
        "actor": "explicitly-provisioned-aurora-general-reader",
        "cases": results,
        "new_model_calls": None,
        "quality_metric_recalculation": False,
        "historical_runs_rewritten": False,
    }
    write_json(AUTHORIZATION_REPORT, proof)
    report["authorization_evaluation"] = {
        "passed": len(results),
        "report": "data/lesson17/authorization-evaluation.json",
        "dataset_release_sha256": release.release_sha256,
    }
    return results


def main():
    settings = Settings()
    require(
        settings.access_mode == "oidc",
        "Enable reviewed OIDC configuration before native verification",
    )
    require(
        settings.storage_enabled and settings.retrieval_enabled and settings.keyword_enabled,
        "Native verification needs configured document, vector, and keyword services",
    )
    bindings = read_json(DIRECTORY / "demo-bindings.json")
    require(
        bindings["issuer"] == settings.oidc_issuer, "Provisioned and application issuers differ"
    )
    values = dotenv_values(ROOT / ".env")
    require(
        all(values.get("DOCMIND_DEMO_" + role.upper() + "_PASSWORD") for role in ROLES),
        "Local fictional account credentials are missing",
    )
    release = load_release(
        ROOT / "datasets/enterprise-eval-v1.0.0",
        baseline_path=ROOT / "examples/baseline-smoke.json",
    )
    report = {
        "status": "running",
        "version": "0.17.0",
        "started_at": datetime.now(UTC).isoformat(),
        "authentication_flow": "real-keycloak-form-authorization-code-s256-pkce",
        "issuer": settings.oidc_issuer,
        "credentials_persisted_in_report": False,
        "denied": {},
    }
    checkpoint(report, "preparing-valid-authorization-sources")
    database = Database(settings.database_url.get_secret_value())
    try:
        source_state, usage = prepare_denied_sources(settings, database, bindings, release)
        report["fictional_source_embedding"] = usage
        checkpoint(report, "real-user-logins")
        tokens = {
            role: authorization_code_login(
                "dm-" + role,
                values["DOCMIND_DEMO_" + role.upper() + "_PASSWORD"],
                issuer=settings.oidc_issuer,
                client_id=settings.oidc_client_id,
            )
            for role in ROLES
        }
        token = {role: value["access_token"] for role, value in tokens.items()}
        prior = read_json(ROOT / "data/lesson12-latest-run.json")
        public_doc = read_json(Path(prior["run_dir"]) / "binding.json")["documents"][
            "travel-policy"
        ]
        public_source = {k: public_doc[k] for k in ("document_id", "chunk_set_id", "index_id")}
        before = model_count(database)
        with httpx2.Client(timeout=90, trust_env=False, follow_redirects=False) as client:
            with server(startup_timeout_seconds=90) as base:
                checkpoint(report, "authenticated-http-and-role-probes")
                report["real_identity_mappings"] = {}
                for role in ROLES:
                    status, body, _ = call(
                        client, base, "/api/v1/access/context", token=token[role]
                    )
                    require(
                        status == 200
                        and body.get("principal_id") == bindings["users"][role]["principal_id"],
                        "Real user was not mapped to the explicitly bound principal",
                    )
                    require(
                        body.get("organization_id") == bindings["users"][role]["organization_id"],
                        "Real user organization differs from its explicit membership",
                    )
                    report["real_identity_mappings"][role] = {
                        "principal_id": body["principal_id"],
                        "organization_id": body["organization_id"],
                    }
                status, body, headers = call(client, base, "/api/v1/access/context")
                report["denied"]["missing_bearer"] = denied_record(status, body, 401)
                require(
                    headers.get("www-authenticate", "").startswith("Bearer"),
                    "Unauthorized API lacks a Bearer challenge",
                )
                parts = token["reader"].split(".")
                parts[2] = ("A" if parts[2][0] != "A" else "B") + parts[2][1:]
                bad = ".".join(parts)
                for key, rejected in [
                    ("tampered_signature", bad),
                    ("id_token_used_as_access_token", tokens["reader"]["id_token"]),
                ]:
                    status, body, _ = call(client, base, "/api/v1/access/context", token=rejected)
                    report["denied"][key] = denied_record(status, body, 401)
                status, body, _ = call(
                    client,
                    base,
                    "/api/v1/access/context",
                    headers=[
                        ("Authorization", "Bearer " + token["reader"]),
                        ("Authorization", "Bearer " + token["admin"]),
                    ],
                )
                report["denied"]["duplicate_authorization"] = denied_record(status, body, 401)
                status, body, _ = call(
                    client,
                    base,
                    "/api/v1/access/context",
                    token=token["reader"],
                    headers=[
                        ("X-DocMind-Principal-ID", bindings["users"]["admin"]["principal_id"])
                    ],
                )
                report["denied"]["forged_principal"] = denied_record(status, body, 400)
                for role in ("reader", "editor"):
                    status, body, _ = call(
                        client,
                        base,
                        "/api/v1/knowledge-bases",
                        token=token[role],
                        payload={"name": "not-authorized-fixture"},
                    )
                    report["denied"][role + "_cannot_create_knowledge_base"] = denied_record(
                        status, body, 403
                    )
                report["administrator_grant_management"] = administration_probe(
                    client, base, token, bindings
                )
                status, body, _ = call(
                    client,
                    base,
                    "/api/v1/documents/" + public_source["document_id"],
                    token=token["outsider"],
                )
                report["denied"]["outsider_public_document"] = denied_record(status, body, 404)
                target = bindings["knowledge_bases"]["general"]
                status, body, _ = call(
                    client,
                    base,
                    "/api/v1/documents?knowledge_base_id=" + target,
                    token=token["reader"],
                    files={
                        "file": (
                            "fictional-reader-write.txt",
                            b"Fictional authorization probe.",
                            "text/plain",
                        )
                    },
                )
                report["denied"]["reader_upload"] = denied_record(status, body, 403)
                status, imported, _ = call(
                    client,
                    base,
                    "/api/v1/documents?knowledge_base_id=" + target,
                    token=token["editor"],
                    files={
                        "file": (
                            "lesson17-fictional-editor.txt",
                            b"Fictional local enterprise authorization sample. "
                            b"No real business data.",
                            "text/plain",
                        )
                    },
                )
                require(
                    status == 201 and imported.get("knowledge_base_id") == target,
                    "Editor could not upload into its explicitly authorized knowledge base",
                )
                report["editor_upload"] = {
                    "http_status": status,
                    "document_id": imported["id"],
                    "knowledge_base_id": imported["knowledge_base_id"],
                }
                for key, saved in source_state["documents"].items():
                    owner = "outsider" if key == "borealis-budget" else "admin"
                    path = (
                        f"/api/v1/documents/{saved['document_id']}"
                        f"/chunk-sets/{saved['chunk_set_id']}/indexes/{saved['index_id']}"
                    )
                    status, index, _ = call(client, base, path, token=token[owner])
                    require(
                        status == 200 and index.get("state") == "ready",
                        "A forbidden fixture is not a real owner-readable ready index",
                    )
                    status, metadata, _ = call(
                        client,
                        base,
                        "/api/v1/documents/" + saved["document_id"],
                        token=token[owner],
                    )
                    require(
                        status == 200 and metadata.get("sha256") == saved["original_sha256"],
                        "An owner could not verify its immutable authorization source",
                    )
                results = authorization_cases(
                    client, base, token["reader"], release, source_state, report
                )
                report["denied"].update(
                    {
                        row["case_id"]: {
                            k: row[k] for k in ("http_status", "error_code", "request_id")
                        }
                        for row in results
                    }
                )
                forbidden = source_state["documents"]["borealis-budget"]
                foreign_ref = {k: forbidden[k] for k in ("document_id", "chunk_set_id", "index_id")}
                for mode in ("dense", "keyword", "hybrid"):
                    for endpoint in ("/api/v1/retrieval/search", "/api/v1/answers"):
                        payload = {
                            "question": "What is the fictional policy?",
                            "sources": [public_source, foreign_ref],
                            "retrieval_mode": mode,
                            "rewrite_query": True,
                            "rerank": True,
                        }
                        status, body, _ = call(
                            client, base, endpoint, token=token["reader"], payload=payload
                        )
                        record = denied_record(status, body, 404)
                        require(
                            record["error_code"] == "document_not_found",
                            "Mixed sources failed after rather than at authorization",
                        )
                        report["denied"][
                            mode + ("_answer" if endpoint.endswith("answers") else "_search")
                        ] = record
                status, evidence, _ = call(
                    client,
                    base,
                    "/api/v1/retrieval/search",
                    token=token["reader"],
                    payload={
                        "question": "住宿标准",
                        "sources": [public_source],
                        "retrieval_mode": "keyword",
                        "top_k": 5,
                        "candidate_k": 5,
                        "max_context_chars": 6000,
                    },
                )
                require(status == 200, "Authorized keyword retrieval failed")
                report["authenticated_citation_slices"] = citation_readbacks(
                    client, base, token["reader"], evidence, public_source
                )
                reader_id = UUID(bindings["users"]["reader"]["principal_id"])
                grant_key = (UUID(target), reader_id)
                with database.sessions.begin() as session:
                    grant = session.get(KnowledgeBaseMembershipRow, grant_key)
                    require(
                        grant is not None and grant.active, "Expected active reader grant is absent"
                    )
                    grant.active = False
                try:
                    status, body, _ = call(
                        client,
                        base,
                        "/api/v1/documents/" + public_source["document_id"],
                        token=token["reader"],
                    )
                    report["denied"]["revoked_reader_grant"] = denied_record(status, body, 404)
                finally:
                    with database.sessions.begin() as session:
                        session.get(KnowledgeBaseMembershipRow, grant_key).active = True
                status, _, _ = call(
                    client,
                    base,
                    "/api/v1/documents/" + public_source["document_id"],
                    token=token["reader"],
                )
                require(status == 200, "Restored reader grant was not rechecked")
                report["revocation_and_restore"] = "passed"
                report["refresh_rotation"] = refresh_rotation_probe(
                    client,
                    base,
                    values["DOCMIND_DEMO_EDITOR_PASSWORD"],
                    settings,
                    bindings["users"]["editor"]["principal_id"],
                )
                checkpoint(report, "logout-and-expiration-proof")
                logout_tokens = authorization_code_login(
                    "dm-reader",
                    values["DOCMIND_DEMO_READER_PASSWORD"],
                    issuer=settings.oidc_issuer,
                    client_id=settings.oidc_client_id,
                )
                old_access = logout_tokens["access_token"]
                status, _, _ = call(client, base, "/api/v1/access/context", token=old_access)
                require(status == 200, "Fresh logout-probe access token was not valid")
                logout = client.post(
                    settings.oidc_issuer + "/protocol/openid-connect/logout",
                    data={
                        "client_id": settings.oidc_client_id,
                        "refresh_token": logout_tokens["refresh_token"],
                    },
                )
                require(logout.status_code in (200, 204), "Keycloak did not complete logout")
                refreshed = client.post(
                    settings.oidc_issuer + "/protocol/openid-connect/token",
                    data={
                        "grant_type": "refresh_token",
                        "client_id": settings.oidc_client_id,
                        "refresh_token": logout_tokens["refresh_token"],
                    },
                )
                require(refreshed.status_code == 400, "A logged-out refresh token remained usable")
                status, _, _ = call(client, base, "/api/v1/access/context", token=old_access)
                require(status == 200, "Offline JWT behavior changed; review logout semantics")
                report["logout"] = {
                    "keycloak_http_status": logout.status_code,
                    "refresh_after_logout_http_status": refreshed.status_code,
                    "access_token_before_expiry_http_status": status,
                    "semantic_boundary": (
                        "offline-validated access token remains usable until expiration; "
                        "business grants are rechecked separately"
                    ),
                }
            with server(startup_timeout_seconds=90) as base:
                status, _, _ = call(client, base, "/api/v1/access/context", token=old_access)
                require(
                    status == 200, "The same signed access token failed across application restart"
                )
                report["application_restart"] = "passed"
                # Used only to choose the waiting deadline AFTER the API has
                # verified this token. Unverified claims never grant access.
                encoded = old_access.split(".")[1]
                claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
                require(
                    type(claims.get("exp")) is int, "Expiry-probe token has an invalid expiration"
                )
                deadline = claims["exp"] + settings.oidc_leeway_seconds + 1
                remaining = max(0, math.ceil(deadline - time.time()))
                require(
                    remaining <= 240, "Expiry proof would exceed the local verification time bound"
                )
                checkpoint(report, "waiting-for-real-signed-token-expiration")
                print(
                    json.dumps({"stage": report["stage"], "maximum_wait_seconds": remaining}),
                    flush=True,
                )
                next_progress = time.monotonic() + 30
                while time.time() < deadline:
                    time.sleep(min(5, max(0.01, deadline - time.time())))
                    if time.monotonic() >= next_progress:
                        print(
                            json.dumps(
                                {
                                    "stage": report["stage"],
                                    "seconds_remaining": max(0, math.ceil(deadline - time.time())),
                                }
                            ),
                            flush=True,
                        )
                        next_progress = time.monotonic() + 30
                status, body, _ = call(client, base, "/api/v1/access/context", token=old_access)
                report["denied"]["genuinely_expired_signed_token"] = denied_record(
                    status, body, 401
                )
        after = model_count(database)
        require(after == before, "The authenticated HTTP proof unexpectedly called a model")
        request_ids = [
            UUID(row["request_id"]) for row in report["denied"].values() if row.get("request_id")
        ]
        with database.sessions() as session:
            denied_calls = session.scalar(
                select(func.count())
                .select_from(ModelCallRow)
                .where(ModelCallRow.job_id.in_(request_ids))
            )
        require(denied_calls == 0, "A denied request produced model ledger entries")
        authorization_proof = read_json(AUTHORIZATION_REPORT)
        authorization_proof.update(
            status="verified", new_model_calls=0, verified_at=datetime.now(UTC).isoformat()
        )
        write_json(AUTHORIZATION_REPORT, authorization_proof)
        report.update(
            status="verified",
            stage="complete",
            new_model_calls_during_http=after - before,
            denied_request_model_calls=denied_calls,
            denied_request_count=len(report["denied"]),
            authorization_case_count=len(results),
            historical_quality_metrics_changed=False,
            finished_at=datetime.now(UTC).isoformat(),
        )
        write_json(REPORT, report)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "real_users": len(ROLES),
                    "authorization_cases": len(results),
                    "denied_requests": len(report["denied"]),
                    "http_model_calls": 0,
                    "source_embedding_calls": usage["calls"],
                    "citation_slices": report["authenticated_citation_slices"],
                    "application_restart": "passed",
                }
            ),
            flush=True,
        )
    finally:
        database.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record = read_json(REPORT) if REPORT.exists() else {}
        record.update(
            status="failed",
            failure_type=type(exc).__name__,
            failure_code=getattr(exc, "code", None),
        )
        if isinstance(exc, VerificationError):
            record["failure_reason"] = str(exc)
        write_json(REPORT, record)
        raise SystemExit(
            "OIDC verification failed; inspect data/lesson17/http-verification.json"
        ) from None
