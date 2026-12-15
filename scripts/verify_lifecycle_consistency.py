"""Lesson 20 native acceptance, with resumable fixture identity and no service control.

Run only when the current migration, API, Linux ingestion worker and PostgreSQL
maintenance worker are installed. The operator controls outage scheduling:
  python -m scripts.verify_lifecycle_consistency --base-url http://127.0.0.1:18000 --phase prepare
Phases: prepare, repair, delete, cleanup, restore, final. Before delete, pause only
the project's ingestion worker so the r3 admission remains queued until restore.
Only delete --allow-opensearch-fault may control the project's maintenance-worker
and OpenSearch. It stops the real OS service at the first delete HTTP boundary,
after Qdrant has deleted its first target; finally it restores both services.
Only lesson20 fixture native copies are damaged; PG manifests/history are intact.
"""

import argparse
import copy
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx2
from dotenv import dotenv_values
from sqlalchemy import select, text

from app.access.context import AccessContext, access_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import (
    Database,
    DocumentMaintenanceRow,
    IngestionJobRow,
)
from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import ChunkEngine
from app.documents.lifecycle import _lock_key, mutation_guard
from app.documents.maintenance import MaintenanceWorker, compare_target
from app.documents.models import SectionContent
from app.documents.parsers import Utf8TextParser
from app.embeddings.budget import embedding_cost
from app.ingestion.transport import BrokerPublisher
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.object_store import S3ObjectStore
from app.retrieval.models import IndexReference
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.verify_async_ingestion import VerificationError, require, stamp, write_json
from scripts.verify_ingestion_recovery_versions import Verification as ReadOnlyHelpers

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson20"
REPORT = DIRECTORY / "http-verification.json"
SERIES = "/api/v1/document-series/"
JOBS = "/api/v1/ingestion-jobs/"
OPTIONS = "max_chars=128&overlap_chars=16&include_heading=false"
SECOND_NAMESPACE = "docmind_lesson20_secondary_v1"


def sample(version):
    return (
        f"# 第二十课虚构星桥制度 {version}\n\n"
        "本资料完全虚构，只用于逻辑删除、原文引用和索引一致性验收。"
        f"星桥资料版本标识为 {version}，发布批准窗口为周三。\n\n"
        "管理员保存原文件和历史引用，检索默认选用最新发布版本。"
        "维护任务依据持久层完整清单修复副本，不重复请求付费模型。\n"
    ).encode()


FIXTURES = {
    "r1": ("lesson20-native-series-r1.md", sample("修订甲")),
    "r2": ("lesson20-native-series-r2.md", sample("修订乙")),
    # A third queued intent is never permitted to reach a paid stage.
    "r3": ("lesson20-native-series-r3.md", b"# lesson20 queued fence only\n\xff\xfe\n"),
}


def key(label):
    return '"' + str(uuid5(NAMESPACE_URL, "docmind/lesson20/native/" + label)) + '"'


def histories():
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for lesson in (12, 15, 16, 17, 18, 19)
        for path in sorted((ROOT / f"data/lesson{lesson}").rglob("*"))
        if path.is_file()
    }


class Verification(ReadOnlyHelpers):
    """Inherit read-only PKCE/wait/ledger helpers without initializing old reports."""

    def __init__(self, base_url, allow_opensearch_fault=False):
        self.allow_opensearch_fault = allow_opensearch_fault
        self.settings = Settings()
        require(
            self.settings.access_mode == "oidc"
            and self.settings.ingestion_enabled
            and self.settings.storage_enabled
            and self.settings.keyword_enabled
            and self.settings.vector_enabled,
            "native_oidc_and_ingestion_configuration_required",
        )
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_job_budget_cny == Decimal("5")
            and self.settings.embedding_dimensions == 1024,
            "approved_model_configuration_changed",
        )
        require(DIRECTORY.resolve().drive.lower() == "d:", "verification_data_must_be_on_d")
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_text("utf-8"))
        require(self.bindings["issuer"] == self.settings.oidc_issuer, "issuer_binding_mismatch")
        self.values = dotenv_values(ROOT / ".env")
        self.database = Database(self.settings.database_url.get_secret_value())
        self.objects = S3ObjectStore(self.settings)
        self.publisher = BrokerPublisher(self.settings)
        self.client = httpx2.Client(timeout=35, trust_env=False)
        self.tokens, self.base = {}, base_url.rstrip("/")
        self.report = (
            json.loads(REPORT.read_text("utf-8"))
            if REPORT.exists()
            else {
                "schema": "lesson20-native-lifecycle-consistency-v1",
                "started_at": stamp(),
                "jobs": {},
                "maintenance": {},
                "checks": {},
                "failures": [],
                "history_before": histories(),
                "model_ledger_before": self.ledger(),
                "authentication_flow": "real-keycloak-authorization-code-s256-pkce",
                "credentials_persisted": False,
            }
        )
        require(
            self.report.get("schema") == "lesson20-native-lifecycle-consistency-v1",
            "report_schema_changed",
        )
        if REPORT.exists():
            write_json(
                DIRECTORY / "run-archives" / ("prior-" + stamp().replace(":", "-") + ".json"),
                self.report,
            )
        expected = {name: sha256(raw).hexdigest() for name, (_, raw) in FIXTURES.items()}
        require(self.report.get("fixture_sha256", expected) == expected, "fixture_identity_changed")
        self.report["fixture_sha256"] = expected
        self.report["idempotency_keys"] = {name: key(name) for name in FIXTURES}
        self.report["status"] = "running"
        for filename, raw in FIXTURES.values():
            path = DIRECTORY / "fixtures" / filename
            if path.exists():
                require(path.read_bytes() == raw, "existing_fixture_file_changed")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        self.save("preflight")

    def save(self, stage):
        self.report["stage"], self.report["updated_at"] = stage, stamp()
        write_json(REPORT, self.report)
        print(json.dumps({"stage": stage, "status": self.report["status"]}), flush=True)

    def request(
        self,
        path,
        *,
        method=None,
        role="editor",
        expected=200,
        payload=None,
        raw=None,
        headers=None,
    ):
        actual_headers = dict(headers or {})
        if role:
            actual_headers["Authorization"] = "Bearer " + self.token(role)
        kwargs = {"headers": actual_headers}
        if payload is not None:
            kwargs["json"] = payload
        if raw is not None:
            kwargs["files"] = {"file": (raw[0], raw[1], "text/markdown")}
        response = self.client.request(
            method or ("POST" if payload is not None or raw is not None else "GET"),
            self.base + path,
            **kwargs,
        )
        accepted = expected if isinstance(expected, tuple) else (expected,)
        require(response.status_code in accepted, f"unexpected_http_{response.status_code}")
        self.report.setdefault("http_counts", {})[str(response.status_code)] = (
            self.report.setdefault("http_counts", {}).get(str(response.status_code), 0) + 1
        )
        return response

    def compose(self, *args, **kwargs):
        raise VerificationError("service_control_is_operator_owned")

    def fault_service(self, action, service):
        require(self.allow_opensearch_fault, "explicit_native_fault_flag_required")
        require(service in {"opensearch", "maintenance-worker"}, "invalid_fault_service")
        require(action in {"up", "stop"}, "invalid_fault_action")
        options = ["up", "-d", "--no-deps"] if action == "up" else ["stop", "--timeout", "15"]
        result = subprocess.run(
            ["docker", "compose", "--project-name", "docmind", *options, service],
            cwd=ROOT,
            capture_output=True,
            timeout=90,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        with (DIRECTORY / "service-actions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "at": stamp(),
                        "action": action,
                        "service": service,
                        "exit_code": result.returncode,
                        "explicit_native_fault_flag": True,
                    }
                )
                + "\n"
            )
        require(result.returncode == 0, "native_fault_service_action_failed")

    def backend_ready(self):
        store = OpenSearchStore(self.settings)
        try:
            store.check()
            return True
        except Exception:
            return False
        finally:
            store.close()

    def offline_worker(self):
        """Use real clients; the only hook stops the actual native OS service."""
        verifier = self

        class OutageAtDelete(OpenSearchStore):
            def request(self, method, path, *args, **kwargs):
                if "/_delete_by_query" in path and not verifier.report.get(
                    "offline_fault_triggered"
                ):
                    # Qdrant is the first target, and its delete has already been
                    # acknowledged. Read actual native state before stopping OS.
                    qdrant, lexical = verifier.stores()
                    try:
                        vector = next(
                            t for t in verifier.manifest()["targets"] if t["backend"] == "vector"
                        )
                        left = qdrant.count(
                            vector["name"], {"index_id": vector["scope"]["index_id"]}
                        )
                        keyword = next(
                            t
                            for t in verifier.manifest()["targets"]
                            if t["backend"] == "keyword" and t["name"] == self.index_name
                        )
                        right = len(lexical.for_index(self.index_name).scan_scope(keyword["scope"]))
                        require(left == 0 and right > 0, "native_partial_deletion_not_observed")
                        verifier.report["offline_fault_triggered"] = {
                            "at": stamp(),
                            "qdrant_first_index_count": left,
                            "opensearch_first_namespace_count_before_stop": right,
                            "boundary": "real_opensearch_delete_by_query_http",
                            "real_service_stopped": False,
                        }
                        verifier.save("native_half_deleted_before_real_opensearch_outage")
                    finally:
                        qdrant.close()
                        lexical.close()
                    verifier.fault_service("stop", "opensearch")
                    verifier.report["offline_fault_triggered"]["real_service_stopped"] = True
                    verifier.save("real_opensearch_service_stopped_at_native_delete")
                # A real HTTP request is still attempted after the real service
                # stop, so normal maintenance failure handling owns the result.
                return super().request(method, path, *args, **kwargs)

        qdrant = QdrantStore(
            self.settings.qdrant_url, self.settings.qdrant_api_key.get_secret_value()
        )
        keyword = OutageAtDelete(self.settings)
        try:
            return MaintenanceWorker(self.database, self.settings, qdrant, keyword).run_once()
        finally:
            qdrant.close()
            keyword.close()

    def safe_ledger(self, *, no_new=False):
        rows = self.ledger()
        baseline = {row["id"] for row in self.report["model_ledger_before"]}
        fresh = [row for row in rows if row["id"] not in baseline]
        own = {saved["id"] for saved in self.report["jobs"].values()}
        require(
            all(row["job_id"] in own for row in fresh), "unrelated_model_call_during_verification"
        )
        require(all(row["status"] == "succeeded" for row in fresh), "unknown_paid_outcome_stop")
        require(len(fresh) <= 2, "unexpected_extra_model_calls")
        require(sum(row["amount_micro_cny"] for row in fresh) <= 1_000_000, "budget_exceeded")
        if no_new:
            require(rows == self.report["model_ledger_after_prepare"], "maintenance_called_model")
        return fresh

    @property
    def series_id(self):
        return self.report["jobs"]["r1"]["series_id"]

    def discover(self):
        actor = UUID(self.bindings["users"]["editor"]["principal_id"])
        kb = UUID(self.bindings["knowledge_bases"]["general"])
        with self.database.sessions() as session:
            for name, (filename, raw) in FIXTURES.items():
                rows = list(
                    session.scalars(
                        select(IngestionJobRow).where(
                            IngestionJobRow.filename == filename,
                            IngestionJobRow.principal_id == actor,
                            IngestionJobRow.knowledge_base_id == kb,
                        )
                    )
                )
                require(len(rows) <= 1, "ambiguous_existing_fixture_jobs")
                if rows:
                    row = rows[0]
                    require(
                        row.source_sha256 == sha256(raw).hexdigest(), "existing_fixture_changed"
                    )
                    old = self.report["jobs"].get(name, {})
                    require(old.get("id", str(row.id)) == str(row.id), "fixture_job_changed")
                    self.report["jobs"][name] = {
                        **old,
                        "id": str(row.id),
                        "series_id": str(row.series_id),
                        "revision_no": row.revision_no,
                    }
            own = [UUID(saved["id"]) for saved in self.report["jobs"].values()]
            active = list(
                session.scalars(
                    select(IngestionJobRow.id).where(
                        IngestionJobRow.status.in_(("uploading", "queued", "running")),
                        IngestionJobRow.id.not_in(own),
                    )
                )
            )
            require(not active, "unrelated_active_ingestion_jobs_require_operator_review")
        self.safe_ledger()
        self.save("existing_jobs_recovered")

    def accept(self, name):
        if name in self.report["jobs"]:
            return self.job(name)
        self.safe_ledger()
        path = (
            JOBS.rstrip("/")
            + "?knowledge_base_id="
            + self.bindings["knowledge_bases"]["general"]
            + "&"
            + OPTIONS
            if name == "r1"
            else SERIES
            + self.series_id
            + f"/revisions?expected_base_revision={int(name[1:]) - 1}&"
            + OPTIONS
        )
        response = self.request(
            path, raw=FIXTURES[name], headers={"Idempotency-Key": key(name)}, expected=(200, 202)
        )
        value = response.json()
        self.report["jobs"][name] = {
            "id": value["id"],
            "series_id": value["series_id"],
            "revision_no": value["revision_no"],
            "accepted_http": response.status_code,
        }
        self.save("accepted_" + name)
        return value

    def maintenance(self, label, kind=None, generation=0, *, terminal=True):
        if label not in self.report["maintenance"]:
            require(kind is not None, "missing_maintenance_identity")
            value = self.http(
                SERIES + self.series_id + "/maintenance",
                role="admin",
                expected=202,
                payload={"kind": kind, "expected_generation": generation},
            )
            self.report["maintenance"][label] = {"id": value["id"], "kind": kind}
            self.save("maintenance_accepted_" + label)
        identifier = self.report["maintenance"][label]["id"]
        path = SERIES + self.series_id + "/maintenance/" + identifier

        def probe():
            value = self.http(path, role="admin")
            return (
                value
                if value["status"] in ("succeeded", "failed", "needs_review", "superseded")
                else None
            )

        value = (
            self.wait(probe, "maintenance_outcome_timeout", seconds=210)
            if terminal
            else (self.http(path, role="admin"))
        )
        self.report["maintenance"][label] = value
        write_json(DIRECTORY / "maintenance" / (label + ".json"), value)
        self.save("maintenance_observed_" + label)
        return value

    def manifest(self):
        return self.report["maintenance"]["baseline"]["result"]["manifest"]

    def stores(self):
        return (
            QdrantStore(self.settings.qdrant_url, self.settings.qdrant_api_key.get_secret_value()),
            OpenSearchStore(self.settings),
        )

    def exact_native(self, *, deleted=False):
        qdrant, lexical = self.stores()
        proofs = []
        try:
            for target in self.manifest()["targets"]:
                rows = (
                    qdrant.scan(target["name"], target["scope"])
                    if target["backend"] == "vector"
                    else lexical.for_index(target["name"]).scan_scope(target["scope"])
                )
                expected = 0 if deleted else len(target["items"])
                require(len(rows) == expected, "native_exact_count_mismatch")
                comparison = compare_target(target, rows, deleted=deleted)
                require(
                    not any(comparison[field] for field in ("missing", "extra", "wrong")),
                    "native_exact_content_mismatch",
                )
                if target["backend"] == "vector":
                    full_count = qdrant.count(
                        target["name"], {"index_id": target["scope"]["index_id"]}
                    )
                else:
                    result = lexical.for_index(target["name"]).request(
                        "POST",
                        target["name"] + "/_count",
                        {"query": {"term": {"index_id": target["scope"]["index_id"]}}},
                    )
                    require(
                        result.get("_shards", {}).get("failed") == 0,
                        "native_full_index_count_unconfirmed",
                    )
                    full_count = result["count"]
                require(full_count == expected, "native_full_index_count_mismatch")
                proofs.append(
                    {
                        "backend": target["backend"],
                        "name": target["name"],
                        "scope": target["scope"],
                        "expected_count": expected,
                        "actual_count": len(rows),
                        "full_index_id_count": full_count,
                        "content_comparison": comparison,
                        "native_readback_sha256": sha256(
                            json.dumps(rows, sort_keys=True).encode()
                        ).hexdigest(),
                    }
                )
        finally:
            qdrant.close()
            lexical.close()
        return proofs

    def retrieval(self):
        calls = self.ledger()
        current = self.http(
            "/api/v1/retrieval/search",
            role="reader",
            payload={
                "question": "星桥",
                "series_ids": [self.series_id],
                "retrieval_mode": "keyword",
            },
        )
        r2 = self.report["jobs"]["r2"]
        require(
            current["model_requests"] == current["model_input_tokens"] == 0,
            "keyword_retrieval_called_model",
        )
        require(
            current["sources"]
            and all(row["document_id"] == r2["result_document_id"] for row in current["sources"]),
            "current_series_did_not_resolve_r2",
        )
        r1 = self.report["jobs"]["r1"]
        explicit = self.http(
            "/api/v1/retrieval/search",
            role="reader",
            payload={
                "question": "星桥",
                "sources": [
                    {
                        "document_id": r1["result_document_id"],
                        "chunk_set_id": r1["chunk_set_id"],
                        "index_id": r1["vector_index_id"],
                    }
                ],
                "retrieval_mode": "keyword",
            },
        )
        require(
            explicit["evidence"] and explicit["model_requests"] == 0,
            "explicit_old_revision_unavailable",
        )
        self.verify_quote("r1")
        require(calls == self.ledger(), "keyword_or_citation_called_model")
        self.checked(
            "current_and_explicit_retrieval",
            {
                "current_sources": current["sources"],
                "current_selection": current["policy"].get("source_selection"),
                "explicit_sources": explicit["sources"],
                "model_requests": 0,
            },
        )

    def verify_quote(self, name):
        saved = self.report["jobs"][name]
        citation = self.http(saved["citation_path"], role="reader")
        require(
            sha256(json.dumps(citation, sort_keys=True).encode()).hexdigest()
            == saved["citation_sha256"],
            "historical_citation_changed",
        )
        raw = self.request(citation["locations"][0]["original_url"], role="reader").content
        require(raw == FIXTURES[name][1], "historical_original_changed")

    def prepare(self):
        spec = self.http("/openapi.json", role=None)
        require(spec["info"]["version"] == "0.20.0", "current_api_version_not_installed")
        self.report["api_version"] = spec["info"]["version"]
        upper, counts = 0, {}
        for name in ("r1", "r2"):
            parsed = Utf8TextParser(".md", "markdown").parse(FIXTURES[name][1])
            chunks, _ = ChunkEngine(
                ChunkPolicy(max_chars=128, overlap_chars=16, include_heading=False), 10, 10000, 1000
            ).build(
                UUID(int=1),
                [SectionContent(text=section.text) for section in parsed.sections],
                "markdown",
            )
            require(0 < len(chunks) <= 3, "fixture_batch_exceeded")
            counts[name] = len(chunks)
            upper += embedding_cost(len(chunks) * 8192)
        require(upper <= 1_000_000, "planned_paid_upper_bound_exceeded")
        self.report["planned_chunk_counts"] = counts
        self.report["planned_cost_upper_micro_cny"] = upper
        self.save("local_cost_preflight")
        for name in ("r1", "r2"):
            self.accept(name)
            self.terminal(name, "succeeded", seconds=210)
            self.ready_artifacts(name, FIXTURES[name][1])
        self.report["model_ledger_after_prepare"] = self.ledger()
        self.safe_ledger()
        self.retrieval()
        # This explicit CLI scope is verified against actual persisted org grants.
        context = self.http("/api/v1/access/context", role="admin")
        admin = AccessContext(
            UUID(context["principal_id"]),
            UUID(context["organization_id"]),
            UUID(self.bindings["knowledge_bases"]["general"]),
        )
        qdrant, lexical = self.stores()
        try:
            vectors = VectorIndexService(self.database, qdrant, self.settings)
            with access_scope(admin), self.database.sessions() as session:
                AccessPolicy(self.database).require_organization(session, "admin")
                published = []
                for name in ("r1", "r2"):
                    saved = self.report["jobs"][name]
                    ref = IndexReference(
                        document_id=UUID(saved["result_document_id"]),
                        chunk_set_id=UUID(saved["chunk_set_id"]),
                        index_id=UUID(saved["vector_index_id"]),
                    )
                    info = KeywordIndexService(vectors, lexical.for_index(SECOND_NAMESPACE)).build(
                        ref
                    )
                    published.append(info.model_dump(mode="json"))
        finally:
            qdrant.close()
            lexical.close()
        self.checked(
            "second_namespace_explicit_admin_publication",
            {
                "admin_principal_id": str(admin.principal_id),
                "namespaces": published,
                "configured_default_namespace": lexical.index_name,
            },
        )
        baseline = self.maintenance("baseline", "check")
        require(baseline["status"] == "succeeded", "baseline_check_failed")
        self.report["native_before"] = self.exact_native()
        self.retrieval()
        self.http(SERIES + self.series_id, role="outsider", expected=404)
        self.http(SERIES + self.series_id + "/audit", role="outsider", expected=404)
        self.safe_ledger(no_new=True)
        self.checked("prepared", {"versions": 2, "paid_embedding_calls": 2})

    def damage(self, kind):
        qdrant, lexical = self.stores()
        try:
            targets = [
                t
                for t in self.manifest()["targets"]
                if t["scope"]["document_id"] == self.report["jobs"]["r2"]["result_document_id"]
            ]
            require(
                targets and all(len(t["items"]) > 0 for t in targets), "fixture_manifest_missing"
            )
            proofs = []
            for target in targets:
                backend, name, scope = target["backend"], target["name"], target["scope"]
                # Derive the deterministic damage from immutable PG source,
                # making an interrupted multi-target damage operation resumable.
                item = copy.deepcopy(target["items"][0])
                first = item if backend == "vector" else {"_id": item["point_id"], "_source": item}
                identifier = str(first["id"] if backend == "vector" else first["_id"])
                if kind in ("missing", "same_count"):
                    if backend == "vector":
                        qdrant.delete_scope(name, scope, [identifier])
                    else:
                        lexical.for_index(name).delete_scope(scope, [identifier])
                if kind in ("extra", "same_count"):
                    extra_id = str(uuid5(NAMESPACE_URL, "lesson20/extra/" + name + "/" + kind))
                    if backend == "vector":
                        first["id"] = extra_id
                        qdrant.upsert(name, [first])
                    else:
                        document = first["_source"]
                        document["point_id"] = extra_id
                        lexical.for_index(name).upsert([document])
                if kind == "payload":
                    if backend == "vector":
                        first["payload"]["text_sha256"] = "0" * 64
                        qdrant.upsert(name, [first])
                    else:
                        first["_source"]["text"] = "lesson20 damaged native copy"
                        lexical.for_index(name).upsert([first["_source"]])
                if kind == "vector" and backend == "vector":
                    first["vector"] = [0.0] * len(first["vector"])
                    first["vector"][0] = 1.0
                    qdrant.upsert(name, [first])
                proofs.append(
                    {
                        "backend": backend,
                        "name": name,
                        "scope": scope,
                        "selected_native_id": identifier,
                        "damage": kind,
                    }
                )
            return proofs
        finally:
            qdrant.close()
            lexical.close()

    def repair(self):
        require("baseline" in self.report["maintenance"], "prepare_phase_required")
        for kind in ("missing", "extra", "same_count", "payload", "vector"):
            if "repair_" + kind in self.report["checks"]:
                continue
            label = "damage_" + kind
            if label not in self.report["checks"]:
                self.checked(label, self.damage(kind))
            checked = self.maintenance("detect_" + kind, "check")
            require(checked["status"] == "succeeded", "consistency_check_failed")
            field = {
                "missing": "missing",
                "extra": "extra",
                "same_count": "missing",
                "payload": "wrong",
                "vector": "wrong",
            }[kind]
            phase = next(
                (
                    item
                    for item in reversed(checked["result"].get("progress", []))
                    if item["phase"] == "checked"
                ),
                None,
            )
            require(
                phase is not None and any(row[field] for row in phase["reports"]),
                "expected_consistency_report_missing",
            )
            if kind == "same_count":
                require(
                    any(
                        row["missing"]
                        and row["extra"]
                        and row["actual_count"] == row["expected_count"]
                        for row in phase["reports"]
                    ),
                    "equal_count_damage_not_detected",
                )
            repaired = self.maintenance("repair_" + kind, "repair")
            require(repaired["status"] == "succeeded", "native_repair_failed")
            proof = self.exact_native()
            self.safe_ledger(no_new=True)
            self.checked(
                "repair_" + kind,
                {
                    "native_readback": proof,
                    "check_id": checked["id"],
                    "repair_id": repaired["id"],
                    "extra_model_calls": 0,
                },
            )
        self.retrieval()

    def deny_deleted(self):
        paths = [
            SERIES + self.series_id,
            SERIES + self.series_id + "/revisions",
            SERIES + self.series_id + "/lifecycle",
        ]
        for name in ("r1", "r2"):
            row = self.report["jobs"][name]
            document = "/api/v1/documents/" + row["result_document_id"]
            paths += [
                document,
                document + "/content",
                document + "/original",
                document + "/chunk-sets/" + row["chunk_set_id"],
                document + "/chunk-sets/" + row["chunk_set_id"] + "/chunks",
                row["citation_path"],
            ]
        for row in self.report["jobs"].values():
            paths += [JOBS + row["id"], JOBS + row["id"] + "/events"]
        codes = []
        for role in ("reader", "admin"):
            for path in paths:
                response = self.request(path, role=role, expected=404)
                codes.append({"role": role, "path": path, "http": response.status_code})
            self.http(
                "/api/v1/retrieval/search",
                role=role,
                expected=404,
                payload={
                    "question": "星桥",
                    "series_ids": [self.series_id],
                    "retrieval_mode": "keyword",
                },
            )
        audit = self.http(SERIES + self.series_id + "/audit/lifecycle", role="admin")
        events = self.http(SERIES + self.series_id + "/audit", role="admin")
        require(audit["deleted"] and audit["generation"] == 1, "audit_tombstone_missing")
        audit_prefix = SERIES + self.series_id + "/audit/ingestion-jobs"
        page = self.http(audit_prefix, role="admin")
        own = {row["id"] for row in self.report["jobs"].values()}
        require(own <= {row["id"] for row in page["items"]}, "audit_deleted_jobs_missing")
        job_audit = [{"path": audit_prefix, "http": 200, "items": len(page["items"])}]
        for row in self.report["jobs"].values():
            for suffix in ("", "/events", "/attempts"):
                path = audit_prefix + "/" + row["id"] + suffix
                value = self.http(path, role="admin")
                require(bool(value), "audit_job_history_missing")
                job_audit.append(
                    {
                        "path": path,
                        "http": 200,
                        "item_count": len(value) if isinstance(value, list) else 1,
                    }
                )
        for suffix in (
            "",
            "/" + self.report["jobs"]["r1"]["id"],
            "/" + self.report["jobs"]["r1"]["id"] + "/events",
            "/" + self.report["jobs"]["r1"]["id"] + "/attempts",
        ):
            self.request(audit_prefix + suffix, role="reader", expected=403)
            self.request(audit_prefix + suffix, role="outsider", expected=404)
        for role in ("reader", "admin"):
            normal = self.http(JOBS.rstrip("/"), role=role)
            require(
                not own.intersection(row["id"] for row in normal["items"]),
                "deleted_jobs_present_in_normal_list",
            )
        self.checked(
            "deleted_read_paths",
            {
                "checks": codes,
                "audit_snapshot": audit,
                "audit_event_count": len(events["items"]),
                "admin_four_ingestion_audit_apis": job_audit,
            },
        )

    def legacy_smoke(self):
        """Read an existing Lesson 12 publication without rerunning evaluation."""
        before_calls = self.ledger()
        pointer_path = ROOT / "data/lesson12-latest-run.json"
        pointer = json.loads(pointer_path.read_text("utf-8"))
        run_dir = Path(pointer["run_dir"]).resolve()
        require(
            run_dir.is_relative_to((ROOT / "data/evaluation/runs").resolve()),
            "legacy_run_outside_project_data",
        )
        files = [pointer_path, *sorted(path for path in run_dir.rglob("*") if path.is_file())]
        hashes = {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in files
        }
        binding = json.loads((run_dir / "binding.json").read_text("utf-8"))
        catalog = json.loads((run_dir / "catalog.json").read_text("utf-8"))
        saved = binding["documents"]["travel-policy"]
        ref = {field: saved[field] for field in ("document_id", "chunk_set_id", "index_id")}
        response = self.http(
            "/api/v1/retrieval/search",
            role="admin",
            payload={"question": "650", "sources": [ref], "retrieval_mode": "keyword", "top_k": 1},
        )
        require(
            response["model_requests"] == response["model_input_tokens"] == 0
            and len(response["evidence"]) == 1
            and response["sources"] == [ref],
            "legacy_keyword_smoke_failed",
        )
        first = catalog["travel-policy"][1]
        path = (
            f"/api/v1/documents/{saved['document_id']}/chunk-sets/{saved['chunk_set_id']}"
            f"/indexes/{saved['index_id']}/citations/{first['id']}?start_char=0"
            f"&end_char={len(first['text'])}&text_sha256={first['sha256']}"
        )
        citation = self.http(path, role="admin")
        require(
            citation["text"] == first["text"] and citation["locations"],
            "legacy_existing_citation_changed",
        )
        raw = self.request(citation["locations"][0]["original_url"], role="admin").content
        require(
            sha256(raw).hexdigest() == saved["original_sha256"], "legacy_original_source_changed"
        )
        after = {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in files
        }
        require(hashes == after, "legacy_evaluation_files_changed")
        require(before_calls == self.ledger(), "legacy_smoke_called_model")
        self.checked(
            "old_legacy_namespace_read_smoke",
            {
                "run_id": pointer["run_id"],
                "reference": ref,
                "retrieval_http": 200,
                "top_k": 1,
                "model_requests": 0,
                "citation_http": 200,
                "citation_path": path,
                "citation_text_sha256": first["sha256"],
                "original_http": 200,
                "original_sha256": sha256(raw).hexdigest(),
                "protected_evaluation_file_sha256": hashes,
                "quality_evaluation_rerun": False,
            },
        )

    def delete(self):
        if not self.allow_opensearch_fault:
            return self._delete_impl()
        self.fault_service("stop", "maintenance-worker")
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                return self._delete_impl(pool)
        finally:
            try:
                self.fault_service("up", "opensearch")
                self.wait(self.backend_ready, "opensearch_fault_restoration_timeout", seconds=150)
            finally:
                self.fault_service("up", "maintenance-worker")

    def _delete_impl(self, pool=None):
        require("repair_vector" in self.report["checks"], "repair_phase_required")
        # The root operator must pause ingestion before this phase. Assert queue
        # state instead of manufacturing a job/attempt/checkpoint in PostgreSQL.
        queued = self.accept("r3")
        require(queued["status"] == "queued", "r3_requires_paused_ingestion_worker")
        require(not self.ledger(queued["id"]), "queued_fixture_already_called_model")
        self.http(
            SERIES + self.series_id + "/maintenance",
            role="reader",
            expected=403,
            payload={"kind": "repair", "expected_generation": 0},
        )
        self.http(SERIES + self.series_id + "/audit", role="reader", expected=403)
        if "logical_delete" not in self.report["checks"]:
            # Simulate an already-running external writer. Deletion commits while
            # cleanup's exclusive mutation lock waits for this shared lock.
            with mutation_guard(self.database, series_id=UUID(self.series_id)):
                # A real native write from a writer admitted before the tombstone.
                # Its deterministic extra point belongs solely to this fixture.
                target = next(
                    target for target in self.manifest()["targets"] if target["backend"] == "vector"
                )
                late = copy.deepcopy(target["items"][0])
                late["id"] = str(uuid5(NAMESPACE_URL, "lesson20/old-writer/" + self.series_id))
                qdrant, lexical = self.stores()
                try:
                    qdrant.upsert(target["name"], [late])
                    require(
                        bool(qdrant.retrieve(target["name"], [late["id"]])),
                        "old_writer_native_upsert_unconfirmed",
                    )
                finally:
                    qdrant.close()
                    lexical.close()
                value = self.http(
                    SERIES + self.series_id + "/lifecycle",
                    method="DELETE",
                    payload={"expected_generation": 0},
                )
                require(
                    value["deleted"] and value["generation"] == 1, "atomic_logical_delete_failed"
                )
                self.report["maintenance"]["cleanup"] = {
                    "id": value["maintenance_id"],
                    "kind": "cleanup",
                }
                self.report["checks"]["logical_delete"] = value
                self.save("tombstone_committed_old_writer_held")
                future = None
                if pool is not None:
                    # A local real worker owns precisely the same durable intent
                    # while the Linux maintenance poller is explicitly paused.
                    with self.database.sessions() as session:
                        active = list(
                            session.scalars(
                                select(DocumentMaintenanceRow.id).where(
                                    DocumentMaintenanceRow.status.in_(("queued", "running"))
                                )
                            )
                        )
                    require(
                        active == [UUID(value["maintenance_id"])],
                        "unrelated_active_maintenance_during_fault",
                    )
                    future = pool.submit(self.offline_worker)
                self.deny_deleted()
                lock_key = _lock_key(UUID(self.series_id)) & ((1 << 64) - 1)

                def waiting_for_old_writer():
                    with self.database.sessions() as session:
                        return bool(
                            session.scalar(
                                text(
                                    "SELECT count(*) FROM pg_locks WHERE locktype='advisory' "
                                    "AND NOT granted AND classid::bigint=:high "
                                    "AND objid::bigint=:low AND objsubid=1"
                                ),
                                {"high": lock_key >> 32, "low": lock_key & 0xFFFFFFFF},
                            )
                        )

                self.wait(waiting_for_old_writer, "cleanup_did_not_wait_for_old_writer", seconds=45)
                current = self.maintenance("cleanup", terminal=False)
                require(current["status"] != "succeeded", "cleanup_overtook_old_writer")
                self.checked(
                    "old_writer_cleanup_fence",
                    {
                        "cleanup_status_while_shared_lock": current["status"],
                        "tombstone_generation": 1,
                        "pg_advisory_exclusive_waiter_verified": True,
                        "old_writer_native_point_id": late["id"],
                    },
                )
            self.checked("logical_delete", value)
            if future is not None:
                require(future.result(timeout=90), "native_fault_worker_did_not_claim")
                failed = self.maintenance("cleanup", terminal=False)
                require(
                    failed["status"] in ("queued", "failed")
                    and failed["error_code"]
                    and failed["attempts"] >= 1,
                    "native_outage_not_durably_recorded",
                )
                require(
                    self.report.get("offline_fault_triggered", {}).get("real_service_stopped"),
                    "native_outage_hook_not_reached",
                )
                self.checked(
                    "native_partial_cleanup_outage",
                    {
                        "fault": self.report["offline_fault_triggered"],
                        "same_durable_maintenance_id": failed["id"],
                        "status_after_outage": failed["status"],
                        "error_code": failed["error_code"],
                        "attempts": failed["attempts"],
                        "persisted_progress": failed["result"].get("progress", []),
                    },
                )
        self.deny_deleted()
        self.http(
            SERIES + self.series_id + "/lifecycle",
            method="DELETE",
            expected=409,
            payload={"expected_generation": 0},
        )
        self.safe_ledger(no_new=True)

    def cleanup(self):
        require("logical_delete" in self.report["checks"], "delete_phase_required")
        result = self.maintenance("cleanup")
        if result["status"] != "succeeded":
            self.checked(
                "cleanup_outage_durable_failure",
                {
                    "status": result["status"],
                    "error_code": result["error_code"],
                    "attempts": result["attempts"],
                    "native_progress_persisted": bool(result["result"].get("progress")),
                },
            )
            self.deny_deleted()
            self.safe_ledger(no_new=True)
            return
        self.checked(
            "native_cleanup_complete",
            {"native_readback": self.exact_native(deleted=True), "maintenance_id": result["id"]},
        )
        self.deny_deleted()
        self.safe_ledger(no_new=True)

    def restore(self):
        # A failed original cleanup may be resumed through an explicit new intent.
        if "native_cleanup_complete" not in self.report["checks"]:
            result = self.maintenance("cleanup_retry", "cleanup", 1)
            require(result["status"] == "succeeded", "cleanup_retry_failed")
            self.checked(
                "native_cleanup_complete",
                {
                    "native_readback": self.exact_native(deleted=True),
                    "maintenance_id": result["id"],
                },
            )
        result = self.maintenance("restore", "restore", 1)
        require(result["status"] == "succeeded", "native_restore_failed")
        state = self.http(SERIES + self.series_id + "/lifecycle", role="reader")
        require(state["generation"] == 2 and not state["deleted"], "restore_not_published")
        self.checked(
            "restore_generation_two",
            {"lifecycle": state, "native_readback": self.exact_native(), "extra_model_calls": 0},
        )
        for name in ("r1", "r2"):
            self.ready_artifacts(name, FIXTURES[name][1])
            self.verify_quote(name)
        self.retrieval()
        self.safe_ledger(no_new=True)

    def final(self):
        require("restore_generation_two" in self.report["checks"], "restore_phase_required")
        # The operator resumes the Linux ingestion worker before final. The old
        # admission may already have been fenced by an administrator audit read
        # during deletion. A real post-restore delivery must preserve that closed
        # evidence and may not revive it or advance an attempt/model stage.
        before = self.job("r3")
        task_id = before["id"] + ":a1"
        delivery_before = self.task_logs(task_id)
        with self.database.sessions() as session:
            admitted_generation = session.get(IngestionJobRow, UUID(before["id"])).plan.get(
                "lifecycle_generation", 0
            )
        lifecycle = self.http(SERIES + self.series_id + "/lifecycle", role="admin")
        require(
            admitted_generation == 0 and lifecycle["generation"] == 2 and not lifecycle["deleted"],
            "restored_generation_proof_missing",
        )
        self.publisher.publish(UUID(before["id"]), attempt_no=1)

        def delivered():
            counts = self.task_logs(task_id)
            return (
                counts
                if counts["received"] > delivery_before["received"]
                and (counts["returned"] > delivery_before["returned"])
                else None
            )

        delivery_after = self.wait(delivered, "post_restore_old_message_not_consumed", seconds=75)
        result = self.terminal("r3", "failed", seconds=150)
        require(
            result["failure_code"] in ("document_deleted", "document_lifecycle_changed"),
            "stale_queued_job_not_lifecycle_fenced",
        )
        require(not self.ledger(result["id"]), "stale_queued_job_called_model")
        require(
            result["attempt_no"] == before["attempt_no"] == 1
            and result["result_document_id"] is None,
            "stale_queued_job_was_revived",
        )
        self.report["jobs"]["r3"]["source_sha256"] = result["source_sha256"]
        self.checked(
            "queued_old_generation_fenced",
            {
                "failure_code": result["failure_code"],
                "attempt_no": result["attempt_no"],
                "model_calls": 0,
                "admitted_lifecycle_generation": admitted_generation,
                "current_lifecycle_generation": lifecycle["generation"],
                "status_before_post_restore_delivery": before["status"],
                "failure_before_post_restore_delivery": before["failure_code"],
                "delivery_before": delivery_before,
                "delivery_after": delivery_after,
                "post_restore_old_message_consumed_by_linux_worker": True,
                "result_document_id": result["result_document_id"],
            },
        )
        self.safe_ledger(no_new=True)
        self.retrieval()
        self.legacy_smoke()
        after = histories()
        require(after == self.report["history_before"], "historical_verification_artifacts_changed")
        self.report["history_after"] = after
        self.report["model_ledger_after"] = self.ledger()
        self.report["actual_new_cost_micro_cny"] = sum(
            row["amount_micro_cny"] for row in self.safe_ledger()
        )
        self.report["native_after_restore"] = self.exact_native()
        self.report["status"] = "passed"
        self.save("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument(
        "--allow-opensearch-fault",
        action="store_true",
        help="Authorize scoped real OpenSearch outage during delete after other tests finish",
    )
    parser.add_argument(
        "--phase",
        choices=("prepare", "repair", "delete", "cleanup", "restore", "final"),
        required=True,
    )
    args = parser.parse_args()
    require(
        bool(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", args.base_url)),
        "base_url_must_be_local_http_origin",
    )
    verifier = None
    try:
        require(
            not args.allow_opensearch_fault or args.phase == "delete",
            "native_fault_flag_requires_delete_phase",
        )
        verifier = Verification(args.base_url, args.allow_opensearch_fault)
        verifier.discover()
        verifier.authorize()
        getattr(verifier, args.phase)()
        verifier.report.setdefault("phase_outcomes", {})[args.phase] = {
            "status": "passed",
            "finished_at": stamp(),
        }
        verifier.save(verifier.report["stage"])
        write_json(
            DIRECTORY / "run-archives" / (args.phase + "-" + stamp().replace(":", "-") + ".json"),
            verifier.report,
        )
    except Exception as exc:
        code = (
            str(exc)
            if isinstance(exc, VerificationError)
            else "native_verification_operation_failed"
        )
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,99}", code):
            code = "native_verification_operation_failed"
        if verifier is not None:
            verifier.report["status"] = "failed"
            verifier.report["failures"].append(
                {"at": stamp(), "stage": verifier.report["stage"], "code": code}
            )
            verifier.save("failed")
            write_json(
                DIRECTORY / "run-archives" / ("failed-" + stamp().replace(":", "-") + ".json"),
                verifier.report,
            )
        print(json.dumps({"status": "failed", "failure_code": code}), flush=True)
        return 1
    finally:
        if verifier is not None:
            verifier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
