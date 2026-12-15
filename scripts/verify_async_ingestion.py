"""Native lesson 18 proof: real OIDC, Redis, Linux prefork and durable checkpoints.

Run only after the reviewed migration, .env and ingestion image are ready:
    python -m scripts.verify_async_ingestion
Only this project's redis/ingestion-worker/ingestion-dispatcher are controlled.
Reports contain safe codes and IDs, never tokens, credentials or response bodies.
Fixed fixture identity and durable job IDs make reruns reuse paid work. Unknown
paid outcomes stop verification; they are never replaced with another paid job.
"""

import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import httpx2
from dotenv import dotenv_values
from sqlalchemy import func, select, text

from app.config import Settings
from app.database import (
    ChunkRow,
    ChunkSetRow,
    Database,
    DocumentRow,
    IngestionJobRow,
    KeywordIndexRow,
    KnowledgeBaseMembershipRow,
    ModelCallRow,
    VectorIndexRow,
)
from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import ChunkEngine
from app.documents.models import SectionContent
from app.documents.parsers import Utf8TextParser
from app.embeddings.budget import embedding_cost
from app.ingestion.transport import BrokerPublisher
from app.object_store import S3ObjectStore
from scripts.keycloak_demo import authorization_code_login
from scripts.verify_persistence import server

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson18"
REPORT = DIRECTORY / "http-verification.json"
SERVICES = {"redis", "ingestion-worker", "ingestion-dispatcher"}
TERMINAL = {"succeeded", "failed", "needs_review"}
GOOD = (
    "# 虚构星桥知识平台运行制度\n\n"
    "本文件是第十八课异步入库验收的虚构资料，不是实际企业制度。星桥平台设置资料登记员、"
    "知识库编辑员和审阅员三个职责。每份制度原文件先保存摘要，再生成带原文位置的检索分块。\n\n"
    "## 虚构银杉发布规则\n\n"
    "虚构银杉变更发布必须在周三完成技术复核。负责人记录变更编号、回滚窗口和批准人。"
    "审批通过以后保留原始文件、历史分块版本、向量索引和关键词索引，便于追溯引用来源。\n\n"
    "## 虚构故障恢复规则\n\n"
    "消息中间件短暂不可用时，原文件和任务意图仍应保存在持久层。后台分发器恢复后重新投递。"
    "已经执行完成的任务收到重复消息时不得再次调用付费模型。无法确定的执行结果等待人工核对。\n"
).encode()
BAD = b"# Fictional invalid UTF-8 fixture\n\xff\xfe\x80\n"
FIXTURES = {
    "success": ("lesson18-native-success-v1.md", GOOD),
    "bad_parse": ("lesson18-native-bad-parse-v1.md", BAD),
    "broker_outage": ("lesson18-native-broker-outage-v1.md", BAD),
    "revoked_actor": ("lesson18-native-revoked-actor-v1.md", GOOD),
    "worker_killed": ("lesson18-native-worker-killed-v1.md", GOOD),
}


class VerificationError(RuntimeError):
    """Implementation-owned safe failure code only."""


def require(condition, code):
    if not condition:
        raise VerificationError(code)


def stamp():
    return datetime.now(UTC).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def histories():
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for lesson in (12, 15, 17)
        for path in sorted((ROOT / f"data/lesson{lesson}").rglob("*.json"))
    }


class Verification:
    def __init__(self):
        self.settings = Settings()
        require(self.settings.access_mode == "oidc", "native_oidc_configuration_required")
        require(
            self.settings.ingestion_enabled
            and self.settings.storage_enabled
            and self.settings.vector_enabled
            and self.settings.keyword_enabled,
            "native_ingestion_configuration_required",
        )
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_job_budget_cny == Decimal("5"),
            "approved_model_budget_configuration_changed",
        )
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_text("utf-8"))
        require(self.bindings["issuer"] == self.settings.oidc_issuer, "issuer_binding_mismatch")
        self.values = dotenv_values(ROOT / ".env")
        self.database = Database(self.settings.database_url.get_secret_value())
        self.objects = S3ObjectStore(self.settings)
        self.publisher = BrokerPublisher(self.settings)
        self.tokens = {}
        self.client = httpx2.Client(timeout=25, trust_env=False)
        self.base = None
        self.report = (
            json.loads(REPORT.read_text("utf-8"))
            if REPORT.exists()
            else {
                "schema": "lesson18-native-verification-v1",
                "status": "running",
                "started_at": stamp(),
                "jobs": {},
                "checks": {},
                "failures": [],
                "history_before": histories(),
                "authentication_flow": "real-keycloak-authorization-code-s256-pkce",
                "credentials_persisted": False,
            }
        )
        require(
            self.report.get("schema") == "lesson18-native-verification-v1", "report_schema_changed"
        )
        expected = {key: sha256(raw).hexdigest() for key, (_, raw) in FIXTURES.items()}
        require(self.report.get("fixture_sha256", expected) == expected, "fixture_identity_changed")
        self.report["fixture_sha256"] = expected
        self.report["status"] = "running"
        self.save("preflight")

    def save(self, stage):
        self.report["stage"] = stage
        self.report["updated_at"] = stamp()
        write_json(REPORT, self.report)
        print(json.dumps({"stage": stage, "status": self.report["status"]}), flush=True)

    def checked(self, key, value):
        self.report["checks"][key] = value
        self.save(key)

    def compose(self, action, *services):
        require(set(services) <= SERVICES and services, "invalid_service_scope")
        arguments = {
            "up": ["up", "-d", "--no-deps"],
            "stop": ["stop", "--timeout", "10"],
            "kill": ["kill", "-s", "KILL"],
        }
        require(action in arguments, "invalid_service_action")
        result = subprocess.run(
            ["docker", "compose", *arguments[action], *services],
            cwd=ROOT,
            capture_output=True,
            timeout=75,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        # Docker output can contain infrastructure diagnostics. Persist only the
        # safe command identity and exit status, never raw stderr or configuration.
        record = {
            "at": stamp(),
            "action": action,
            "services": list(services),
            "exit_code": result.returncode,
        }
        with (DIRECTORY / "service-actions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        require(result.returncode == 0, "project_service_action_failed")

    def docker_text(self, arguments):
        result = subprocess.run(
            ["docker", *arguments],
            cwd=ROOT,
            capture_output=True,
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        require(result.returncode == 0, "project_service_observation_failed")
        return result.stdout.decode("utf-8", errors="replace")

    def state(self, service):
        require(service in SERVICES, "invalid_service_scope")
        identifier = self.docker_text(["compose", "ps", "-a", "-q", service]).strip()
        require(bool(re.fullmatch(r"[a-f0-9]{12,64}", identifier)), "service_container_missing")
        raw = self.docker_text(
            [
                "inspect",
                "--format",
                "{{json .State}}",
                identifier,
            ]
        )
        value = json.loads(raw)
        return {"running": value["Running"], "health": value.get("Health", {}).get("Status")}

    def wait(self, probe, code, seconds=90, interval=1):
        deadline, announced = time.monotonic() + seconds, time.monotonic()
        while True:
            result = probe()
            if result:
                return result
            require(time.monotonic() < deadline, code)
            if time.monotonic() - announced >= 25:
                print(json.dumps({"stage": self.report["stage"], "waiting": code}), flush=True)
                announced = time.monotonic()
            time.sleep(interval)

    def token(self, role):
        old = self.tokens.get(role)
        # The demo realm's access tokens expire after 120 seconds. Obtain a new
        # real code/PKCE session before expiry; no password grant in the app path.
        if old is None or time.monotonic() >= old[0]:
            password = self.values.get("DOCMIND_DEMO_" + role.upper() + "_PASSWORD")
            require(bool(password), "fictional_account_credentials_missing")
            result = authorization_code_login(
                "dm-" + role,
                password,
                issuer=self.settings.oidc_issuer,
                client_id=self.settings.oidc_client_id,
            )
            self.tokens[role] = (time.monotonic() + 75, result["access_token"])
        return self.tokens[role][1]

    def http(self, path, *, role="editor", expected=200, payload=None, raw=None, headers=None):
        actual_headers = dict(headers or {})
        if role:
            actual_headers["Authorization"] = "Bearer " + self.token(role)
        kwargs = {"headers": actual_headers}
        if payload is not None:
            kwargs["json"] = payload
        if raw is not None:
            kwargs["files"] = {"file": (raw[0], raw[1], "text/markdown")}
        response = self.client.request(
            "POST" if payload is not None or raw is not None else "GET",
            self.base + path,
            **kwargs,
        )
        require(response.status_code == expected, f"unexpected_http_{response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise VerificationError("invalid_application_json") from None

    def job(self, key, role="admin"):
        return self.http("/api/v1/ingestion-jobs/" + self.report["jobs"][key]["id"], role=role)

    def ledger(self, job_id=None):
        with self.database.sessions() as session:
            query = select(ModelCallRow).order_by(ModelCallRow.id)
            if job_id:
                query = query.where(ModelCallRow.job_id == UUID(str(job_id)))
            return [
                {
                    "id": str(row.id),
                    "job_id": str(row.job_id),
                    "status": row.status,
                    "amount_micro_cny": row.amount_micro_cny,
                    "reported_tokens": row.reported_tokens,
                    "reserved_tokens": row.reserved_tokens,
                    "model": row.model,
                    "operation": row.operation,
                }
                for row in session.scalars(query)
            ]

    def object_keys(self):
        # Read-only inventory is used to prove a denied request creates no object.
        paginator = self.objects.client.get_paginator("list_objects_v2")
        return sorted(
            item["Key"]
            for page in paginator.paginate(Bucket=self.objects.bucket)
            for item in page.get("Contents", [])
        )

    def counts(self):
        with self.database.sessions() as session:
            return [
                session.scalar(select(func.count()).select_from(model))
                for model in (IngestionJobRow, DocumentRow, ModelCallRow)
            ]

    def discover(self):
        """Recover even the HTTP-response/checkpoint gap without another submission."""
        actor = UUID(self.bindings["users"]["editor"]["principal_id"])
        kb = UUID(self.bindings["knowledge_bases"]["general"])
        with self.database.sessions() as session:
            for key, (filename, raw) in FIXTURES.items():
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
                    previous = self.report["jobs"].get(key)
                    require(
                        previous is None or previous["id"] == str(row.id), "checkpoint_job_changed"
                    )
                    self.report["jobs"][key] = {
                        **(previous or {}),
                        "id": str(row.id),
                        "target_document_id": str(row.target_document_id),
                    }
            own = {UUID(item["id"]) for item in self.report["jobs"].values()}
            foreign = list(
                session.scalars(
                    select(IngestionJobRow.id).where(
                        IngestionJobRow.status.in_(("uploading", "queued", "running")),
                        IngestionJobRow.id.not_in(own),
                    )
                )
            )
            require(not foreign, "unrelated_active_ingestion_jobs_require_operator_review")
        self.save("existing_jobs_recovered")

    def submit(self, key):
        if key in self.report["jobs"]:
            return self.job(key)
        self.save("submitting_" + key)
        kb = self.bindings["knowledge_bases"]["general"]
        body = self.http(
            "/api/v1/ingestion-jobs?knowledge_base_id="
            + kb
            + "&max_chars=128&overlap_chars=16&include_heading=false",
            raw=FIXTURES[key],
            expected=202,
        )
        self.report["jobs"][key] = {
            "id": str(UUID(body["id"])),
            "target_document_id": str(UUID(body["target_document_id"])),
            "accepted_http_status": 202,
            "accepted_status": body["status"],
            "accepted_result_document_id": body["result_document_id"],
            "accepted_delivery_state": body["delivery_state"],
        }
        self.save("accepted_" + key)
        return body

    def no_document_or_model(self, key):
        saved = self.report["jobs"][key]
        with self.database.sessions() as session:
            require(
                session.get(DocumentRow, UUID(saved["target_document_id"])) is None,
                "unexpected_document_before_processing",
            )
        require(not self.ledger(saved["id"]), "unexpected_billable_call")

    def terminal(self, key, expected, failure=None, seconds=150):
        def probe():
            value = self.job(key)
            if value["status"] in TERMINAL:
                require(value["status"] == expected, "unexpected_terminal_" + value["status"])
                require(
                    failure is None or value["failure_code"] == failure, "unexpected_failure_code"
                )
                return value
            return None

        return self.wait(probe, "job_terminal_timeout", seconds=seconds)

    def source_hash(self, key):
        with self.database.sessions() as session:
            row = session.get(IngestionJobRow, UUID(self.report["jobs"][key]["id"]))
            require(
                str(row.principal_id) == self.bindings["users"]["editor"]["principal_id"],
                "stored_actor_changed",
            )
            raw = self.objects.read(row.object_key, row.source_size_bytes)
            require(
                raw == FIXTURES[key][1] and sha256(raw).hexdigest() == row.source_sha256,
                "original_source_hash_mismatch",
            )
        return {"sha256_verified": True, "stored_actor_verified": True}

    def receipts(self, key):
        job_id = self.report["jobs"][key]["id"]
        raw = self.docker_text(["compose", "logs", "--no-color", "ingestion-worker"])
        # Never save raw Celery logs: broker diagnostics can include credentials.
        records = [line for line in raw.splitlines() if f"[{job_id}] received" in line]
        return len(records)

    def returned(self, key):
        job_id = self.report["jobs"][key]["id"]
        raw = self.docker_text(["compose", "logs", "--no-color", "ingestion-worker"])
        return sum(f"[{job_id}] succeeded" in line for line in raw.splitlines())

    def duplicate(self, key):
        before_job = self.job(key)
        path = "/api/v1/ingestion-jobs/" + before_job["id"] + "/events"
        before_events = self.http(path, role="admin")
        before_ledger = self.ledger()
        received_before = self.receipts(key)
        expected_prior_returns = received_before - int(key == "worker_killed")
        self.wait(
            lambda: self.returned(key) >= expected_prior_returns,
            "original_worker_invocation_not_finished",
            seconds=30,
        )
        returned_before = self.returned(key)
        self.publisher.publish(UUID(before_job["id"]))
        self.publisher.publish(UUID(before_job["id"]))
        self.wait(
            lambda: self.receipts(key) >= received_before + 2,
            "linux_worker_duplicate_receipts_missing",
            seconds=45,
        )

        # A received log precedes child execution. Both task-success log entries
        # establish the children have returned before the no-side-effect check.
        def completed():
            return self.returned(key) >= returned_before + 2

        self.wait(completed, "linux_worker_duplicate_completion_missing", seconds=45)
        require(self.job(key) == before_job, "duplicate_changed_job")
        require(self.http(path, role="admin") == before_events, "duplicate_changed_events")
        require(self.ledger() == before_ledger, "duplicate_changed_model_ledger")
        return {
            "messages_published": 2,
            "new_linux_worker_receipts": self.receipts(key) - received_before,
            "new_linux_worker_returns": self.returned(key) - returned_before,
            "job_unchanged": True,
            "events_unchanged": True,
            "model_ledger_unchanged": True,
        }

    def authorize(self):
        for role in ("admin", "editor", "reader", "outsider"):
            value = self.http("/api/v1/access/context", role=role)
            require(
                value["principal_id"] == self.bindings["users"][role]["principal_id"],
                "real_subject_principal_binding_mismatch",
            )
        self.checked("real_oidc_subjects", {"subjects_verified": 4, "tokens_persisted": False})

    def success(self):
        self.save("successful_ingestion")
        body = self.submit("success")
        if body["status"] == "queued":
            require(body["result_document_id"] is None, "http_performed_document_processing")
            self.no_document_or_model("success")
            proof = self.source_hash("success")
            proof.update(
                {
                    "http_status": 202,
                    "queued_before_worker_start": True,
                    "parsed_document_absent": True,
                    "model_calls_absent": True,
                }
            )
            self.checked("admission_before_processing", proof)
        else:
            require(
                "admission_before_processing" in self.report["checks"],
                "missing_original_admission_evidence",
            )
        self.compose("up", "ingestion-worker", "ingestion-dispatcher")
        body = self.terminal("success", "succeeded")
        require(
            body["progress"]
            == {
                "completed_stages": 6,
                "total_stages": 6,
                "basis": "completed_stages_not_elapsed_time",
            },
            "incorrect_progress_contract",
        )
        events = self.http("/api/v1/ingestion-jobs/" + body["id"] + "/events", role="reader")
        require(
            [item["sequence"] for item in events] == list(range(1, len(events) + 1)),
            "event_sequence_not_contiguous",
        )
        stages = [item["stage"] for item in events]
        require(
            set(
                (
                    "parsing",
                    "persisting",
                    "chunking",
                    "embedding",
                    "vector_indexing",
                    "keyword_indexing",
                    "complete",
                )
            )
            <= set(stages),
            "real_stage_events_missing",
        )
        with self.database.sessions() as session:
            document = session.get(DocumentRow, UUID(body["result_document_id"]))
            chunks = session.get(ChunkSetRow, UUID(body["chunk_set_id"]))
            vector = session.get(VectorIndexRow, UUID(body["vector_index_id"]))
            keyword = session.get(KeywordIndexRow, UUID(body["keyword_index_id"]))
            require(
                document.status == "parsed" and vector.state == keyword.state == "ready",
                "native_artifacts_not_ready",
            )
            require(
                1 < chunks.chunk_count <= 10
                and vector.point_count == keyword.point_count == chunks.chunk_count,
                "native_artifact_count_mismatch",
            )
            require(
                session.scalar(
                    select(func.count())
                    .select_from(ChunkRow)
                    .where(ChunkRow.chunk_set_id == chunks.id)
                )
                == chunks.chunk_count,
                "native_chunks_missing",
            )
            chunk_count = chunks.chunk_count
        ledger = self.ledger(body["id"])
        require(
            len(ledger) == 1
            and ledger[0]["status"] == "succeeded"
            and ledger[0]["model"] == "text-embedding-v4",
            "single_real_embedding_batch_missing",
        )
        self.checked(
            "successful_native_pipeline",
            {
                "job_id": body["id"],
                "document_id": body["result_document_id"],
                "chunk_set_id": body["chunk_set_id"],
                "vector_index_id": body["vector_index_id"],
                "keyword_index_id": body["keyword_index_id"],
                "chunk_count": chunk_count,
                "events": events,
                "model_calls": ledger,
                "progress": body["progress"],
            },
        )

    def reads_and_security(self):
        job = self.job("success", role="reader")
        before, objects = self.counts(), self.object_keys()
        kb = self.bindings["knowledge_bases"]["general"]
        denied = self.http(
            "/api/v1/ingestion-jobs?knowledge_base_id=" + kb,
            role="reader",
            raw=("lesson18-denied.md", BAD),
            expected=403,
        )
        require(
            self.counts() == before and self.object_keys() == objects,
            "reader_denial_created_side_effect",
        )
        path = "/api/v1/ingestion-jobs/" + job["id"]
        outsider = self.http(path, role="outsider", expected=404)
        unknown = self.http("/api/v1/ingestion-jobs/" + str(uuid4()), role="outsider", expected=404)
        require(
            outsider["error"]["code"] == unknown["error"]["code"],
            "cross_organization_existence_disclosed",
        )
        other_kb = self.bindings["knowledge_bases"]["board_private"]
        restricted = self.http(
            path, role="admin", expected=404, headers={"X-DocMind-Knowledge-Base-ID": other_kb}
        )
        listing = self.http("/api/v1/ingestion-jobs?limit=100", role="reader")
        require(
            any(item["id"] == job["id"] for item in listing["items"]), "reader_list_missing_job"
        )
        source = {
            "document_id": job["result_document_id"],
            "chunk_set_id": job["chunk_set_id"],
            "index_id": job["vector_index_id"],
        }
        baseline = self.ledger()
        evidence = self.http(
            "/api/v1/retrieval/search",
            role="reader",
            payload={
                "question": "虚构银杉",
                "sources": [source],
                "retrieval_mode": "keyword",
                "candidate_k": 5,
                "top_k": 3,
                "max_context_chars": 1200,
                "rerank": False,
                "rewrite_query": False,
            },
        )
        require(
            evidence["status"] == "evidence" and evidence["model_requests"] == 0,
            "keyword_native_evidence_missing",
        )
        prefix = f"/api/v1/documents/{source['document_id']}/chunk-sets/{source['chunk_set_id']}"
        snapshot = self.http(prefix + "/source", role="reader")
        chunks = self.http(prefix + "/chunks", role="reader")["items"]
        sections = {number: item["text"] for number, item in enumerate(snapshot["sections"], 1)}
        for chunk in chunks:
            require(
                sha256(chunk["text"].encode()).hexdigest() == chunk["sha256"],
                "chunk_text_digest_mismatch",
            )
            for citation in chunk["citations"]:
                original = sections[citation["section_index"]]
                require(
                    original[citation["start_char"] : citation["end_char"]]
                    == chunk["text"][citation["chunk_start_char"] : citation["chunk_end_char"]],
                    "citation_source_slice_mismatch",
                )
        chunk = chunks[0]
        start, end = (
            chunk["citations"][0]["chunk_start_char"],
            chunk["citations"][0]["chunk_end_char"],
        )
        quote = self.http(
            prefix
            + f"/indexes/{source['index_id']}/citations/{chunk['id']}"
            + f"?start_char={start}&end_char={end}&text_sha256={chunk['sha256']}",
            role="reader",
        )
        require(
            quote["text"] == chunk["text"][start:end] and quote["locations"],
            "dedicated_citation_readback_mismatch",
        )
        require(self.ledger() == baseline, "read_or_security_probe_called_model")
        self.checked(
            "read_security_and_keyword_citations",
            {
                "reader_submit_http": 403,
                "reader_error_code": denied["error"]["code"],
                "reader_job_and_list_http": 200,
                "cross_organization_http": 404,
                "unknown_job_http": 404,
                "cross_knowledge_base_http": 404,
                "restricted_error_code": restricted["error"]["code"],
                "denied_job_document_object_and_model_counts_unchanged": True,
                "keyword_evidence_count": len(evidence["evidence"]),
                "model_requests": 0,
                "all_chunk_citation_slices_verified": True,
                "dedicated_citation_readback_verified": True,
            },
        )

    def bad_parse(self):
        self.save("invalid_utf8_parsing")
        self.submit("bad_parse")
        body = self.terminal("bad_parse", "failed", "invalid_encoding")
        self.no_document_or_model("bad_parse")
        self.checked(
            "invalid_utf8_parse_failure",
            {
                "job_id": body["id"],
                "status": body["status"],
                "stage": body["stage"],
                "failure_code": body["failure_code"],
                "model_calls": 0,
            },
        )

    def broker_outage(self):
        if "broker_recovery" in self.report["checks"]:
            return
        if "broker_outage_admission" in self.report["checks"]:
            # Resume recovery against the same original outbox/job after a prior
            # readiness timeout; do not repeat an already proved admission.
            self.compose("up", "redis")
            self.wait(lambda: self.state("redis")["health"] == "healthy", "redis_health_timeout")
            self.wait(lambda: self._ready(), "broker_recovered_readiness_missing", seconds=45)
            result = self.terminal("broker_outage", "failed", "invalid_encoding", seconds=150)
            self.no_document_or_model("broker_outage")
            self.checked(
                "broker_recovery",
                {
                    "job_id": result["id"],
                    "status": result["status"],
                    "failure_code": result["failure_code"],
                    "model_calls": 0,
                    "producer_consumer_reconnected": True,
                    "readiness_http": 200,
                },
            )
            return
        self.save("broker_outage")
        self.compose("stop", "redis")
        try:
            self.wait(lambda: not self.state("redis")["running"], "redis_did_not_stop", seconds=20)
            self.wait(lambda: self._unready(), "broker_unavailable_readiness_missing", seconds=35)
            value = self.submit("broker_outage")
            require(value["status"] == "queued", "broker_outage_submission_not_queued")
            self.no_document_or_model("broker_outage")

            def dispatch_failed():
                job = self.job("broker_outage")
                return (
                    job
                    if job["dispatch_attempts"] > 0
                    and job["last_dispatch_error_code"] == "ingestion_broker_unavailable"
                    else None
                )

            failed = self.wait(dispatch_failed, "durable_outbox_failure_missing", seconds=80)
            require(self.state("ingestion-dispatcher")["running"], "dispatcher_stopped_with_broker")
            self.checked(
                "broker_outage_admission",
                {
                    "http_status": 202,
                    "readiness_http": 503,
                    "dispatcher_running": True,
                    "dispatch_attempts": failed["dispatch_attempts"],
                    "last_dispatch_error_code": failed["last_dispatch_error_code"],
                },
            )
        finally:
            self.compose("up", "redis")
        self.wait(lambda: self.state("redis")["health"] == "healthy", "redis_health_timeout")
        self.wait(lambda: self._ready(), "broker_recovered_readiness_missing", seconds=45)
        result = self.terminal("broker_outage", "failed", "invalid_encoding", seconds=150)
        self.no_document_or_model("broker_outage")
        self.checked(
            "broker_recovery",
            {
                "job_id": result["id"],
                "status": result["status"],
                "failure_code": result["failure_code"],
                "model_calls": 0,
                "producer_consumer_reconnected": True,
                "readiness_http": 200,
            },
        )

    def _unready(self):
        response = self.client.get(self.base + "/ready")
        return (
            response.status_code == 503 and response.json().get("ingestion_broker") == "unavailable"
        )

    def _ready(self):
        response = self.client.get(self.base + "/ready")
        return response.status_code == 200 and response.json().get("ingestion_broker") == "ok"

    def grant(self, active=None):
        kb = UUID(self.bindings["knowledge_bases"]["general"])
        actor = UUID(self.bindings["users"]["editor"]["principal_id"])
        with self.database.sessions.begin() as session:
            row = session.get(KnowledgeBaseMembershipRow, (kb, actor), with_for_update=True)
            require(row is not None and row.role == "editor", "editor_fixture_grant_missing")
            old = row.active
            if active is not None:
                row.active = active
        return old

    def revoked_actor(self):
        if "current_permission_at_execution" in self.report["checks"]:
            return
        self.save("revoking_actor_before_execution")
        self.compose("stop", "ingestion-worker")
        self.submit("revoked_actor")
        self.no_document_or_model("revoked_actor")
        require(self.grant() is True, "editor_grant_was_already_inactive")
        self.report["grant_original_active"] = True
        self.report["grant_restore_required"] = True
        self.save("grant_restore_checkpoint")
        try:
            require(self.grant(False), "editor_grant_was_already_inactive")
            self.compose("up", "ingestion-worker")
            result = self.terminal("revoked_actor", "failed", "ingestion_actor_access_revoked")
            self.no_document_or_model("revoked_actor")
            self.checked(
                "current_permission_at_execution",
                {
                    "job_id": result["id"],
                    "status": result["status"],
                    "failure_code": result["failure_code"],
                    "model_calls": 0,
                    "stored_actor_reauthorized_without_queued_jwt": True,
                },
            )
        finally:
            # On an interrupted probe, prevent a still-queued good fixture from
            # executing with restored permissions and spending another model call.
            if self.job("revoked_actor")["status"] not in TERMINAL:
                self.compose("stop", "ingestion-worker")
            self.grant(self.report["grant_original_active"])
            self.report["grant_restore_required"] = False
            self.save("editor_grant_restored")

    def lock_waiter(self, target):
        key = target.int % (1 << 63)
        with self.database.sessions() as session:
            return (
                session.scalar(
                    text(
                        "SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND NOT granted "
                        "AND classid::bigint=:high AND objid::bigint=:low AND objsubid=1"
                    ),
                    {"high": key >> 32, "low": key & 0xFFFFFFFF},
                )
                > 0
            )

    def worker_killed(self):
        if "linux_prefork_interruption" in self.report["checks"]:
            return
        self.save("linux_prefork_interruption")
        self.compose("stop", "ingestion-worker")
        result = self.submit("worker_killed")
        if result["status"] == "needs_review":
            require(self.report.get("crash_kill_confirmed"), "unproven_previous_interruption")
        else:
            require(result["status"] == "queued", "crash_fixture_not_safe_to_resume")
            target = UUID(result["target_document_id"])
            self.token("admin")
            self.no_document_or_model("worker_killed")
            # PostgreSQL's same advisory key as DocumentStorage.materialize.
            # Its 5s lock timeout means the positive pg_locks observation must
            # trigger KILL immediately; no artificial job-state mutation is used.
            with self.database.engine.connect() as connection:
                transaction = connection.begin()
                connection.execute(
                    text("SELECT pg_advisory_xact_lock(:key)"), {"key": target.int % (1 << 63)}
                )
                try:
                    self.compose("up", "ingestion-worker")
                    self.wait(
                        lambda: self.lock_waiter(target),
                        "real_materialization_lock_wait_missing",
                        seconds=45,
                        interval=0.05,
                    )
                    self.compose("kill", "ingestion-worker")
                    require(
                        not self.state("ingestion-worker")["running"], "linux_worker_not_killed"
                    )
                    live = self.job("worker_killed")
                    require(
                        live["status"] == "running" and live["stage"] == "persisting",
                        "worker_not_blocked_in_real_persistence",
                    )
                    self.no_document_or_model("worker_killed")
                    self.report["crash_kill_confirmed"] = True
                    self.report["crash_blocked_stage"] = "persisting"
                    self.save("linux_worker_killed_awaiting_lease")
                finally:
                    # Keep the original lock until the worker is confirmed dead.
                    # Failure of the observation must not release a good job into
                    # a paid phase while a verifier error is being reported.
                    if self.state("ingestion-worker")["running"]:
                        self.compose("kill", "ingestion-worker")
                    transaction.rollback()
            self.terminal(
                "worker_killed",
                "needs_review",
                "ingestion_lease_expired",
                seconds=self.settings.ingestion_lease_seconds + 35,
            )
        result = self.job("worker_killed")
        require(result["delivery_state"] == "claimed", "crashed_job_lost_claimed_outbox")
        self.no_document_or_model("worker_killed")
        self.compose("up", "ingestion-worker")
        duplicate = self.duplicate("worker_killed")
        self.checked(
            "linux_prefork_interruption",
            {
                "job_id": result["id"],
                "blocked_stage": "persisting",
                "native_pg_advisory_wait_observed": True,
                "linux_worker_signal": "SIGKILL",
                "status": result["status"],
                "failure_code": result["failure_code"],
                "delivery_state": result["delivery_state"],
                "model_calls": 0,
                "duplicate_after_restart": duplicate,
            },
        )

    def finalize(self):
        own = []
        for key, saved in self.report["jobs"].items():
            rows = self.ledger(saved["id"])
            require(key == "success" or not rows, "non_success_probe_called_model")
            own.extend(rows)
        require(len(own) == 1 and own[0]["status"] == "succeeded", "unknown_or_extra_paid_outcome")
        total = sum(item["amount_micro_cny"] for item in own)
        require(total <= 1_000_000, "native_verification_budget_exceeded")
        before_path = DIRECTORY / "before-migration.json"
        if before_path.exists():
            before = json.loads(before_path.read_text("utf-8"))
            count = before.get("model_calls_before")
            if type(count) is int:
                require(len(self.ledger()) == count + 1, "global_model_ledger_delta_not_one")
        require(
            histories() == self.report["history_before"], "historical_evaluation_artifacts_changed"
        )
        self.compose("up", "redis", "ingestion-worker", "ingestion-dispatcher")
        self.wait(lambda: self._ready(), "final_readiness_missing", seconds=45)
        require(all(self.state(name)["running"] for name in SERVICES), "final_services_not_running")
        self.checked(
            "budget_history_and_service_restoration",
            {
                "model_calls": own,
                "total_micro_cny": total,
                "limit_micro_cny": 1_000_000,
                "reserved_or_uncertain_calls": 0,
                "historical_lessons_12_15_17_unchanged": True,
                "services_running": sorted(SERVICES),
                "readiness_http": 200,
            },
        )
        self.report["status"] = "passed"
        self.report["finished_at"] = stamp()
        self.save("complete")

    def run(self):
        self.discover()
        if self.report.get("grant_restore_required"):
            # A previous process may have died between revocation and finally.
            self.compose("stop", "ingestion-worker")
            self.grant(self.report["grant_original_active"])
            self.report["grant_restore_required"] = False
            self.save("interrupted_grant_restored")
            raise VerificationError("interrupted_permission_probe_requires_review")
        # Pure local parsing/chunking establishes one <=10-input batch before a
        # worker can reach the provider; no tokenizer request is made.
        parsed = Utf8TextParser(".md", "markdown").parse(GOOD)
        chunks, _ = ChunkEngine(
            ChunkPolicy(max_chars=128, overlap_chars=16, include_heading=False),
            10,
            10000,
            1000,
        ).build(UUID(int=1), [SectionContent(text=s.text) for s in parsed.sections], "markdown")
        require(1 < len(chunks) <= 10, "fixture_exceeds_single_batch")
        planned = embedding_cost(len(chunks) * 8192)
        require(planned <= 1_000_000, "batch_upper_bound_exceeds_approved_budget")
        self.report["maximum_embedding_batch_micro_cny"] = planned
        self.report["planned_chunk_count"] = len(chunks)
        # Existing good safety fixtures must not be released alongside the success
        # worker. A confirmed killed job may finish its existing lease audit.
        for key in ("revoked_actor", "worker_killed"):
            if key not in self.report["jobs"]:
                continue
            with self.database.sessions() as session:
                row = session.get(IngestionJobRow, UUID(self.report["jobs"][key]["id"]))
                if row.status in {"queued", "running", "uploading"}:
                    require(
                        key == "worker_killed"
                        and row.status == "running"
                        and self.report.get("crash_kill_confirmed"),
                        "unfinished_good_safety_fixture_requires_review",
                    )
        self.compose("up", "redis")
        self.wait(lambda: self.state("redis")["health"] == "healthy", "redis_health_timeout")
        # Never stop a running paid job on resume. Await its existing outcome;
        # failure/unknown outcomes remain bound to that job and stop this run.
        with server(startup_timeout_seconds=45) as base:
            self.base = base
            self.authorize()
            if self.report.get("crash_kill_confirmed") and "worker_killed" in self.report["jobs"]:
                self.terminal(
                    "worker_killed",
                    "needs_review",
                    "ingestion_lease_expired",
                    seconds=self.settings.ingestion_lease_seconds + 35,
                )
            if "success" in self.report["jobs"]:
                current = self.job("success")
                if current["status"] == "running":
                    self.terminal("success", "succeeded")
                require(
                    current["status"] not in {"failed", "needs_review"},
                    "existing_paid_job_requires_review_no_automatic_replay",
                )
            self.compose("stop", "ingestion-worker", "ingestion-dispatcher")
            self.success()
            self.reads_and_security()
            self.bad_parse()
            if "completed_job_duplicate" not in self.report["checks"]:
                self.checked("completed_job_duplicate", self.duplicate("success"))
            self.broker_outage()
            self.revoked_actor()
            self.worker_killed()
            self.finalize()

    def close(self):
        self.tokens.clear()
        for value in (self.client, self.publisher, self.objects, self.database):
            try:
                value.close()
            except Exception:
                print(json.dumps({"event": "verification_resource_cleanup_failed"}), flush=True)


def main():
    verifier = None
    try:
        verifier = Verification()
        verifier.run()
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
            try:
                calls = {
                    key: verifier.ledger(saved["id"])
                    for key, saved in verifier.report["jobs"].items()
                }
                verifier.report["failure_model_audit"] = {
                    "calls_by_fixture": calls,
                    "total_micro_cny_including_reserved_or_uncertain": sum(
                        row["amount_micro_cny"] for rows in calls.values() for row in rows
                    ),
                    "automatic_paid_replay": False,
                }
            except Exception:
                verifier.report["failure_model_audit"] = {
                    "status": "ledger_temporarily_unavailable_manual_review_required",
                    "automatic_paid_replay": False,
                }
            verifier.save("failed")
        print(json.dumps({"status": "failed", "failure_code": code}), flush=True)
        return 1
    finally:
        if verifier is not None:
            verifier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
