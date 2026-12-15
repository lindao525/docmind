"""Lesson 19 native acceptance: real PKCE, generation fencing and immutable versions.

Run after migration 0011 and the current Linux worker image are installed:
    python -m scripts.verify_ingestion_recovery_versions
Optional --base-url uses an already running local API. The default starts a
temporary API. Only docmind's worker, dispatcher and OpenSearch are controlled.
Fixed idempotency keys, fixture names and durable checkpoints reuse paid work.
No production job, attempt, billing row or checkpoint is modified by this tool.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx2
from dotenv import dotenv_values
from sqlalchemy import func, select

from app.access.context import AccessContext, access_scope
from app.config import Settings
from app.database import (
    ChunkRow,
    ChunkSetRow,
    Database,
    DocumentRevisionRow,
    DocumentSeriesRow,
    IngestionAttemptRow,
    IngestionEmbeddingRow,
    IngestionIdempotencyRow,
    IngestionJobRow,
    KeywordIndexRow,
    VectorIndexRow,
)
from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import ChunkEngine
from app.documents.models import SectionContent
from app.documents.parsers import Utf8TextParser
from app.embeddings.budget import embedding_cost
from app.errors import APIError
from app.ingestion.celery_app import INGESTION_QUEUE, INGESTION_TASK, create_celery
from app.ingestion.transport import BrokerPublisher
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.object_store import S3ObjectStore
from app.retrieval.models import IndexReference
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.verify_async_ingestion import (
    GOOD as LEGACY_GOOD,
)
from scripts.verify_async_ingestion import (
    Verification as PreviousVerification,
)
from scripts.verify_async_ingestion import (
    VerificationError,
    require,
    stamp,
    write_json,
)
from scripts.verify_persistence import server

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson19"
REPORT = DIRECTORY / "http-verification.json"
SERVICES = {"ingestion-worker", "ingestion-dispatcher", "opensearch"}
LEGACY_JOB = "861d949b-1f2b-45fe-894c-5bfdb6707f25"
JOB_PATH = "/api/v1/ingestion-jobs/"
SERIES_PATH = "/api/v1/document-series/"
OPTIONS = "max_chars=128&overlap_chars=16&include_heading=false"
BAD = b"# Fictional lesson 19 invalid UTF-8\n\xff\xfe\x80\n"


def sample(label):
    return (
        f"# 第十九课虚构星桥制度 {label}\n\n"
        "本文完全虚构，仅用于知识库版本与恢复验收。登记员保存原文件与摘要，编辑员提交修订。"
        "星桥发布窗口设为周三，保留批准记录和历史引用。\n\n"
        f"版本标记为 {label}。恢复过程沿用同一个任务预算，已有完整向量检查点时不再次调用模型。"
        "索引全部确认后才发布新版本，旧版原文与引用仍可读取。\n"
    ).encode()


FIXTURES = {
    "a": ("lesson19-native-series-r1.md", sample("A")),
    "r2": ("lesson19-native-series-r2.md", BAD),
    "r3": ("lesson19-native-series-r3.md", sample("B")),
    "r4": ("lesson19-native-series-r4.md", sample("C")),
    "r5": ("lesson19-native-series-r5.md", sample("D")),
    "r6": ("lesson19-native-series-r6.md", sample("E")),
}


def key(label):
    return '"' + str(uuid5(NAMESPACE_URL, "docmind/lesson19/native/" + label)) + '"'


def histories():
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for lesson in (12, 15, 17, 18)
        for path in sorted((ROOT / f"data/lesson{lesson}").rglob("*.json"))
    }


class Verification(PreviousVerification):
    """Reuse only read-only/OIDC helpers; never initialize or save the old report."""

    def __init__(self):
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
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_text("utf-8"))
        require(self.bindings["issuer"] == self.settings.oidc_issuer, "issuer_binding_mismatch")
        require(
            DIRECTORY.resolve().drive.lower() == "d:", "verification_data_must_reside_on_d_drive"
        )
        self.values = dotenv_values(ROOT / ".env")
        self.database = Database(self.settings.database_url.get_secret_value())
        self.objects = S3ObjectStore(self.settings)
        self.publisher = BrokerPublisher(self.settings)
        self.client = httpx2.Client(timeout=30, trust_env=False)
        self.tokens, self.base = {}, None
        self.report = (
            json.loads(REPORT.read_text("utf-8"))
            if REPORT.exists()
            else {
                "schema": "lesson19-native-recovery-versions-v1",
                "started_at": stamp(),
                "jobs": {"legacy": {"id": LEGACY_JOB}},
                "checks": {},
                "failures": [],
                "history_before": histories(),
                "model_call_ids_before": [row["id"] for row in self.ledger()],
                "authentication_flow": "real-keycloak-authorization-code-s256-pkce",
                "credentials_persisted": False,
            }
        )
        require(
            self.report.get("schema") == "lesson19-native-recovery-versions-v1",
            "report_schema_changed",
        )
        expected = {name: sha256(raw).hexdigest() for name, (_, raw) in FIXTURES.items()}
        require(self.report.get("fixture_sha256", expected) == expected, "fixture_identity_changed")
        self.report["fixture_sha256"] = expected
        self.report["idempotency_keys"] = {
            name: key(name) for name in (*FIXTURES, "legacy-retry", "stale-cas")
        }
        self.report["status"] = "running"
        self.save("preflight")

    def save(self, stage):
        self.report["stage"], self.report["updated_at"] = stage, stamp()
        write_json(REPORT, self.report)
        print(json.dumps({"stage": stage, "status": self.report["status"]}), flush=True)

    def compose(self, action, *services):
        require(bool(services) and set(services) <= SERVICES, "invalid_service_scope")
        options = {"up": ["up", "-d", "--no-deps"], "stop": ["stop", "--timeout", "15"]}
        require(action in options, "invalid_service_action")
        result = subprocess.run(
            ["docker", "compose", "--project-name", "docmind", *options[action], *services],
            cwd=ROOT,
            capture_output=True,
            timeout=90,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        with (DIRECTORY / "service-actions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "at": stamp(),
                        "action": action,
                        "services": services,
                        "exit_code": result.returncode,
                    }
                )
                + "\n"
            )
        require(result.returncode == 0, "project_service_action_failed")

    def state(self, service):
        require(service in SERVICES, "invalid_service_scope")
        identifier = self.docker_text(["compose", "ps", "-a", "-q", service]).strip()
        require(bool(re.fullmatch(r"[a-f0-9]{12,64}", identifier)), "service_container_missing")
        value = json.loads(self.docker_text(["inspect", "--format", "{{json .State}}", identifier]))
        return {"running": value["Running"], "health": value.get("Health", {}).get("Status")}

    def opensearch_ready(self):
        """Require a running project container and authenticated CA-verified HTTPS.

        This service intentionally has no Docker healthcheck. Running alone is
        not readiness: the native client verifies TLS, credentials and the actual
        OpenSearch distribution before this probe can return True.
        """
        if not self.state("opensearch")["running"]:
            return False
        store = OpenSearchStore(self.settings)
        try:
            store.check()
            return True
        except APIError:
            return False
        finally:
            store.close()

    def request(self, path, *, role="editor", expected=200, payload=None, raw=None, headers=None):
        actual_headers = dict(headers or {})
        if role:
            actual_headers["Authorization"] = "Bearer " + self.token(role)
        kwargs = {"headers": actual_headers}
        if payload is not None:
            kwargs["json"] = payload
        if raw is not None:
            kwargs["files"] = {"file": (raw[0], raw[1], "text/markdown")}
        response = self.client.request(
            "POST" if payload is not None or raw is not None else "GET", self.base + path, **kwargs
        )
        accepted = expected if isinstance(expected, tuple) else (expected,)
        require(response.status_code in accepted, f"unexpected_http_{response.status_code}")
        return response

    def http(self, path, **kwargs):
        try:
            return self.request(path, **kwargs).json()
        except ValueError:
            raise VerificationError("invalid_application_json") from None

    def discover(self):
        actor = UUID(self.bindings["users"]["editor"]["principal_id"])
        kb = UUID(self.bindings["knowledge_bases"]["general"])
        old = json.loads((ROOT / "data/lesson18/http-verification.json").read_text("utf-8"))
        require(old["jobs"]["worker_killed"]["id"] == LEGACY_JOB, "legacy_job_identity_changed")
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
                    previous = self.report["jobs"].get(name)
                    require(
                        previous is None or previous["id"] == str(row.id), "checkpoint_job_changed"
                    )
                    self.report["jobs"][name] = {**(previous or {}), "id": str(row.id)}
            own = [UUID(saved["id"]) for saved in self.report["jobs"].values()]
            require(
                not list(
                    session.scalars(
                        select(IngestionJobRow.id).where(
                            IngestionJobRow.status.in_(("uploading", "queued", "running")),
                            IngestionJobRow.id.not_in(own),
                        )
                    )
                ),
                "unrelated_active_ingestion_jobs_require_operator_review",
            )
        self.safe_ledger()
        self.save("existing_jobs_recovered")

    def safe_ledger(self):
        rows = self.ledger()
        new = [row for row in rows if row["id"] not in self.report["model_call_ids_before"]]
        require(all(row["status"] == "succeeded" for row in new), "unknown_paid_outcome_stop")
        require(
            sum(row["amount_micro_cny"] for row in new) <= 1_000_000,
            "native_verification_budget_exceeded",
        )
        require(len(new) <= 6, "unexpected_extra_model_calls")
        return new

    def preflight_cost(self):
        total, counts = 0, {}
        for name, raw in [
            ("legacy", LEGACY_GOOD),
            *[(k, v[1]) for k, v in FIXTURES.items() if k != "r2"],
        ]:
            parsed = Utf8TextParser(".md", "markdown").parse(raw)
            chunks, _ = ChunkEngine(
                ChunkPolicy(max_chars=128, overlap_chars=16, include_heading=False), 10, 10000, 1000
            ).build(UUID(int=1), [SectionContent(text=s.text) for s in parsed.sections], "markdown")
            require(0 < len(chunks) <= (10 if name == "legacy" else 3), "fixture_batch_exceeded")
            counts[name] = len(chunks)
            total += embedding_cost(len(chunks) * 8192)
        require(total <= 1_000_000, "planned_batch_upper_bounds_exceed_one_cny")
        self.report["planned_chunk_counts"] = counts
        self.report["planned_maximum_embedding_cost_micro_cny"] = total
        self.save("local_cost_preflight_complete")

    def events(self, name):
        return self.http(JOB_PATH + self.report["jobs"][name]["id"] + "/events", role="admin")

    def task_logs(self, task_id):
        raw = self.docker_text(["compose", "logs", "--no-color", "ingestion-worker"])
        return {
            "received": sum(f"[{task_id}] received" in line for line in raw.splitlines()),
            "returned": sum(f"[{task_id}] succeeded" in line for line in raw.splitlines()),
        }

    def publish(self, name, attempt=None):
        job = self.job(name)
        self.safe_ledger()
        self.publisher.publish(UUID(job["id"]), attempt_no=attempt or job["attempt_no"])

    def finish(self, name):
        value = self.job(name)
        if value["status"] == "queued":
            self.publish(name)
        require(
            value["status"] not in {"failed", "needs_review", "uploading"},
            "existing_paid_job_requires_review_no_replacement",
        )
        result = self.terminal(name, "succeeded", seconds=210)
        self.safe_ledger()
        return result

    def retry_legacy(self):
        if "controlled_legacy_recovery" in self.report["checks"]:
            require(self.job("legacy")["status"] == "succeeded", "legacy_recovery_result_changed")
            return
        self.save("controlled_legacy_recovery")
        self.compose("stop", "ingestion-dispatcher")
        value = self.job("legacy")
        if value["status"] == "running":
            self.terminal("legacy", "succeeded", seconds=210)
            value = self.job("legacy")
        if value["status"] != "succeeded":
            self.compose("stop", "ingestion-worker")
        path = JOB_PATH + LEGACY_JOB
        if value["attempt_no"] == 1:
            require(
                value["status"] == "needs_review" and not self.ledger(LEGACY_JOB),
                "legacy_recovery_precondition_changed",
            )
            decision = self.http(path + "/recovery")
            require(
                decision["allowed"] and decision["current_attempt"] == 1,
                "legacy_recovery_not_allowed",
            )
            self.report["legacy_recovery_decision"] = decision
            self.http(path + "/recovery", role="reader", expected=403)
            self.http(path + "/recovery", role="outsider", expected=404)
            self.http(
                path + "/retry",
                payload={"expected_attempt_no": 1, "force": True},
                headers={"Idempotency-Key": key("legacy-retry")},
                expected=422,
            )
            self.http(path + "/retry", payload={"expected_attempt_no": 1}, expected=400)
            response = self.request(
                path + "/retry",
                payload={"expected_attempt_no": 1},
                headers={"Idempotency-Key": key("legacy-retry")},
                expected=202,
            )
            value = response.json()
            require(
                value["id"] == LEGACY_JOB and value["attempt_no"] == 2,
                "legacy_retry_replaced_job_or_wrong_generation",
            )
            self.report["legacy_first_retry_http"] = 202
            self.save("legacy_attempt_two_accepted")
        replay = self.request(
            path + "/retry",
            payload={"expected_attempt_no": 1},
            headers={"Idempotency-Key": key("legacy-retry")},
            expected=200,
        )
        require(
            replay.headers.get("Idempotency-Replayed") == "true"
            and replay.json()["id"] == LEGACY_JOB
            and replay.json()["attempt_no"] == 2,
            "legacy_retry_replay_not_same_attempt",
        )
        self.http(
            path + "/retry",
            payload={"expected_attempt_no": 1},
            headers={"Idempotency-Key": key("stale-cas")},
            expected=409,
        )
        # A different authenticated principal cannot replay the editor's key.
        # Its request reaches the original generation CAS and conflicts without
        # creating a new attempt or an extra source/model call.
        self.http(
            path + "/retry",
            role="admin",
            payload={"expected_attempt_no": 1},
            headers={"Idempotency-Key": key("legacy-retry")},
            expected=409,
        )
        self.http(
            path + "/retry",
            payload={"expected_attempt_no": 2},
            headers={"Idempotency-Key": key("legacy-retry")},
            expected=409,
        )
        if self.job("legacy")["status"] == "queued":
            before_job, before_events, before_ledger = (
                self.job("legacy"),
                self.events("legacy"),
                self.ledger(),
            )
            self.compose("up", "ingestion-worker")
            identifiers = [
                LEGACY_JOB + ":a1",
                str(uuid5(NAMESPACE_URL, "docmind19/legacy-missing-attempt")),
            ]
            before_logs = [self.task_logs(identifier) for identifier in identifiers]
            self.publisher.publish(UUID(LEGACY_JOB), attempt_no=1)
            celery = create_celery(self.settings)
            try:
                celery.send_task(
                    INGESTION_TASK,
                    args=[LEGACY_JOB],
                    kwargs={},
                    task_id=identifiers[1],
                    queue=INGESTION_QUEUE,
                    serializer="json",
                    retry=False,
                    ignore_result=True,
                )
            finally:
                celery.close()
            for identifier, before in zip(identifiers, before_logs, strict=True):
                self.wait(
                    lambda i=identifier, b=before: all(
                        self.task_logs(i)[field] >= b[field] + 1
                        for field in ("received", "returned")
                    ),
                    "stale_generation_linux_return_missing",
                    seconds=60,
                )
            require(
                self.job("legacy") == before_job
                and self.events("legacy") == before_events
                and self.ledger() == before_ledger,
                "stale_generation_changed_durable_state",
            )
            self.checked(
                "stale_and_missing_generation_drop",
                {
                    "actual_linux_receipts": 2,
                    "actual_linux_returns": 2,
                    "job_events_ledger_unchanged": True,
                },
            )
        require(
            "stale_and_missing_generation_drop" in self.report["checks"],
            "stale_generation_acceptance_evidence_missing",
        )
        self.compose("up", "ingestion-worker")
        result = self.finish("legacy")
        self.ready_artifacts("legacy", LEGACY_GOOD)
        with self.database.sessions() as session:
            row = session.get(IngestionJobRow, UUID(LEGACY_JOB))
            require(
                str(row.principal_id) == self.bindings["users"]["editor"]["principal_id"],
                "legacy_actor_changed",
            )
            require(
                row.plan["embedding_profile"]["dimensions"] == 1024, "legacy_frozen_profile_changed"
            )
        self.checked(
            "controlled_legacy_recovery",
            {
                "job_id": LEGACY_JOB,
                "first_http": self.report["legacy_first_retry_http"],
                "replay_http": 200,
                "attempt_no": result["attempt_no"],
                "original_actor_retained": True,
                "same_job_budget": True,
                "model_calls": self.ledger(LEGACY_JOB),
                "attempts": self.checkpoint("legacy")["attempts"],
                "same_key_different_principal_http": 409,
                "same_key_changed_payload_http": 409,
            },
        )

    def upload_path(self, name):
        if name == "a":
            return (
                JOB_PATH.rstrip("/")
                + "?knowledge_base_id="
                + self.bindings["knowledge_bases"]["general"]
                + "&"
                + OPTIONS
            )
        series_id = self.job("a")["series_id"]
        number = int(name[1:])
        return (
            SERIES_PATH + series_id + f"/revisions?expected_base_revision={number - 1}&" + OPTIONS
        )

    def accept(self, name):
        if name in self.report["jobs"]:
            return self.job(name)
        self.safe_ledger()
        response = self.request(
            self.upload_path(name),
            raw=FIXTURES[name],
            headers={"Idempotency-Key": key(name)},
            expected=(200, 202),
        )
        value = response.json()
        self.report["jobs"][name] = {
            "id": value["id"],
            "accepted_http": response.status_code,
            "series_id": value["series_id"],
            "revision_no": value["revision_no"],
        }
        self.save("accepted_" + name)
        return value

    def head(self, expected=None):
        value = self.http(SERIES_PATH + self.job("a")["series_id"], role="reader")
        if expected is not None:
            require(
                value["current_ready_revision_no"] == expected
                and value["current_revision_no"] == expected,
                "last_successful_head_not_preserved",
            )
        return value

    def counts(self):
        with self.database.sessions() as session:
            return [
                session.scalar(select(func.count()).select_from(model))
                for model in (
                    IngestionJobRow,
                    DocumentSeriesRow,
                    DocumentRevisionRow,
                    IngestionIdempotencyRow,
                )
            ]

    def first_upload(self):
        if "concurrent_keyed_upload" in self.report["checks"]:
            self.finish("a")
            return
        self.compose("stop", "ingestion-worker", "ingestion-dispatcher")
        if "a" not in self.report["jobs"]:
            before, objects = self.counts(), self.object_keys()
            self.token("editor")

            def upload():
                return self.request(
                    self.upload_path("a"),
                    raw=FIXTURES["a"],
                    headers={"Idempotency-Key": key("a")},
                    expected=(200, 202, 409),
                )

            with ThreadPoolExecutor(max_workers=2) as executor:
                responses = list(executor.map(lambda _: upload(), range(2)))
            require(
                sum(response.status_code == 202 for response in responses) == 1,
                "concurrent_upload_requires_one_admission",
            )
            admitted = next(
                response.json() for response in responses if response.status_code == 202
            )
            for response in responses:
                if response.status_code == 200:
                    require(
                        response.json()["id"] == admitted["id"], "concurrent_replay_changed_job"
                    )
            self.report["jobs"]["a"] = {"id": admitted["id"], "accepted_http": 202}
            after = self.counts()
            require(
                after == [value + 1 for value in before],
                "concurrent_submission_created_duplicate_rows",
            )
            require(
                len(set(self.object_keys()) - set(objects)) == 1,
                "concurrent_submission_object_count_wrong",
            )
            self.report["concurrent_upload_evidence"] = {
                "http_statuses": sorted(response.status_code for response in responses),
                "one_job_one_series_one_revision_one_idempotency_record": True,
                "one_new_owned_s3_object": True,
            }
            self.save("concurrent_upload_accepted")
        require(
            "concurrent_upload_evidence" in self.report,
            "concurrent_admission_evidence_missing_no_replacement",
        )
        response = self.request(
            self.upload_path("a"),
            raw=FIXTURES["a"],
            headers={"Idempotency-Key": key("a")},
            expected=200,
        )
        require(
            response.headers.get("Idempotency-Replayed") == "true"
            and response.json()["id"] == self.job("a")["id"],
            "confirmed_upload_replay_missing",
        )
        before, objects = self.counts(), self.object_keys()
        self.http(
            self.upload_path("a"),
            raw=(FIXTURES["a"][0], sample("different-payload")),
            headers={"Idempotency-Key": key("a")},
            expected=409,
        )
        for role, status in (("reader", 403), ("outsider", 404), (None, 401)):
            self.http(
                self.upload_path("a"),
                raw=FIXTURES["a"],
                role=role,
                headers={"Idempotency-Key": key("a")},
                expected=status,
            )
        for malformed in ("not-quoted-uuid", '"short"', '"contains space"'):
            self.http(
                self.upload_path("a"),
                raw=FIXTURES["a"],
                headers={"Idempotency-Key": malformed},
                expected=400,
            )
        require(
            before == self.counts() and objects == self.object_keys(),
            "denied_upload_created_artifacts",
        )
        self.compose("up", "ingestion-worker")
        self.finish("a")
        self.ready_artifacts("a", FIXTURES["a"][1])
        self.checked(
            "concurrent_keyed_upload",
            {
                **self.report["concurrent_upload_evidence"],
                "confirmed_replay_http": 200,
                "payload_conflict_http": 409,
                "denied_requests_create_no_artifacts": True,
            },
        )

    def versions_failed_and_successful(self):
        if "failed_revision_preserves_head" not in self.report["checks"]:
            self.compose("stop", "ingestion-worker", "ingestion-dispatcher")
            value = self.accept("r2")
            if value["status"] == "queued":
                self.head(1)
                self.report["r2_pending_head_evidence"] = {"current_ready_revision_no": 1}
                self.save("r2_pending_head_preserved")
            replay = self.request(
                self.upload_path("r2"),
                raw=FIXTURES["r2"],
                headers={"Idempotency-Key": key("r2")},
                expected=200,
            )
            require(
                replay.headers.get("Idempotency-Replayed") == "true"
                and replay.json()["id"] == value["id"],
                "old_base_replay_must_precede_cas",
            )
            self.http(
                self.upload_path("r2"),
                raw=FIXTURES["r2"],
                headers={"Idempotency-Key": key("stale-revision-base")},
                expected=409,
            )
            self.compose("up", "ingestion-worker")
            if value["status"] == "queued":
                self.publish("r2")
            self.terminal("r2", "failed", failure="invalid_encoding")
            require(not self.ledger(value["id"]), "invalid_utf8_called_model")
            self.head(1)
            require("r2_pending_head_evidence" in self.report, "r2_pending_proof_missing")
            self.checked(
                "failed_revision_preserves_head",
                {
                    "revision_no": 2,
                    "pending_head": 1,
                    "failed_head": 1,
                    "failure_code": "invalid_encoding",
                    "model_calls": 0,
                    "old_base_keyed_replay_http": 200,
                    "new_key_stale_base_http": 409,
                },
            )
        if "successful_revision_advances_head" not in self.report["checks"]:
            self.accept("r3")
            self.finish("r3")
            self.ready_artifacts("r3", FIXTURES["r3"][1])
            self.head(3)
            self.verify_old_quote()
            require(
                self.job("r3")["result_document_id"] != self.job("a")["result_document_id"],
                "revision_reused_physical_document",
            )
            self.checked(
                "successful_revision_advances_head",
                {
                    "latest_accepted_base_includes_failed_revision": 2,
                    "ready_head": 3,
                    "physical_document_ids_and_hashes_distinct": True,
                    "old_citation_verified": True,
                },
            )

    def late_completion(self):
        if "late_revision_cannot_regress_head" in self.report["checks"]:
            return
        self.compose("stop", "ingestion-dispatcher")
        self.accept("r4")
        self.accept("r5")
        self.finish("r5")
        self.ready_artifacts("r5", FIXTURES["r5"][1])
        self.head(5)
        self.report["r5_published_before_r4"] = {"r4_status": self.job("r4")["status"], "head": 5}
        self.save("revision_five_published_before_four")
        self.finish("r4")
        self.ready_artifacts("r4", FIXTURES["r4"][1])
        self.head(5)
        evidence = self.report["r5_published_before_r4"]
        require(evidence["r4_status"] == "queued", "late_completion_order_not_proven")
        self.verify_old_quote()
        self.checked(
            "late_revision_cannot_regress_head",
            {
                "actual_completion_order": [5, 4],
                "revision_four_itself_ready": True,
                "current_ready_revision_no": 5,
                "old_citation_verified": True,
                "ordering_control": "dispatcher_paused_and_explicit_generation_publication",
            },
        )

    def checkpoint(self, name):
        with self.database.sessions() as session:
            row = session.get(IngestionJobRow, UUID(self.report["jobs"][name]["id"]))
            embeddings = list(
                session.scalars(
                    select(IngestionEmbeddingRow)
                    .where(IngestionEmbeddingRow.job_id == row.id)
                    .order_by(IngestionEmbeddingRow.key)
                )
            )
            chunks = list(
                session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == row.chunk_set_id))
            )
            by_id = {str(chunk.id): chunk for chunk in chunks}
            require(
                row.embedding_started
                and row.embedding_complete
                and len(embeddings) == len(chunks) > 0
                and {item.key for item in embeddings} == set(by_id)
                and all(
                    item.text_sha256 == by_id[item.key].sha256 and len(item.vector) == 1024
                    for item in embeddings
                ),
                "embedding_checkpoint_incomplete",
            )
            raw = [
                {"key": item.key, "text_sha256": item.text_sha256, "vector": item.vector}
                for item in embeddings
            ]
            attempts = list(
                session.scalars(
                    select(IngestionAttemptRow)
                    .where(IngestionAttemptRow.job_id == row.id)
                    .order_by(IngestionAttemptRow.attempt_no)
                )
            )
            return {
                "embedding_started": row.embedding_started,
                "embedding_complete": row.embedding_complete,
                "embedding_count": len(embeddings),
                "checkpoint_sha256": sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
                "chunk_set_id": str(row.chunk_set_id),
                "vector_index_id": str(row.vector_index_id),
                "attempts": [
                    {
                        "attempt_no": attempt.attempt_no,
                        "trigger": attempt.trigger,
                        "status": attempt.status,
                        "stage": attempt.stage,
                        "failure_code": attempt.failure_code,
                        "resume_from": attempt.resume_from,
                        "created_at": attempt.created_at.isoformat(),
                        "next_attempt_at": attempt.next_attempt_at.isoformat()
                        if attempt.next_attempt_at
                        else None,
                    }
                    for attempt in attempts
                ],
            }

    def resume_checkpoint(self):
        if "automatic_checkpoint_resume_without_rebilling" in self.report["checks"]:
            return
        self.compose("stop", "ingestion-dispatcher")
        value = self.accept("r6")
        if value["attempt_no"] == 1 and value["status"] == "queued":
            require(not self.ledger(value["id"]), "checkpoint_probe_already_paid_requires_review")
            self.compose("stop", "opensearch")
            self.wait(
                lambda: not self.state("opensearch")["running"],
                "opensearch_did_not_stop",
                seconds=30,
            )
            self.report["real_opensearch_fault_started_at"] = stamp()
            self.save("real_opensearch_outage_for_checkpoint")
            self.publish("r6", attempt=1)
        if self.job("r6")["status"] != "succeeded":

            def retry_queued():
                current = self.job("r6")
                if current["status"] in {"failed", "needs_review"}:
                    # The wrapper schedules retry immediately after the terminal
                    # event; wait for its return before deciding admission failed.
                    task = self.task_logs(current["id"] + ":a1")
                    require(task["returned"] == 0, "automatic_safe_retry_not_scheduled")
                return (
                    current
                    if current["attempt_no"] == 2 and current["status"] == "queued"
                    else None
                )

            current = self.wait(retry_queued, "automatic_checkpoint_retry_timeout", seconds=210)
            self.safe_ledger()
            proof = self.checkpoint("r6")
            require(
                len(proof["attempts"]) == 2
                and proof["attempts"][0]["failure_code"] == "keyword_store_unavailable"
                and proof["attempts"][1]["trigger"] == "automatic",
                "failed_attempt_history_missing",
            )
            scheduled = proof["attempts"][1]
            delay = (
                datetime.fromisoformat(scheduled["next_attempt_at"])
                - datetime.fromisoformat(scheduled["created_at"])
            ).total_seconds()
            require(
                0
                <= delay
                <= min(
                    self.settings.ingestion_retry_base_seconds,
                    self.settings.ingestion_retry_max_seconds,
                ),
                "automatic_backoff_out_of_bounds",
            )
            require(
                len(self.ledger(current["id"])) == 1, "checkpoint_first_attempt_call_count_wrong"
            )
            self.head(5)
            self.report["checkpoint_before_resume"] = proof
            self.report["checkpoint_before_resume"]["actual_delay_seconds"] = delay
            self.report["checkpoint_call_ids_before_resume"] = [
                r["id"] for r in self.ledger(current["id"])
            ]
            self.save("checkpoint_retry_queued_before_service_recovery")
        require(
            "checkpoint_before_resume" in self.report, "native_outage_checkpoint_evidence_missing"
        )
        self.compose("up", "opensearch")
        self.wait(
            self.opensearch_ready,
            "opensearch_health_timeout",
            seconds=150,
        )
        self.wait(self._ready, "readiness_after_opensearch_recovery_missing", seconds=60)
        self.compose("up", "ingestion-dispatcher")
        result = self.terminal("r6", "succeeded", seconds=210)
        after = self.checkpoint("r6")
        before = self.report["checkpoint_before_resume"]
        require(
            after["checkpoint_sha256"] == before["checkpoint_sha256"]
            and after["chunk_set_id"] == before["chunk_set_id"]
            and after["vector_index_id"] == before["vector_index_id"],
            "resume_replaced_durable_checkpoint",
        )
        require(
            [row["id"] for row in self.ledger(result["id"])]
            == self.report["checkpoint_call_ids_before_resume"],
            "resume_rebilled_model",
        )
        self.ready_artifacts("r6", FIXTURES["r6"][1])
        self.head(6)
        self.verify_old_quote()
        self.checked(
            "automatic_checkpoint_resume_without_rebilling",
            {
                "job_id": result["id"],
                "attempt_no": result["attempt_no"],
                "real_fault": "project_opensearch_container_stopped",
                "actual_delay_seconds": before["actual_delay_seconds"],
                "checkpoint_before": before,
                "checkpoint_after": after,
                "model_calls": self.ledger(result["id"]),
                "head_during_fault": 5,
                "head_after": 6,
                "same_job_budget_and_embedding_checkpoint": True,
            },
        )

    def ready_artifacts(self, name, expected_raw):
        job = self.job(name)
        require(job["status"] == "succeeded", "artifact_job_not_succeeded")
        document_id, chunk_set_id, index_id = [
            UUID(job[field]) for field in ("result_document_id", "chunk_set_id", "vector_index_id")
        ]
        with self.database.sessions() as session:
            row = session.get(IngestionJobRow, UUID(job["id"]))
            version = session.get(ChunkSetRow, chunk_set_id)
            keyword = session.get(KeywordIndexRow, UUID(job["keyword_index_id"]))
            vector = session.get(VectorIndexRow, index_id)
            require(
                vector.state == keyword.state == "ready"
                and vector.point_count == keyword.point_count == version.chunk_count,
                "database_dual_index_publication_incomplete",
            )
            require(
                self.objects.read(row.object_key, row.source_size_bytes) == expected_raw
                and row.source_sha256 == sha256(expected_raw).hexdigest(),
                "source_bytes_changed",
            )
            context = AccessContext(row.principal_id, row.organization_id, row.knowledge_base_id)
        qdrant = QdrantStore(
            self.settings.qdrant_url, self.settings.qdrant_api_key.get_secret_value()
        )
        lexical = OpenSearchStore(self.settings)
        try:
            vectors = VectorIndexService(self.database, qdrant, self.settings)
            with access_scope(context):
                profile = vectors.validate_ready(document_id, chunk_set_id, index_id)
                require(profile.dimensions == 1024, "native_embedding_dimensions_changed")
                ref = IndexReference(
                    document_id=document_id, chunk_set_id=chunk_set_id, index_id=index_id
                )
                keywords = KeywordIndexService(vectors, lexical)
                _, _, documents, _ = keywords._manifest(ref)
                lexical.verify_documents(index_id, documents)
        finally:
            qdrant.close()
            lexical.close()
        chunks = self.http(
            f"/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/chunks", role="reader"
        )
        require(
            0 < chunks["chunk_count"] <= (10 if name == "legacy" else 3),
            "unexpected_fixture_chunk_count",
        )
        first = chunks["items"][0]
        path = (
            f"/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}"
            f"/citations/{first['id']}?start_char=0&end_char={len(first['text'])}"
            f"&text_sha256={first['sha256']}"
        )
        citation = self.http(path, role="reader")
        require(
            citation["text"] == first["text"] and citation["locations"],
            "citation_readback_mismatch",
        )
        original = self.request(citation["locations"][0]["original_url"], role="reader").content
        require(original == expected_raw, "citation_original_bytes_changed")
        calls = self.ledger(job["id"])
        require(
            len(calls) == 1
            and calls[0]["status"] == "succeeded"
            and calls[0]["model"] == "text-embedding-v4",
            "single_paid_embedding_call_missing",
        )
        self.report["jobs"][name].update(
            {
                "result_document_id": str(document_id),
                "series_id": job["series_id"],
                "revision_no": job["revision_no"],
                "attempt_no": job["attempt_no"],
                "source_sha256": job["source_sha256"],
                "chunk_set_id": str(chunk_set_id),
                "vector_index_id": str(index_id),
                "keyword_index_id": job["keyword_index_id"],
                "chunk_count": chunks["chunk_count"],
                "citation_path": path,
                "citation_sha256": sha256(
                    json.dumps(citation, sort_keys=True).encode()
                ).hexdigest(),
                "native_dual_index_readback_verified": True,
                "model_calls": calls,
            }
        )
        self.save("artifacts_verified_" + name)

    def verify_old_quote(self):
        saved = self.report["jobs"]["a"]
        citation = self.http(saved["citation_path"], role="reader")
        require(
            sha256(json.dumps(citation, sort_keys=True).encode()).hexdigest()
            == saved["citation_sha256"],
            "historical_citation_changed",
        )
        require(
            self.request(citation["locations"][0]["original_url"], role="reader").content
            == FIXTURES["a"][1],
            "historical_original_changed",
        )

    def final_checks(self):
        self.safe_ledger()
        for name in ("legacy", "a", "r3", "r4", "r5", "r6"):
            self.ready_artifacts(name, LEGACY_GOOD if name == "legacy" else FIXTURES[name][1])
        for field in (
            "result_document_id",
            "chunk_set_id",
            "vector_index_id",
            "keyword_index_id",
            "source_sha256",
        ):
            require(
                len({self.report["jobs"][name][field] for name in ("a", "r3", "r4", "r5", "r6")})
                == 5,
                "revision_physical_artifacts_not_distinct",
            )
        self.head(6)
        series_id = self.job("a")["series_id"]
        page = self.http(SERIES_PATH + series_id + "/revisions", role="reader")
        require(
            {item["revision_no"]: item["state"] for item in page["items"]}
            == {1: "ready", 2: "failed", 3: "ready", 4: "ready", 5: "ready", 6: "ready"},
            "immutable_revision_history_wrong",
        )
        before, objects = self.counts(), self.object_keys()
        self.http(SERIES_PATH + series_id, role="outsider", expected=404)
        self.http(self.upload_path("r6"), raw=FIXTURES["r6"], role="reader", expected=403)
        self.http(self.upload_path("r6"), raw=FIXTURES["r6"], role="outsider", expected=404)
        self.http(
            SERIES_PATH + series_id + "/revisions?force=true&expected_base_revision=6",
            raw=FIXTURES["r6"],
            expected=422,
        )
        require(
            before == self.counts() and objects == self.object_keys(),
            "denied_version_request_created_artifacts",
        )
        self.checked(
            "immutable_history_and_version_scope",
            {
                "revision_states": {
                    str(item["revision_no"]): item["state"] for item in page["items"]
                },
                "reader_write_http": 403,
                "foreign_series_http": 404,
                "force_parameter_http": 422,
                "no_artifacts_from_denied_requests": True,
            },
        )
        # Parsed legacy sources explicitly remain legacy_ready, with no invented
        # dual-index publication reference. Native indexed revisions are ready.
        with self.database.sessions() as session:
            legacy = session.scalar(
                select(DocumentRevisionRow)
                .where(DocumentRevisionRow.state == "legacy_ready")
                .limit(1)
            )
            if legacy:
                legacy_document_id = str(legacy.result_document_id)
            else:
                legacy_document_id = None
        require(legacy_document_id is not None, "legacy_parsed_source_fixture_missing")
        legacy_info = self.http(f"/api/v1/documents/{legacy_document_id}/version", role="admin")
        require(
            legacy_info["state"] == "legacy_ready" and legacy_info["index_reference"] is None,
            "legacy_source_falsely_claimed_indexed_ready",
        )
        calls = self.safe_ledger()
        require(len(calls) == 6, "native_model_call_delta_not_six")
        own = {saved["id"] for saved in self.report["jobs"].values()}
        require(
            all(call["job_id"] in own for call in calls), "unrelated_model_call_during_acceptance"
        )
        before_path = DIRECTORY / "before-migration.json"
        if before_path.exists():
            baseline = json.loads(before_path.read_text("utf-8")).get("model_calls_before")
            if type(baseline) is int:
                require(
                    len(self.ledger()) == baseline + 6, "migration_baseline_model_call_delta_wrong"
                )
        require(histories() == self.report["history_before"], "historical_artifacts_changed")
        self.compose("up", "opensearch", "ingestion-worker", "ingestion-dispatcher")
        self.wait(self._ready, "final_readiness_missing", seconds=60)
        require(all(self.state(name)["running"] for name in SERVICES), "final_services_not_running")
        self.checked(
            "budget_history_and_service_restoration",
            {
                "new_model_calls": calls,
                "new_model_call_count": len(calls),
                "total_micro_cny": sum(call["amount_micro_cny"] for call in calls),
                "limit_micro_cny": 1_000_000,
                "historical_lessons_12_15_17_18_unchanged": True,
                "legacy_ready_not_claimed_indexed": True,
                "services_running": sorted(SERVICES),
                "readiness_http": 200,
            },
        )
        self.report["status"], self.report["finished_at"] = "passed", stamp()
        self.save("complete")

    def run(self, base_url=None):
        self.preflight_cost()
        self.discover()
        self.compose("up", "opensearch")
        self.wait(
            self.opensearch_ready,
            "initial_opensearch_health_timeout",
            seconds=150,
        )
        context = (
            nullcontext(base_url.rstrip("/")) if base_url else server(startup_timeout_seconds=60)
        )
        with context as base:
            self.base = base
            self.wait(self._ready, "initial_api_readiness_missing", seconds=60)
            self.authorize()
            # A verifier restart must never stop a live paid invocation. Await
            # the same durable job's existing outcome before controlling workers.
            for name in self.report["jobs"]:
                if self.job(name)["status"] == "running":
                    self.terminal(name, "failed" if name == "r2" else "succeeded", seconds=210)
            self.retry_legacy()
            self.first_upload()
            self.versions_failed_and_successful()
            self.late_completion()
            self.resume_checkpoint()
            self.final_checks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url")
    args = parser.parse_args()
    if args.base_url:
        require(
            bool(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", args.base_url)),
            "base_url_must_be_local_http_origin",
        )
    verifier = None
    result = 0
    try:
        verifier = Verification()
        verifier.run(args.base_url)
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
                    name: verifier.ledger(saved["id"])
                    for name, saved in verifier.report["jobs"].items()
                }
                verifier.report["failure_model_audit"] = {
                    "calls_by_fixture": calls,
                    "automatic_paid_replay": False,
                }
            except Exception:
                verifier.report["failure_model_audit"] = {
                    "manual_ledger_review_required": True,
                    "automatic_paid_replay": False,
                }
            verifier.save("failed")
        print(json.dumps({"status": "failed", "failure_code": code}), flush=True)
        result = 1
    finally:
        if verifier is not None:
            try:
                verifier.compose("up", "opensearch", "ingestion-worker", "ingestion-dispatcher")
            except Exception:
                verifier.report["service_restoration_required"] = True
                verifier.report["status"] = "failed"
                verifier.save("service_restoration_failed")
                result = 1
            verifier.close()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
