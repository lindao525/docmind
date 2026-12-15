"""Lesson 22 native acceptance; execution is gated by explicit per-phase flags.

No provider, authentication, HTTP stream, clock, worker or Redis is simulated.
The eight-generation/two-embedding plan is a ceiling, not an automatic retry
allowance. An attempted phase must be investigated manually before proceeding.
Only this lesson's fictional series and private probe namespaces may be changed.
Historical receipts and all lesson 12/15/16/17/18/19/20/21 files remain immutable.
"""

import argparse
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx2
import uvicorn
from sqlalchemy import select
from starlette.requests import Request

from app.access.context import access_scope
from app.answer_cache.snapshot import CacheSnapshot
from app.config import Settings
from app.database import ChunkSetRow, Database, IngestionJobRow
from app.embeddings.budget import embedding_cost
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.generation.models import AnswerRequest, AnswerResponse
from scripts.stream_answer import local_url
from scripts.verify_streaming_answers import (
    Verification as StreamHelpers,
)
from scripts.verify_streaming_answers import VerificationError, digest, require, stamp, wait_for

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson22"
REPORT = DIRECTORY / "http-verification.json"
ANSWER = "/api/v1/answers"
STREAM = ANSWER + "/stream"
OPTIONS = "max_chars=256&overlap_chars=16&include_heading=false"
PHASES = (
    "preflight",
    "ingest_v1",
    "cold",
    "concurrent",
    "private",
    "ingest_v2",
    "revision",
    "probes",
    "limits",
    "lifecycle",
    "final",
)


def fixture(version):
    day = "周三" if version == "v1" else "周五"
    return (
        f"# 第二十二课虚构澄星制度 {version}\n\n"
        "本资料完全虚构，仅用于回答缓存与资源控制验收。"
        f"澄星资料的发布批准窗口为{day}。版本标识为{version}。"
        "编辑员提交修订，管理员保留原文与引用，检索默认选择最新发布版本。\n"
    ).encode()


def histories():
    paths = [ROOT / "data/lesson12-latest-run.json"]
    for number in (12, 15, 16, 17, 18, 19, 20, 21):
        paths.extend((ROOT / f"data/lesson{number}").rglob("*"))
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(set(paths))
        if path.is_file()
    }


@contextmanager
def native_app(settings):
    """A real loopback application with the production dependency graph."""
    from app.main import create_app

    application = create_app(settings=settings)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            application,
            host="127.0.0.1",
            port=port,
            access_log=False,
            log_level="critical",
        )
    )
    thread = threading.Thread(
        target=lambda: server.run(sockets=[listener]),
        name="lesson22-native",
        daemon=True,
    )
    thread.start()
    try:
        wait_for(lambda: server.started, "native_app_startup_failed", 45)
        yield f"http://127.0.0.1:{port}", application
    finally:
        server.should_exit = True
        thread.join(55)
        listener.close()
        require(not thread.is_alive(), "native_app_not_drained")


class Verification(StreamHelpers):
    """Reuse read-only PKCE/ledger/SSE/quote helpers, never their constructor."""

    def __init__(self, base, allow_paid=False, allow_fixture_mutations=False):
        self.base = local_url(base, origin_only=True)
        self.allow_paid = allow_paid
        self.allow_fixture_mutations = allow_fixture_mutations
        self.settings = Settings()
        require(DIRECTORY.resolve().drive.lower() == "d:", "evidence_must_be_on_d")
        require(
            self.settings.access_mode == "oidc"
            and self.settings.resource_enabled
            and self.settings.answer_cache_enabled
            and self.settings.stream_draft_enabled,
            "approved_native_cache_resource_and_draft_configuration_required",
        )
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_verification_budget_cny == Decimal("1")
            and self.settings.model_job_budget_cny == Decimal("5")
            and self.settings.embedding_dimensions == 1024
            and self.settings.embedding_model == "text-embedding-v4"
            and self.settings.generation_model == "qwen-plus-2025-12-01"
            and self.settings.answer_cache_ttl_seconds == 300,
            "approved_model_budget_or_cache_policy_changed",
        )
        require(
            self.settings.resource_model_global_capacity == 2
            and self.settings.resource_model_organization_capacity == 2
            and self.settings.resource_model_principal_capacity == 1,
            "approved_model_capacity_changed",
        )
        self.database = Database(self.settings.database_url.get_secret_value())
        self.client = httpx2.Client(
            timeout=httpx2.Timeout(180, connect=10),
            trust_env=False,
            follow_redirects=False,
        )
        self.tokens = {}
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_bytes())
        self.report = (
            json.loads(REPORT.read_bytes())
            if REPORT.exists()
            else {
                "schema": "lesson22-native-answer-cache-resources-v1",
                "run_id": str(uuid4()),
                "started_at": stamp(),
                "phases": {},
                "jobs": {},
                "failures": [],
                "authentication_flow": "real-keycloak-code-s256-pkce",
                "credentials_persisted": False,
                "automatic_paid_retry": False,
                "service_controls": False,
                "maximum_generation_calls": 8,
                "maximum_embedding_calls": 2,
                "validation_budget_micro_cny": 1_000_000,
                "old_model_rows": {row["id"]: digest(row) for row in self.ledger()},
                "protected_files_before": histories(),
            }
        )
        self.report["planned_reservation_micro_cny"] = 8 * generation_cost(
            INPUT_RESERVATION, self.settings.generation_max_output_tokens
        ) + 2 * embedding_cost(8192)
        require(
            self.report["planned_reservation_micro_cny"] <= 1_000_000,
            "full_plan_exceeds_validation_budget",
        )
        require(
            self.report["schema"] == "lesson22-native-answer-cache-resources-v1",
            "report_schema",
        )
        self.jobs = self.report["jobs"]
        self.body = {
            "question": "澄星资料的发布批准窗口为周几？",
            "series_ids": [self.jobs["v1"]["series_id"]] if "v1" in self.jobs else [],
            "retrieval_mode": "keyword",
            "candidate_k": 5,
            "top_k": 5,
        }
        self.save()

    def save(self):
        self.report["updated_at"] = stamp()
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        temporary = REPORT.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.report, ensure_ascii=False, indent=2), "utf-8")
        temporary.replace(REPORT)

    def invariants(self):
        rows = {row["id"]: row for row in self.ledger()}
        require(
            all(
                key in rows and digest(rows[key]) == value
                for key, value in self.report["old_model_rows"].items()
            ),
            "old_ledger_changed",
        )
        require(histories() == self.report["protected_files_before"], "historical_files_changed")
        added = [row for key, row in rows.items() if key not in self.report["old_model_rows"]]
        counts = {
            op: sum(row["operation"] == op for row in added) for op in ("generation", "embedding")
        }
        require(sum(counts.values()) == len(added), "unexpected_paid_operation")
        require(counts["generation"] <= 8 and counts["embedding"] <= 2, "paid_call_ceiling")
        require(sum(row["amount_micro_cny"] for row in added) <= 1_000_000, "budget_exceeded")
        self.report["new_model_calls"] = added
        self.report["actual_retained_micro_cny"] = sum(row["amount_micro_cny"] for row in added)
        self.report["known_usage_micro_cny"] = sum(
            row["amount_micro_cny"]
            for row in added
            if row["status"] == "succeeded" and row["details"].get("usage_complete", True)
        )
        self.report["uncertain_retained_micro_cny"] = sum(
            row["amount_micro_cny"] for row in added if row["status"] == "uncertain"
        )
        return added

    def begin(self, name, generations=0, embeddings=0, dependencies=()):
        existing = self.report["phases"].get(name)
        if existing:
            require(existing.get("status") == "verified", "attempted_phase_requires_manual_review")
            return None
        for dependency in dependencies:
            require(
                self.report["phases"].get(dependency, {}).get("status") == "verified",
                "prerequisite_phase_missing_" + dependency,
            )
        rows = self.invariants()
        require(all(row["status"] == "succeeded" for row in rows), "unknown_paid_outcome_stop")
        if generations or embeddings:
            require(self.allow_paid, "explicit_paid_flag_required")
            require(
                self.report["phases"].get("preflight", {}).get("status") == "verified",
                "preflight_required",
            )
            reserve = generations * generation_cost(
                INPUT_RESERVATION,
                self.settings.generation_max_output_tokens,
            ) + embeddings * embedding_cost(8192)
            require(
                sum(row["amount_micro_cny"] for row in rows) + reserve <= 1_000_000,
                "planned_budget_exceeded",
            )
            require(
                sum(row["operation"] == "generation" for row in rows) + generations <= 8
                and sum(row["operation"] == "embedding" for row in rows) + embeddings <= 2,
                "planned_call_ceiling",
            )
        phase = {
            "status": "attempted",
            "started_at": stamp(),
            "maximum_generation_calls": generations,
            "maximum_embedding_calls": embeddings,
            "ledger_ids_before": [row["id"] for row in self.ledger()],
        }
        self.report["phases"][name] = phase
        self.save()  # Unknown outcome is durable BEFORE any network side effect.
        return phase

    def finish(self, phase):
        rows = self.invariants()
        fresh = [row for row in rows if row["id"] not in phase["ledger_ids_before"]]
        for op, limit in (
            ("generation", phase["maximum_generation_calls"]),
            ("embedding", phase["maximum_embedding_calls"]),
        ):
            require(sum(row["operation"] == op for row in fresh) <= limit, "phase_call_ceiling")
        require(all(row["status"] == "succeeded" for row in fresh), "unsettled_paid_outcome")
        phase.update(status="verified", finished_at=stamp(), new_model_calls=fresh)
        self.report["status"] = (
            "verified" if phase is self.report["phases"].get("final") else "running"
        )
        self.save()

    def request(
        self,
        path,
        *,
        role="reader",
        expected=200,
        body=None,
        method=None,
        raw=None,
        headers=None,
        base=None,
    ):
        kwargs = {"headers": self.headers(role) | (headers or {})}
        if body is not None:
            kwargs["json"] = body
        if raw is not None:
            kwargs["files"] = {"file": (raw[0], raw[1], "text/markdown")}
        response = self.client.request(
            method or ("POST" if body is not None or raw is not None else "GET"),
            (base or self.base) + path,
            **kwargs,
        )
        require(
            response.status_code in ((expected,) if isinstance(expected, int) else expected),
            "unexpected_http_" + str(response.status_code),
        )
        return response

    def preflight(self):
        phase = self.begin("preflight")
        if phase is None:
            return
        schema = self.http("/openapi.json", role=None).json()
        require(schema["info"]["version"] == "0.22.0", "deployed_lesson22_required")
        ready = self.http("/ready", role=None).json()
        require(ready.get("resource_control") == ready.get("answer_cache") == "ok", "not_ready")
        phase["api_version"], phase["ready"] = schema["info"]["version"], ready
        phase["actors"] = {}
        for role in ("reader", "editor", "admin"):
            scope = self.request("/api/v1/access/context", role=role).json()
            require(
                scope["principal_id"] == self.bindings["users"][role]["principal_id"],
                "native_actor_changed",
            )
            phase["actors"][role] = scope
        old = json.loads((ROOT / "data/lesson21/http-verification.json").read_bytes())
        body = (
            self.body | {"series_ids": [old["fixture_series_id"]]}
            if ("fixture_series_id" in old)
            else self.body | {"series_ids": [str(uuid4())]}
        )
        phase["negative_cases"] = {}
        for label, status, role, change, headers in (
            ("no_auth", 401, None, {}, {}),
            ("forged_identity", 422, "reader", {"principal_id": str(uuid4())}, {}),
            ("last_event_id", 400, "reader", {}, {"Last-Event-ID": "1"}),
        ):
            response = self.request(
                STREAM, body=body | change, role=role, expected=status, headers=headers
            )
            require(
                "text/event-stream" not in response.headers.get("content-type", ""),
                "preflight_failure_started_sse",
            )
            phase["negative_cases"][label] = {"http_status": status}
        self.finish(phase)

    def ingest(self, version):
        phase = self.begin(
            "ingest_" + version,
            embeddings=1,
            dependencies=("preflight",) if version == "v1" else ("private",),
        )
        if phase is None:
            return
        filename, raw = f"lesson22-native-series-{version}.md", fixture(version)
        require(len(raw.decode()) < 256, "fixture_must_fit_one_chunk")
        path = DIRECTORY / "fixtures" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            require(path.read_bytes() == raw, "fictional_fixture_changed")
        else:
            path.write_bytes(raw)
        with self.database.sessions() as session:
            prior = list(
                session.scalars(
                    select(IngestionJobRow).where(
                        IngestionJobRow.filename == filename,
                        IngestionJobRow.principal_id
                        == UUID(self.bindings["users"]["editor"]["principal_id"]),
                    )
                )
            )
        require(not prior, "existing_job_requires_manual_reconciliation")
        target = (
            "/api/v1/ingestion-jobs?knowledge_base_id="
            + self.bindings["knowledge_bases"]["general"]
            + "&"
            + OPTIONS
            if version == "v1"
            else "/api/v1/document-series/"
            + self.jobs["v1"]["series_id"]
            + "/revisions?expected_base_revision=1&"
            + OPTIONS
        )
        idem = '"' + str(uuid5(NAMESPACE_URL, "docmind/lesson22/native/" + version)) + '"'
        phase.update(filename=filename, source_sha256=sha256(raw).hexdigest(), idempotency_key=idem)
        self.save()
        job = self.request(
            target,
            role="editor",
            raw=(filename, raw),
            expected=(200, 202),
            headers={"Idempotency-Key": idem},
        ).json()
        self.jobs[version] = job
        self.body["series_ids"] = [job["series_id"]]
        self.save()

        def terminal():
            value = self.request("/api/v1/ingestion-jobs/" + job["id"], role="editor").json()
            require(value["status"] not in {"failed", "needs_review"}, "native_worker_job_failed")
            return value if value["status"] == "succeeded" else None

        job = wait_for(terminal, "native_linux_worker_timeout", 120)
        self.jobs[version] = job
        with self.database.sessions() as session:
            chunks = session.get(ChunkSetRow, UUID(job["chunk_set_id"]))
            require(chunks.chunk_count == 1, "embedding_input_count_exceeds_one")
        rows = self.ledger(job["id"])
        require(
            len(rows) == 1
            and rows[0]["operation"] == "embedding"
            and rows[0]["model"] == "text-embedding-v4"
            and rows[0]["reserved_tokens"] <= 8192,
            "one_native_embedding_required",
        )
        phase["job"] = job
        if version == "v1":
            private = self.private_source()
            public = {
                "document_id": job["result_document_id"],
                "chunk_set_id": job["chunk_set_id"],
                "index_id": job["vector_index_id"],
            }
            explicit = {key: value for key, value in self.body.items() if key != "series_ids"}
            phase["private_source_preflight"] = {}
            for name, sources in (("private", [private]), ("mixed", [public, private])):
                self.request(STREAM, body=explicit | {"sources": sources}, expected=404)
                phase["private_source_preflight"][name] = {"http_status": 404, "model_calls": 0}
            state, events = self.read_stream(
                self.body | {"question": "zzqxvjklesson22cryptonomatch"},
            )
            require(
                state.result.status == "insufficient_evidence"
                and state.result.generation is None
                and state.result.verification is None
                and state.result.retrieval.status == "no_candidates",
                "empty_keyword_context_did_not_refuse",
            )
            phase["empty_keyword_context"] = {"events": events, "model_calls": 0}
        self.finish(phase)

    def ingest_v1(self):
        self.ingest("v1")

    def ingest_v2(self):
        self.ingest("v2")

    def assert_answer(self, result, day, state):
        require(
            result.status == "answered"
            and any(term in result.answer for term in (day, "星期" + day[-1])),
            "fictional_answer_incorrect",
        )
        require(result.cache and result.cache.state == state, "cache_state_incorrect")
        require(result.claims and result.citations and result.support_check, "quality_gate_missing")
        require(result.request_id == result.retrieval.request_id, "outer_nested_request_id")
        require(
            result.retrieval.model_requests == result.retrieval.model_input_tokens == 0,
            "keyword_answer_called_retrieval_model",
        )
        if state == "hit":
            require(
                result.cache.new_model_requests == 0
                and result.generation is None
                and result.verification is None
                and result.retrieval.query_rewrite is None
                and result.retrieval.reranking is None
                and result.cache.provenance is not None,
                "hit_current_usage_or_provenance",
            )
            require(
                result.cache.provenance.origin_request_id != result.request_id,
                "hit_reused_origin_request_id",
            )
            require(not self.ledger(str(result.request_id)), "hit_charged_new_request")
        else:
            require(
                result.generation and result.verification and result.cache.new_model_requests == 2,
                "cold_native_receipts_missing",
            )
        return {
            "request_id": str(result.request_id),
            "answer_sha256": sha256(result.answer.encode()).hexdigest(),
            "cache": result.cache.model_dump(mode="json"),
            "source_ids": [str(source.document_id) for source in result.retrieval.sources],
        }

    def sync(self, body=None, role="reader", base=None):
        return AnswerResponse.model_validate(
            self.request(
                ANSWER,
                body=body or self.body,
                role=role,
                base=base,
            ).json()
        )

    def cold(self):
        phase = self.begin("cold", generations=2, dependencies=("ingest_v1",))
        if phase is None:
            return
        state, events = self.read_stream(self.body, phase)
        result = state.result
        phase["cold"] = self.assert_answer(result, "周三", "miss")
        drafts = [event for event in events if event["event"] == "draft_delta"]
        final = next(event for event in events if event["event"] == "final")
        require(
            state.draft_enabled and drafts and all(event["unverified"] for event in drafts),
            "real_unverified_draft_required",
        )
        require(drafts[0]["elapsed_ms"] < final["elapsed_ms"], "draft_not_before_final")
        phase["events"] = events
        phase["quotes_checked"] = self.verify_quotes(result)
        # Own validated origin is retained to seed isolated native zero-fee probes.
        (DIRECTORY / "origin-v1.json").write_text(result.model_dump_json(indent=2), "utf-8")
        with native_app(self.settings) as (_, application):
            with self.full_model_capacity(application):
                self.warm_checks(phase, result)
        self.finish(phase)

    def warm_checks(self, phase, result):
        warm = self.sync()
        phase["sync_warm"] = self.assert_answer(warm, "周三", "hit")
        require(warm.cache.provenance.origin_request_id == result.request_id, "wrong_hit_origin")
        state2, events2 = self.read_stream(self.body)
        phase["sse_warm"] = self.assert_answer(state2.result, "周三", "hit")
        require(not any(e["event"] == "draft_delta" for e in events2), "warm_hit_emitted_draft")
        require(
            set(e["event"] for e in events2) <= {"accepted", "progress", "final", "done"},
            "warm_hit_unexpected_events",
        )
        phase["warm_events"] = events2
        require(
            len({result.request_id, warm.request_id, state2.result.request_id}) == 3,
            "warm_request_ids_not_fresh",
        )

    def resume_cold_warm(self):
        """Explicit zero-generation continuation after a proven paid cold result."""
        phase = self.report["phases"].get("cold", {})
        require(
            phase.get("status") == "attempted"
            and phase.get("cold")
            and phase.get("quotes_checked", 0) > 0,
            "paid_cold_result_not_proven",
        )
        origin = AnswerResponse.model_validate_json(
            (DIRECTORY / "origin-v1.json").read_text(encoding="utf-8")
        )
        require(str(origin.request_id) == phase["cold"]["request_id"], "saved_cold_origin_mismatch")
        rows = self.ledger(str(origin.request_id))
        require(
            len(rows) == 2 and all(row["status"] == "succeeded" for row in rows),
            "paid_cold_receipts_not_settled",
        )
        phase["paid_portion_verified"] = {
            "request_id": str(origin.request_id),
            "generation_calls": 2,
            "resumed_without_reposting_cold": True,
        }
        phase["warm_continuation_attempted_at"] = stamp()
        self.save()
        with native_app(self.settings) as (_, application):
            with self.full_model_capacity(application):
                with access_scope(self.trusted_scope(application)):
                    snapshot = CacheSnapshot.prepare(
                        application.state.answer_service, AnswerRequest.model_validate(self.body)
                    )
                    # Re-sign only this actual charged actor/source response;
                    # TTL may have elapsed during diagnostics. No provider is invoked.
                    with application.state.answer_cache.begin(snapshot, uuid4(), "refresh") as fill:
                        fill.store(origin)
                self.warm_checks(phase, origin)
        self.finish(phase)

        for failure in self.report["failures"]:
            if failure["phase"] == "cold" and failure["code"] == "native_verification_failed":
                failure["resolution"] = "hit_ledger_uuid_parameter_fixed_zero_paid_continuation"
                failure["resolved_at"] = stamp()
        self.save()

    def concurrent(self):
        phase = self.begin("concurrent", generations=2, dependencies=("cold",))
        if phase is None:
            return
        self.token()
        body = self.body | {"question": "请问澄星资料的发布批准窗口为周几？"}
        barrier = threading.Barrier(2)

        def ask(_):
            barrier.wait(timeout=10)
            return self.sync(body)

        with ThreadPoolExecutor(max_workers=2) as pool:
            answers = list(pool.map(ask, range(2)))
        require(
            sorted(answer.cache.state for answer in answers) == ["hit", "miss"],
            "healthy_singleflight_requires_one_leader_one_follower",
        )
        phase["responses"] = [
            self.assert_answer(answer, "周三", answer.cache.state) for answer in answers
        ]
        require(answers[0].answer == answers[1].answer, "singleflight_answer_changed")
        require(
            len([row for row in self.ledger() if row["id"] not in phase["ledger_ids_before"]]) == 2,
            "singleflight_paid_call_count",
        )
        self.finish(phase)

    def private(self):
        phase = self.begin("private", generations=2, dependencies=("concurrent",))
        if phase is None:
            return
        result = self.sync(role="admin")
        phase["admin_same_exact_question"] = self.assert_answer(result, "周三", "miss")
        require(result.cache.provenance is None, "private_cache_leaked_reader_origin")
        self.finish(phase)

    def revision(self):
        phase = self.begin("revision", generations=2, dependencies=("ingest_v2",))
        if phase is None:
            return
        result = self.sync()
        phase["current_after_revision"] = self.assert_answer(result, "周五", "miss")
        require(
            all(
                str(source.document_id) == self.jobs["v2"]["result_document_id"]
                for source in result.retrieval.sources
            ),
            "current_not_v2",
        )
        (DIRECTORY / "origin-v2.json").write_text(result.model_dump_json(indent=2), "utf-8")
        self.finish(phase)

    def trusted_scope(self, application, role="reader"):
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/",
                "headers": [(b"authorization", ("Bearer " + self.token(role)).encode())],
            }
        )
        return application.state.access_provider(request)

    @contextmanager
    def full_model_capacity(self, application):
        """Real native leases ensure a supposed free hit cannot fall into paid work."""
        leases, errors = [], []
        stop = threading.Event()
        heartbeat = None
        try:
            for role in ("editor", "admin"):
                leases.append(
                    application.state.resource_controller.acquire(
                        self.trusted_scope(application, role),
                        "model",
                        uuid4(),
                    )
                )

            def renew():
                while not stop.wait(0.1):
                    try:
                        for lease in leases:
                            lease.renew()
                    except Exception:
                        errors.append("model_lease_heartbeat_failed")
                        return

            heartbeat = threading.Thread(target=renew, daemon=True)
            heartbeat.start()
            yield leases
            require(not errors, "model_lease_heartbeat_failed")
            for lease in leases:
                lease.check()
        finally:
            stop.set()
            if heartbeat is not None:
                heartbeat.join(5)
            for lease in reversed(leases):
                lease.release()

    def probes(self):
        phase = self.begin("probes", dependencies=("revision",))
        if phase is None:
            return
        origin = AnswerResponse.model_validate_json(
            (DIRECTORY / "origin-v2.json").read_text(encoding="utf-8")
        )
        identifier = uuid4().hex[:16]
        settings = self.settings.model_copy(
            update={
                "resource_namespace": "lesson22-probe-" + identifier,
                "answer_cache_namespace": "lesson22_probe_" + identifier,
                "answer_cache_ttl_seconds": 3,
            }
        )
        with native_app(settings) as (_, application):
            cache = application.state.answer_cache
            service = application.state.answer_service
            with access_scope(self.trusted_scope(application)):
                snapshot = CacheSnapshot.prepare(service, AnswerRequest.model_validate(self.body))
                with cache.begin(snapshot, uuid4()) as fill:
                    require(fill.is_leader, "isolated_probe_not_cold")
                    fill.store(origin)
                with cache.begin(snapshot, uuid4()) as hit:
                    require(hit.hit_response is not None, "native_ttl_probe_no_hit")
                time.sleep(3.1)  # Real Redis/server/wall time; no fake clock.
                with cache.begin(snapshot, uuid4()) as expired:
                    require(
                        expired.is_leader and expired.hit_response is None, "native_ttl_no_expiry"
                    )
                logical, old, new = uuid4().hex, uuid4().hex, uuid4().hex
                controller = application.state.resource_controller
                require(controller.lock(logical, old, 10), "old_owner_not_admitted")
                time.sleep(0.03)
                require(controller.lock(logical, new, 5000), "new_owner_not_admitted")
                require(not controller.publish(logical, old, old, 3000), "stale_owner_published")
                require(controller.publish(logical, new, new, 3000), "current_owner_cannot_publish")
                require(controller.get_pointer(logical) == new, "stale_owner_overwrote_pointer")
                controller.lock_release(logical, new)
        phase.update(
            kind="internal_native_cache_decision_probe_no_generation",
            real_ttl_seconds=3,
            hit_then_expired_leader=True,
            stale_owner_publish=False,
        )
        self.finish(phase)

    def limits(self):
        phase = self.begin("limits", dependencies=("revision",))
        if phase is None:
            return
        identifier = uuid4().hex[:16]
        settings = self.settings.model_copy(
            update={
                "resource_namespace": "lesson22-limits-" + identifier,
                "resource_request_principal_burst": 2,
                "resource_request_rate_period_seconds": 600,
                "answer_cache_namespace": "lesson22_limits_" + identifier,
            }
        )
        with native_app(settings) as (base, application):
            controller = application.state.resource_controller
            leases = []
            stop = threading.Event()
            errors = []
            try:
                for role in ("editor", "admin"):
                    leases.append(
                        controller.acquire(self.trusted_scope(application, role), "model", uuid4())
                    )

                def renew():
                    while not stop.wait(0.1):
                        try:
                            for lease in leases:
                                lease.renew()
                        except Exception:
                            errors.append("native_model_lease_renew_failed")
                            return

                heartbeat = threading.Thread(target=renew, daemon=True)
                heartbeat.start()
                # Seed from the authentic charged reader response under a fresh,
                # isolated resource namespace. Origin receipt validation still runs.
                origin = AnswerResponse.model_validate_json(
                    (DIRECTORY / "origin-v2.json").read_text(encoding="utf-8"),
                )
                with access_scope(self.trusted_scope(application)):
                    snapshot = CacheSnapshot.prepare(
                        application.state.answer_service,
                        AnswerRequest.model_validate(self.body),
                    )
                    with application.state.answer_cache.begin(snapshot, uuid4()) as fill:
                        fill.store(origin)
                # Both cache hits must still debit the request bucket, even
                # while every model slot is held by real Redis leases.
                phase["warm_hits_with_model_capacity_full"] = []
                for _ in range(2):
                    result = self.sync(base=base)
                    phase["warm_hits_with_model_capacity_full"].append(
                        self.assert_answer(result, "周五", "hit")
                    )
                denied = self.request(ANSWER, body=self.body, base=base, expected=429)
                require(int(denied.headers.get("Retry-After", "0")) > 0, "rate_retry_after_missing")
                require(
                    denied.json()["error"]["code"] == "resource_rate_limited",
                    "wrong_rate_error_code",
                )
                phase["rate"] = {
                    "allowed": 2,
                    "third_status": 429,
                    "code": denied.json()["error"]["code"],
                    "retry_after": denied.headers["Retry-After"],
                    "warm_hits_still_count_request_bucket": True,
                }
                phase["held_native_model_leases"] = len(leases)
                for lease in leases:
                    lease.check()
                require(not errors, "model_heartbeat_failed")
            finally:
                stop.set()
                if "heartbeat" in locals():
                    heartbeat.join(5)
                for lease in reversed(leases):
                    lease.release()
        self.finish(phase)

    def lifecycle(self):
        require(self.allow_fixture_mutations, "explicit_own_fixture_mutation_flag_required")
        phase = self.begin("lifecycle", dependencies=("revision",))
        if phase is None:
            return
        series = self.jobs["v1"]["series_id"]
        path = "/api/v1/document-series/" + series
        before = self.request(path + "/lifecycle").json()
        require(not before["deleted"] and before["generation"] == 0, "own_fixture_lifecycle_drift")
        origin = AnswerResponse.model_validate_json(
            (DIRECTORY / "origin-v2.json").read_text(encoding="utf-8")
        )
        with native_app(self.settings) as (_, application):
            with access_scope(self.trusted_scope(application)):
                snapshot = CacheSnapshot.prepare(
                    application.state.answer_service, AnswerRequest.model_validate(self.body)
                )
                digest_before = snapshot.fingerprint
                with application.state.answer_cache.begin(snapshot, uuid4(), "refresh") as fill:
                    fill.store(origin)
        phase["delete_attempted_at"] = stamp()
        self.save()
        deleted = self.request(
            path + "/lifecycle", method="DELETE", role="admin", body={"expected_generation": 0}
        ).json()
        require(deleted["deleted"] and deleted["generation"] == 1, "delete_generation")
        self.request(ANSWER, body=self.body, expected=404)
        phase["warm_key_after_delete_http"] = 404
        for kind in ("cleanup", "restore"):
            phase[kind + "_attempted_at"] = stamp()
            self.save()
            task = self.request(
                path + "/maintenance",
                role="admin",
                expected=202,
                body={"kind": kind, "expected_generation": 1},
            ).json()
            phase[kind + "_task_id"] = task["id"]
            self.save()

            def terminal():
                value = self.request(path + "/maintenance/" + task["id"], role="admin").json()
                require(
                    value["status"] not in {"failed", "needs_review", "superseded"},
                    "own_maintenance_failed",
                )
                return value if value["status"] == "succeeded" else None

            phase[kind] = wait_for(terminal, "maintenance_worker_timeout", 120)
        restored = self.request(path + "/lifecycle").json()
        require(not restored["deleted"] and restored["generation"] == 2, "restore_generation")
        with native_app(self.settings) as (_, application):
            with access_scope(self.trusted_scope(application)):
                snapshot = CacheSnapshot.prepare(
                    application.state.answer_service, AnswerRequest.model_validate(self.body)
                )
                require(snapshot.fingerprint != digest_before, "restore_reused_old_fingerprint")
                with application.state.answer_cache.begin(snapshot, uuid4()) as decision:
                    require(
                        decision.is_leader and decision.hit_response is None,
                        "restore_reused_old_cache",
                    )
        phase.update(restored=restored, restored_probe="native_miss_no_generation")
        self.finish(phase)

    def final(self):
        phase = self.begin("final", dependencies=PHASES[:-1])
        if phase is None:
            self.invariants()
            self.report["status"] = "verified"
            self.save()
            return
        rows = self.invariants()
        require(
            len(rows) == 10 and all(row["status"] == "succeeded" for row in rows),
            "planned_native_calls_not_complete",
        )
        phase.update(
            historical_files_unchanged=True,
            historical_ledger_unchanged=True,
            service_faults="not_run_operator_gate_required",
            exactly_once_cloud_execution_claimed=False,
        )
        self.finish(phase)

    def close(self):
        self.client.close()
        self.database.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="第二十二课原生验收；默认仅零费用预检。")
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--phase", choices=PHASES + ("resume_cold_warm",), default="preflight")
    parser.add_argument("--allow-paid-models", action="store_true")
    parser.add_argument("--allow-own-fixture-mutations", action="store_true")
    args = parser.parse_args(argv)
    verifier = None
    try:
        verifier = Verification(
            args.base_url, args.allow_paid_models, args.allow_own_fixture_mutations
        )
        getattr(verifier, args.phase)()
        print(json.dumps({"phase": args.phase, "status": "verified"}), flush=True)
        return 0
    except Exception as exc:
        code = str(exc) if isinstance(exc, VerificationError) else "native_verification_failed"
        if verifier is not None:
            verifier.report["failures"].append({"phase": args.phase, "at": stamp(), "code": code})
            verifier.report["status"] = "needs_review"
            verifier.save()
        print(json.dumps({"phase": args.phase, "status": "needs_review", "code": code}), flush=True)
        return 1
    finally:
        if verifier is not None:
            verifier.close()


if __name__ == "__main__":
    raise SystemExit(main())
