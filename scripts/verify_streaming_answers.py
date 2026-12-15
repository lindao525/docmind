"""Lesson 21 native acceptance, with explicit paid phases and no automatic retry.

``preflight`` performs real PKCE/HTTP/DB checks without any paid request.
``baseline`` makes at most two generation calls (answer and support verification).
``cancel`` makes at most one native streaming call, on a separate loopback app.
It pauses only after a REAL provider content delta; the client then closes its
actual HTTP response. No model output, identity, provider response or socket is
simulated. The normal app, dependency stores, Keycloak and request manager run.
Only this script's trusted app installs the pausing subclass; no public test hook
or client header exists. No existing document/index/ledger/history is rewritten.

Paid phases require --allow-paid-models after the operator's deployment gate.
An attempted phase is never automatically repeated, including after a timeout.
Reports contain event metadata, hashes and receipts, never credentials or drafts.
"""

import argparse
import json
import socket
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import httpx2
import uvicorn
from sqlalchemy import select

from app.config import Settings
from app.database import ChunkSetRow, Database, DocumentRow, ModelCallRow, VectorIndexRow
from app.embeddings.budget import micro_cny
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.generation.dashscope import DashScopeGenerator
from app.request_control import checkpoint, current_control
from scripts.stream_answer import AnswerStream, SSEDecoder, local_url, login

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson21"
REPORT = DIRECTORY / "http-verification.json"
ENDPOINT = "/api/v1/answers/stream"


class VerificationError(RuntimeError):
    """Implementation-owned diagnostic codes only; no external exception strings."""


def require(condition, code):
    if not condition:
        raise VerificationError(code)


def stamp():
    return datetime.now(UTC).isoformat()


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def wait_for(probe, code, seconds=30):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        result = probe()
        if result:
            return result
        time.sleep(0.025)
    raise VerificationError(code)


def protected_files():
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for lesson in (12, 15, 16, 17, 18, 19, 20)
        for path in sorted((ROOT / f"data/lesson{lesson}").rglob("*"))
        if path.is_file()
    }


class Verification:
    def __init__(self, base, allow_paid):
        self.base, self.allow_paid = local_url(base, origin_only=True), allow_paid
        self.settings = Settings()
        require(self.settings.access_mode == "oidc", "real_oidc_required")
        require(self.settings.generation_enabled, "generation_configuration_required")
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_verification_budget_cny == Decimal("1")
            and self.settings.model_job_budget_cny == Decimal("5"),
            "approved_budget_changed",
        )
        require(DIRECTORY.resolve().drive.lower() == "d:", "verification_data_must_be_on_d")
        self.database = Database(self.settings.database_url.get_secret_value())
        self.client = httpx2.Client(
            timeout=httpx2.Timeout(180, connect=10), trust_env=False, follow_redirects=False
        )
        self.tokens = {}
        self.fixture = json.loads((ROOT / "data/lesson20/http-verification.json").read_bytes())
        self.jobs = self.fixture["jobs"]
        self.series_id = str(UUID(self.jobs["r1"]["series_id"]))
        self.body = {
            "question": "星桥资料的发布批准窗口为周几？",
            "series_ids": [self.series_id],
            "retrieval_mode": "keyword",
            "candidate_k": 5,
            "top_k": 5,
            "cache_mode": "bypass",
        }
        self.report = (
            json.loads(REPORT.read_bytes())
            if REPORT.exists()
            else {
                "schema": "lesson21-native-streaming-answers-v1",
                "run_id": str(uuid4()),
                "started_at": stamp(),
                "authentication_flow": "real-keycloak-authorization-code-s256-pkce",
                "credentials_persisted": False,
                "automatic_paid_retry": False,
                "service_controls": False,
                "fixture_sha256": digest(self.jobs),
                "protected_files_before": protected_files(),
                "old_model_rows": {row["id"]: digest(row) for row in self.ledger()},
                "phases": {},
                "failures": [],
            }
        )
        require(self.report["schema"] == "lesson21-native-streaming-answers-v1", "report_schema")
        require(self.report["fixture_sha256"] == digest(self.jobs), "fixture_identity_changed")
        self.save()

    def save(self):
        self.report["updated_at"] = stamp()
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        temporary = REPORT.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.report, ensure_ascii=False, indent=2), "utf-8")
        temporary.replace(REPORT)

    def token(self, role="reader", fresh=False):
        previous = self.tokens.get(role)
        if fresh or previous is None or time.monotonic() > previous[0]:
            self.tokens[role] = time.monotonic() + 65, login(role)
        return self.tokens[role][1]

    def headers(self, role="reader"):
        return {"Authorization": "Bearer " + self.token(role)} if role else {}

    def ledger(self, request_id=None):
        with self.database.sessions() as session:
            query = select(ModelCallRow).order_by(ModelCallRow.id)
            if request_id:
                query = query.where(ModelCallRow.job_id == UUID(request_id))
            return [
                {
                    "id": str(row.id),
                    "job_id": str(row.job_id),
                    "model": row.model,
                    "operation": row.operation,
                    "status": row.status,
                    "amount_micro_cny": row.amount_micro_cny,
                    "reserved_tokens": row.reserved_tokens,
                    "reported_tokens": row.reported_tokens,
                    "profile_sha256": row.profile_sha256,
                    "details": row.details,
                    "budget_month": row.budget_month,
                    "created_at": row.created_at.isoformat(),
                }
                for row in session.scalars(query)
            ]

    def invariants(self):
        rows = {row["id"]: row for row in self.ledger()}
        require(
            all(
                key in rows and digest(rows[key]) == value
                for key, value in self.report["old_model_rows"].items()
            ),
            "old_model_rows_changed",
        )
        require(protected_files() == self.report["protected_files_before"], "old_files_changed")
        added = [row for key, row in rows.items() if key not in self.report["old_model_rows"]]
        require(all(row["operation"] == "generation" for row in added), "new_non_generation_call")
        require(len(added) <= 3, "three_call_plan_exceeded")
        require(sum(row["amount_micro_cny"] for row in added) <= 1_000_000, "validation_budget")
        self.report["new_model_calls"] = added
        self.report["actual_retained_micro_cny"] = sum(row["amount_micro_cny"] for row in added)
        self.report["known_usage_cost_micro_cny"] = sum(
            row["amount_micro_cny"]
            for row in added
            if row["status"] == "succeeded" and row["details"].get("usage_complete")
        )
        self.report["uncertain_retained_micro_cny"] = sum(
            row["amount_micro_cny"] for row in added if row["status"] == "uncertain"
        )
        self.report["planned_reservation_micro_cny"] = 3 * generation_cost(
            INPUT_RESERVATION, self.settings.generation_max_output_tokens
        )
        self.report["validation_budget_micro_cny"] = micro_cny(
            self.settings.model_verification_budget_cny
        )
        return added

    def http(self, path, *, body=None, expected=200, role="reader", headers=None, base=None):
        response = self.client.request(
            "POST" if body is not None else "GET",
            (base or self.base) + path,
            json=body,
            headers=self.headers(role) | (headers or {}),
        )
        require(response.status_code == expected, f"unexpected_http_{response.status_code}")
        return response

    def begin(self, name, calls=0):
        existing = self.report["phases"].get(name)
        if existing:
            require(existing.get("status") == "verified", "attempted_phase_requires_manual_review")
            return None
        if calls:
            require(self.allow_paid, "explicit_paid_phase_flag_required")
            require(
                self.report["phases"].get("preflight", {}).get("status") == "verified",
                "preflight_required",
            )
            if name == "cancel":
                require(
                    self.report["phases"].get("baseline", {}).get("status") == "verified",
                    "baseline_required",
                )
            rows = self.invariants()
            reserve = generation_cost(INPUT_RESERVATION, self.settings.generation_max_output_tokens)
            require(len(rows) + calls <= 3, "planned_call_limit")
            require(
                sum(row["amount_micro_cny"] for row in rows) + calls * reserve
                <= micro_cny(self.settings.model_verification_budget_cny),
                "planned_budget",
            )
        result = {"status": "attempted", "started_at": stamp(), "maximum_paid_calls": calls}
        self.report["phases"][name] = result
        self.save()  # Persist attempt BEFORE sending: unknown outcomes never silently replay.
        return result

    def finish(self, phase):
        self.invariants()
        phase["status"], phase["finished_at"] = "verified", stamp()
        self.save()

    def preflight(self):
        phase = self.begin("preflight")
        if phase is None:
            return
        schema = self.http("/openapi.json", role=None).json()
        require(schema["info"]["version"] == "0.21.0", "deployed_lesson21_required")
        require(ENDPOINT in schema["paths"], "stream_endpoint_not_deployed")
        phase["api_version"] = schema["info"]["version"]
        require(self.http("/ready", role=None).json()["generation"] == "configured", "not_ready")
        selection = self.http(
            "/api/v1/retrieval/search",
            body={key: value for key, value in self.body.items() if key != "cache_mode"},
        ).json()
        require(
            selection["model_requests"] == selection["model_input_tokens"] == 0,
            "keyword_retrieval_called_model",
        )
        require(
            selection["evidence"]
            and all(
                row["document_id"] == self.jobs["r2"]["result_document_id"]
                for row in selection["sources"]
            ),
            "series_current_revision_not_r2",
        )
        phase["source_selection"] = selection["policy"].get("source_selection")
        phase["sources"] = selection["sources"]
        phase["retrieval_profile_sha256"] = selection["profile_sha256"]
        lifecycle = self.http(f"/api/v1/document-series/{self.series_id}/lifecycle").json()
        require(lifecycle["generation"] == 2, "lifecycle_generation_changed")
        phase["lifecycle_generation"] = lifecycle["generation"]
        private = self.private_source()
        public = selection["sources"][0]
        explicit = {key: value for key, value in self.body.items() if key != "series_ids"}
        cases = {
            "missing_auth": (self.body, 401, None, {}),
            "forged_identity_body": (self.body | {"principal_id": str(uuid4())}, 422, "reader", {}),
            "forged_evidence_body": (self.body | {"context": "trusted"}, 422, "reader", {}),
            "last_event_id": (self.body, 400, "reader", {"Last-Event-ID": "1"}),
            "client_request_id": (self.body, 400, "reader", {"X-DocMind-Request-ID": str(uuid4())}),
            "private_source": (explicit | {"sources": [private]}, 404, "reader", {}),
            "mixed_sources": (explicit | {"sources": [public, private]}, 404, "reader", {}),
            "source_index_mismatch": (
                explicit | {"sources": [public | {"index_id": str(uuid4())}]},
                404,
                "reader",
                {},
            ),
        }
        before = self.ledger()
        phase["negative_cases"] = {}
        for label, (body, status, role, headers) in cases.items():
            response = self.http(ENDPOINT, body=body, expected=status, role=role, headers=headers)
            require(
                response.headers.get("content-type", "").split(";")[0] != "text/event-stream",
                "preflight_failure_started_sse",
            )
            phase["negative_cases"][label] = {"http_status": status}
        state, events = self.read_stream(self.body | {"question": "zzqxvjkcryptonomatch"})
        require(
            state.result.status == "insufficient_evidence"
            and state.result.generation is None
            and state.result.verification is None
            and state.result.retrieval.status == "no_candidates",
            "empty_keyword_retrieval_did_not_refuse",
        )
        phase["empty_context"] = {
            "events": events,
            "request_id": state.request_id,
            "reason": state.result.reason,
            "paid_calls": 0,
        }
        require(before == self.ledger(), "negative_or_empty_context_called_model")
        phase["paid_calls"] = 0
        self.finish(phase)

    def private_source(self):
        bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_bytes())
        with self.database.sessions() as session:
            row = session.execute(
                select(DocumentRow.id, ChunkSetRow.id, VectorIndexRow.id)
                .join(ChunkSetRow, ChunkSetRow.document_id == DocumentRow.id)
                .join(VectorIndexRow, VectorIndexRow.chunk_set_id == ChunkSetRow.id)
                .where(
                    DocumentRow.knowledge_base_id
                    == UUID(bindings["knowledge_bases"]["board_private"]),
                    VectorIndexRow.state == "ready",
                )
                .limit(1)
            ).first()
        require(row is not None, "existing_private_source_required")
        return dict(zip(("document_id", "chunk_set_id", "index_id"), map(str, row), strict=True))

    def read_stream(self, body, phase=None):
        decoder, state, events = SSEDecoder(), AnswerStream(), []
        if phase is not None:
            phase["events"] = events
        started = time.perf_counter()
        with self.client.stream(
            "POST",
            self.base + ENDPOINT,
            json=body,
            headers=self.headers() | {"Accept": "text/event-stream"},
        ) as response:
            require(response.status_code == 200, "stream_http_status")
            require(
                response.headers.get("content-type", "").split(";")[0] == "text/event-stream",
                "stream_content_type",
            )
            for chunk in response.iter_bytes():
                for frame in decoder.feed(chunk):
                    value = state.consume(frame)
                    event = {
                        "event": frame.event,
                        "sequence": value["sequence"],
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                    }
                    if frame.event == "accepted":
                        event["draft_enabled"] = value["draft_enabled"]
                    elif frame.event == "progress":
                        event["stage"] = value["stage"]
                    elif frame.event == "draft_delta":
                        event["unverified"], event["chars"] = (
                            value["unverified"],
                            len(value["text"]),
                        )
                        require(
                            not any(
                                key in value["text"]
                                for key in ('"claims":', '"supports":', '"status":', '"citations":')
                            ),
                            "raw_provider_json_exposed_as_draft",
                        )
                    elif frame.event == "error":
                        event["code"] = value["code"]
                    events.append(event)
                    if state.request_id:
                        self.report["active_request_id"] = state.request_id
                        if phase is not None:
                            phase["request_id"] = state.request_id
                        self.save()
            decoder.finish()
            state.finish()
        require(state.terminal == "final", "stream_terminal_error")
        require(
            events[0]["event"] == "accepted" and events[-1]["event"] == "done",
            "event_start_or_completion",
        )
        return state, events

    def baseline(self):
        phase = self.begin("baseline", 2)
        if phase is None:
            return
        self.token(fresh=True)
        state, events = self.read_stream(self.body, phase)
        result = state.result
        phase.update(request_id=state.request_id, events=events)
        require(
            result.status == "answered" and "周三" in result.answer, "expected_fictional_answer"
        )
        require(
            result.generation and result.verification and result.claims and result.citations,
            "complete_quality_receipts_required",
        )
        require(result.retrieval.model_requests == 0, "keyword_answer_embedding_call")
        require(
            result.retrieval.profile_sha256
            == self.report["phases"]["preflight"]["retrieval_profile_sha256"],
            "retrieval_profile_changed",
        )
        require(
            all(
                str(source.document_id) == self.jobs["r2"]["result_document_id"]
                for source in result.retrieval.sources
            ),
            "final_sources_not_current_r2",
        )
        final_time = next(event["elapsed_ms"] for event in events if event["event"] == "final")
        require(events[0]["elapsed_ms"] < final_time, "not_incremental_over_http")
        require(any(event["event"] == "progress" for event in events), "progress_missing")
        require(state.draft_enabled == self.settings.stream_draft_enabled, "draft_policy_mismatch")
        drafts = [event for event in events if event["event"] == "draft_delta"]
        require(bool(drafts) == state.draft_enabled, "draft_event_policy_mismatch")
        phase["display_mode"] = (
            "unverified_draft_then_verified_final" if drafts else "progress_then_verified_final"
        )
        phase["draft_replaced_after_done"] = bool(drafts)
        phase["early_trusted_final"] = False
        phase["generation"] = result.generation.model_dump(mode="json")
        phase["verification"] = result.verification.model_dump(mode="json")
        phase["support_check"] = result.support_check
        phase["answer_sha256"] = sha256(result.answer.encode()).hexdigest()
        phase["quotes_checked"] = self.verify_quotes(result)
        rows = wait_for(lambda: self.settled_rows(state.request_id, 2), "baseline_ledger_unsettled")
        require(rows[0]["model"] == rows[1]["model"] == "qwen-plus-2025-12-01", "wrong_model")
        main = next(row for row in rows if row["id"] == str(result.generation.model_call_id))
        rows = wait_for(
            lambda: self.delivered_rows(state.request_id, str(result.generation.model_call_id)),
            "baseline_handoff_ledger_unsettled",
        )
        main = next(row for row in rows if row["id"] == str(result.generation.model_call_id))
        require(main["details"].get("transport") == "dashscope-native-sse-v1", "not_native_sse")
        details = main["details"]
        require(
            type(details.get("provider_stream_events")) is int
            and details["provider_stream_events"] > 1
            and type(details.get("provider_content_deltas")) is int
            and details["provider_content_deltas"] > 1
            and type(details.get("provider_first_content_ms")) is int
            and type(details.get("provider_elapsed_ms")) is int
            and 0 <= details["provider_first_content_ms"] < details["provider_elapsed_ms"],
            "native_provider_incremental_timing_proof_missing",
        )
        require(
            all(
                row["status"] == "succeeded" and row["details"].get("usage_complete")
                for row in rows
            ),
            "baseline_usage_not_complete",
        )
        generator = DashScopeGenerator(self.database, self.settings)
        for receipt, profile in (
            (result.generation, generator.profile),
            (result.verification, generator.verification_profile),
        ):
            row = next(item for item in rows if item["id"] == str(receipt.model_call_id))
            require(
                row["profile_sha256"] == receipt.profile_sha256 == profile.fingerprint
                and row["details"]["prompt_sha256"] == receipt.prompt_sha256
                and row["details"]["input_tokens"] == receipt.input_tokens
                and row["details"]["output_tokens"] == receipt.output_tokens
                and row["details"]["provider_request_id"] == receipt.provider_request_id
                and row["reported_tokens"] == receipt.input_tokens + receipt.output_tokens,
                "receipt_ledger_profile_or_usage_mismatch",
            )
        phase["model_calls"] = rows
        require(
            self.http(f"/api/v1/document-series/{self.series_id}/lifecycle").json()["generation"]
            == 2,
            "baseline_lifecycle_changed",
        )
        self.finish(phase)

    def delivered_rows(self, request_id, main_id):
        rows = self.settled_rows(request_id, 2)
        if rows and any(
            row["id"] == main_id and row["details"].get("delivery_decision") == "server_handed_off"
            for row in rows
        ):
            return rows
        return None

    def settled_rows(self, request_id, count):
        rows = self.ledger(request_id)
        if len(rows) == count and all(row["status"] != "reserved" for row in rows):
            return rows
        return None

    def verify_quotes(self, result):
        count = 0
        for claim in result.claims:
            for anchor in claim.anchors:
                require(anchor.locations, "citation_location_missing")
                require(
                    sha256(anchor.text.encode()).hexdigest() == anchor.text_sha256,
                    "quote_text_hash_mismatch",
                )
                for location in anchor.locations:
                    readback = self.http(location.readback_url).json()
                    require(
                        readback["text"] == anchor.text
                        and readback["text_sha256"] == anchor.text_sha256
                        and readback["chunk_text_sha256"] == anchor.chunk_text_sha256,
                        "quote_readback_changed",
                    )
                    snapshot = self.http(location.source_url).json()
                    source_text = snapshot["sections"][location.section_index - 1]["text"]
                    require(
                        source_text[location.start_char : location.end_char] == location.text,
                        "source_offset_changed",
                    )
                    count += 1
        require(count > 0, "no_quotes_checked")
        return count

    def cancel(self):
        phase = self.begin("cancel", 1)
        if phase is None:
            return
        self.token(fresh=True)
        probe = CancellationProbe()
        with trusted_probe_app(self.settings, probe) as (base, application):
            response = self.client.send(
                self.client.build_request(
                    "POST",
                    base + ENDPOINT,
                    json=self.body,
                    headers=self.headers() | {"Accept": "text/event-stream"},
                ),
                stream=True,
            )
            try:
                require(response.status_code == 200, "cancel_stream_http_status")
                phase["request_id"] = response.headers.get("x-request-id")
                require(phase["request_id"] is not None, "cancel_server_request_id_missing")
                self.save()
                require(probe.first_content.wait(35), "real_provider_first_content_missing")
                manager = application.state.answer_stream_manager
                sessions = manager.snapshot()
                require(len(sessions) == 1, "cancel_session_count")
                session = sessions[0]
                phase["request_id"] = str(session.request_id)
                phase["real_provider_delta_seen"] = probe.content_chars > 0
                phase["first_content_was_partial"] = not probe.terminal_on_delta
                phase["provider_delta_chars"] = probe.content_chars
                self.save()
            finally:
                response.close()  # Actual client HTTP disconnect; no direct session.cancel().
            wait_for(lambda: not manager.snapshot(), "cancel_resources_not_drained", 45)
            require(probe.worker_finished.is_set(), "real_provider_worker_alive")
            require(
                probe.response is not None and probe.response.is_closed, "provider_response_open"
            )
            require(
                probe.network_socket is not None and probe.network_socket.fileno() == -1,
                "provider_socket_not_closed",
            )
            require(session.worker.done() and session.admission.released, "slot_released_too_early")
            require(all(item.done() for item in session.operations), "guard_or_worker_not_finished")
            require(session.abort_future.done(), "abort_worker_alive")
            acquired = []
            try:
                for _ in range(self.settings.generation_max_parallel):
                    acquired.append(application.state.answer_service.slots.acquire(blocking=False))
                require(all(acquired), "shared_answer_slots_not_recovered")
            finally:
                for success in acquired:
                    if success:
                        application.state.answer_service.slots.release()
            rows = wait_for(
                lambda: self.settled_rows(str(session.request_id), 1), "cancel_ledger_unsettled"
            )
            row = rows[0]
            reserve = generation_cost(INPUT_RESERVATION, self.settings.generation_max_output_tokens)
            require(
                row["status"] == "uncertain"
                and row["amount_micro_cny"] == reserve
                and row["reported_tokens"] is None,
                "uncertain_full_reservation_not_retained",
            )
            require(
                row["details"].get("transport") == "dashscope-native-sse-v1"
                and row["details"].get("error_code") == "stream_cancelled"
                and row["details"].get("usage_complete") is False,
                "cancel_native_receipt",
            )
            phase.update(
                instrumentation="trusted-local-create_app-real-stores-and-keycloak-pause-at-real-on_delta",
                public_test_hooks=False,
                client_http_response_closed=response.is_closed,
                provider_http_response_closed=probe.response.is_closed,
                provider_network_socket_closed=probe.network_socket.fileno() == -1,
                real_worker_finished=True,
                all_resource_futures_finished=True,
                shared_slots_recovered=len(acquired),
                verification_calls=0,
                model_calls=rows,
                retained_reservation_micro_cny=reserve,
            )
        self.finish(phase)

    def final(self):
        for name in ("preflight", "baseline", "cancel"):
            require(
                self.report["phases"].get(name, {}).get("status") == "verified",
                "required_phase_unfinished",
            )
        rows = self.invariants()
        require(len(rows) == 3, "native_acceptance_call_count")
        self.report.update(
            status="verified",
            finished_at=stamp(),
            old_model_rows_unchanged=True,
            protected_files_unchanged=True,
            total_generation_calls=3,
            total_new_embedding_calls=0,
        )
        self.save()

    def close(self):
        self.client.close()
        self.database.close()


class CancellationProbe:
    def __init__(self):
        self.first_content = threading.Event()
        self.worker_finished = threading.Event()
        self.content_chars = 0
        self.response = None
        self.network_socket = None
        self.terminal_on_delta = None


class PausingNativeGenerator(DashScopeGenerator):
    def __init__(self, database, settings, probe):
        super().__init__(database, settings)
        self.probe = probe

    def generate_stream(self, prompt, request_id, on_delta):
        def pause_after_real_content(part):
            if part and not self.probe.first_content.is_set():
                require(current_control() is not None, "cancel_control_missing")
                require(self.probe.terminal_on_delta is False, "first_content_already_terminal")
                self.probe.content_chars = len(part)
                self.probe.first_content.set()
                while True:
                    checkpoint()
                    time.sleep(0.025)
            on_delta(part)

        try:
            return super().generate_stream(prompt, request_id, pause_after_real_content)
        finally:
            self.probe.worker_finished.set()

    def _read_native_stream(self, response, state, on_delta, control):
        self.probe.response = response
        stream = response.extensions.get("network_stream")
        if stream is not None:
            self.probe.network_socket = stream.get_extra_info("socket")

        def inspected_delta(part):
            self.probe.terminal_on_delta = state.terminal
            return on_delta(part)

        return super()._read_native_stream(response, state, inspected_delta, control)


@contextmanager
def trusted_probe_app(settings, probe):
    from app.main import create_app

    application = create_app(settings=settings)
    original = application.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with original(app):
            service = app.state.answer_service
            require(service is not None, "native_probe_answer_service_missing")
            service.generator = PausingNativeGenerator(service.generator.database, settings, probe)
            require(service.profile == service.generator.profile, "probe_profile_changed")
            yield

    application.router.lifespan_context = lifespan
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            application, host="127.0.0.1", port=port, access_log=False, log_level="critical"
        )
    )
    thread = threading.Thread(
        target=lambda: server.run(sockets=[listener]), name="lesson21-native-probe", daemon=True
    )
    thread.start()
    try:
        wait_for(lambda: server.started, "native_probe_startup_failed", 45)
        yield f"http://127.0.0.1:{port}", application
    finally:
        server.should_exit = True
        thread.join(55)
        listener.close()
        require(not thread.is_alive(), "native_probe_shutdown_incomplete")


def main(argv=None):
    parser = argparse.ArgumentParser(description="第二十一课真实原生流式验收；默认零付费预检。")
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument(
        "--phase", choices=("preflight", "baseline", "cancel", "final"), default="preflight"
    )
    parser.add_argument("--allow-paid-models", action="store_true")
    args = parser.parse_args(argv)
    verifier = None
    try:
        verifier = Verification(args.base_url, args.allow_paid_models)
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
