"""Lesson 23 real HTTP/PKCE/Linux-worker/OTLP acceptance, with durable paid gates.

Only ``answer`` (two generation calls) and ``ingest`` (one document embedding)
may spend money. Attempts are committed before POST and never automatically
reposted. ``traces``, ``ledger`` and ``final`` can be rerun against the same
receipts. No prompt, answer, draft, source content or credential is persisted.
The only mutable document is this lesson's new fictional one-chunk fixture.
"""

import argparse
import base64
import json
import re
import time
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
from zoneinfo import ZoneInfo

import httpx2
from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from app.config import Settings
from app.database import ChunkSetRow, Database, DocumentMaintenanceRow, IngestionAttemptRow
from app.embeddings.budget import embedding_cost
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.observability import validate_traceparent
from scripts.lesson23_evidence import histories
from scripts.stream_answer import AnswerStream, SSEDecoder, local_url
from scripts.verify_answer_cache_resources import Verification as CacheHelpers
from scripts.verify_answer_cache_resources import native_app
from scripts.verify_streaming_answers import VerificationError, digest, require, stamp

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson23"
REPORT = DIRECTORY / "native-verification.json"
STREAM = "/api/v1/answers/stream"
PHASES = (
    "preflight",
    "answer",
    "cache",
    "ingest",
    "background",
    "privacy",
    "traces",
    "ledger",
    "final",
)
TRACE = re.compile(r"[0-9a-f]{32}\Z")


def attributes(values):
    return {item["key"]: next(iter(item.get("value", {}).values()), None) for item in values}


def identifier(value):
    if not value:
        return ""
    try:
        return bytes.fromhex(value).hex()
    except ValueError:
        return base64.b64decode(value, validate=True).hex()


def span_rows(value):
    """Normalize Tempo JSON without retaining arbitrary backend response content."""
    result = []

    def walk(node, resource=None):
        if isinstance(node, list):
            for item in node:
                walk(item, resource)
        elif isinstance(node, dict):
            if isinstance(node.get("resource"), dict):
                resource = attributes(node["resource"].get("attributes", []))
            if "spanId" in node and "startTimeUnixNano" in node:
                result.append(
                    {
                        "trace_id": identifier(node["traceId"]),
                        "span_id": identifier(node["spanId"]),
                        "parent_span_id": identifier(node.get("parentSpanId")),
                        "name": node.get("name"),
                        "attributes": attributes(node.get("attributes", [])),
                        "resource": resource or {},
                        "duration_ms": (
                            int(node["endTimeUnixNano"]) - int(node["startTimeUnixNano"])
                        )
                        / 1e6,
                        "links": [
                            {
                                "trace_id": identifier(link["traceId"]),
                                "span_id": identifier(link["spanId"]),
                            }
                            for link in node.get("links", [])
                        ],
                    }
                )
                return
            for item in node.values():
                walk(item, resource)

    walk(value)
    return result


def poll(probe, code, seconds=90):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        value = probe()
        if value:
            return value
        time.sleep(1)
    raise VerificationError(code)


class Verification(CacheHelpers):
    def __init__(self, base, allow_paid=False, allow_fixture_mutations=False):
        self.base = local_url(base, origin_only=True)
        self.allow_paid, self.allow_fixture_mutations = allow_paid, allow_fixture_mutations
        self.settings = Settings()
        require(DIRECTORY.resolve().drive.lower() == "d:", "evidence_must_be_on_d")
        require(
            self.settings.access_mode == "oidc"
            and self.settings.observability_enabled
            and self.settings.answer_cache_enabled
            and self.settings.resource_enabled
            and self.settings.stream_draft_enabled,
            "approved_features_required",
        )
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_verification_budget_cny == Decimal("1")
            and self.settings.model_job_budget_cny == Decimal("5")
            and self.settings.generation_model == "qwen-plus-2025-12-01"
            and self.settings.embedding_model == "text-embedding-v4"
            and self.settings.embedding_dimensions == 1024,
            "approved_model_or_budget_changed",
        )
        require(
            self.settings.observability_otlp_endpoint == "http://127.0.0.1:14318",
            "gateway_required",
        )
        self.database = Database(self.settings.database_url.get_secret_value())
        self.client = httpx2.Client(
            timeout=httpx2.Timeout(180, connect=10), trust_env=False, follow_redirects=False
        )
        self.tokens = {}
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_bytes())
        prior = json.loads((ROOT / "data/lesson22/http-verification.json").read_bytes())
        self.series_id = str(UUID(prior["jobs"]["v2"]["series_id"]))
        self.body = {
            "question": "澄星资料的发布批准窗口为周几？",
            "series_ids": [self.series_id],
            "retrieval_mode": "keyword",
            "candidate_k": 5,
            "top_k": 5,
            "cache_mode": "use",
        }
        plan = 2 * generation_cost(
            INPUT_RESERVATION, self.settings.generation_max_output_tokens
        ) + embedding_cost(8192)
        require(plan <= 1_000_000, "approved_plan_exceeds_one_cny")
        self.report = (
            json.loads(REPORT.read_bytes())
            if REPORT.exists()
            else {
                "schema": "lesson23-native-observability-v1",
                "run_id": str(uuid4()),
                "started_at": stamp(),
                "phases": {},
                "failures": [],
                "jobs": {},
                "maximum_generation_calls": 2,
                "maximum_embedding_calls": 1,
                "validation_budget_micro_cny": 1_000_000,
                "planned_reservation_micro_cny": plan,
                "authentication_flow": "real-keycloak-authorization-code-s256-pkce",
                "automatic_paid_retry": False,
                "credentials_persisted": False,
                "content_persisted": False,
                "service_controls": False,
                "baseline_series_id": self.series_id,
                "old_model_rows": {row["id"]: digest(row) for row in self.ledger()},
                "protected_files_before": histories(),
            }
        )
        require(self.report["schema"] == "lesson23-native-observability-v1", "report_schema")
        require(self.report["baseline_series_id"] == self.series_id, "baseline_source_changed")
        self.jobs = self.report["jobs"]
        values = dotenv_values(ROOT / ".env")
        self.grafana_auth = (
            values.get("DOCMIND_GRAFANA_ADMIN_USERNAME"),
            values.get("DOCMIND_GRAFANA_ADMIN_PASSWORD"),
        )
        require(all(self.grafana_auth), "grafana_credentials_required")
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
            "historical_ledger_changed",
        )
        require(histories() == self.report["protected_files_before"], "historical_files_changed")
        added = [row for key, row in rows.items() if key not in self.report["old_model_rows"]]
        counts = {
            op: sum(row["operation"] == op for row in added) for op in ("generation", "embedding")
        }
        require(
            counts["generation"] <= 2
            and counts["embedding"] <= 1
            and sum(counts.values()) == len(added),
            "approved_three_call_ceiling",
        )
        amount = sum(row["amount_micro_cny"] for row in added)
        require(amount <= 1_000_000, "one_cny_budget_exceeded")
        self.report.update(
            new_model_calls=added,
            actual_retained_micro_cny=amount,
            known_usage_micro_cny=sum(
                row["amount_micro_cny"]
                for row in added
                if row["status"] == "succeeded" and row["details"].get("usage_complete", True)
            ),
            uncertain_retained_micro_cny=sum(
                row["amount_micro_cny"] for row in added if row["status"] == "uncertain"
            ),
        )
        return added

    def begin(self, name, generations=0, embeddings=0, dependencies=()):
        existing = self.report["phases"].get(name)
        if existing:
            if existing["status"] == "verified":
                return None
            # These phases only query existing receipts/backends. A failed
            # exporter/query does not grant permission to repost paid requests.
            require(
                name in {"preflight", "traces", "ledger", "final"},
                "attempted_phase_requires_manual_review",
            )
            existing.setdefault("read_only_rechecks", []).append(stamp())
            self.save()
            return existing
        for dependency in dependencies:
            require(
                self.report["phases"].get(dependency, {}).get("status") == "verified",
                "prerequisite_missing_" + dependency,
            )
        added = self.invariants()
        require(all(row["status"] == "succeeded" for row in added), "unknown_paid_outcome_stop")
        if generations or embeddings:
            require(self.allow_paid, "explicit_paid_flag_required")
            require(
                self.report["phases"].get("preflight", {}).get("status") == "verified",
                "preflight_required",
            )
            require(
                sum(row["operation"] == "generation" for row in added) + generations <= 2
                and sum(row["operation"] == "embedding" for row in added) + embeddings <= 1,
                "paid_plan_exhausted",
            )
            reserve = generations * generation_cost(
                INPUT_RESERVATION, self.settings.generation_max_output_tokens
            ) + embeddings * embedding_cost(8192)
            require(
                sum(row["amount_micro_cny"] for row in added) + reserve <= 1_000_000,
                "planned_budget_exceeded",
            )
        phase = {
            "status": "attempted",
            "started_at": stamp(),
            "maximum_generation_calls": generations,
            "maximum_embedding_calls": embeddings,
            "ledger_ids_before": [row["id"] for row in self.ledger()],
        }
        self.report["phases"][name] = phase
        self.save()  # Persisted before any paid request or fixture mutation.
        return phase

    def finish(self, phase):
        added = self.invariants()
        fresh = [row for row in added if row["id"] not in phase["ledger_ids_before"]]
        for operation, limit in (
            ("generation", phase["maximum_generation_calls"]),
            ("embedding", phase["maximum_embedding_calls"]),
        ):
            require(
                sum(row["operation"] == operation for row in fresh) <= limit, "phase_call_ceiling"
            )
        require(all(row["status"] == "succeeded" for row in fresh), "unsettled_paid_outcome")
        phase.update(
            status="verified", finished_at=stamp(), new_model_call_ids=[row["id"] for row in fresh]
        )
        self.save()

    def grafana(self, path, *, optional=False):
        response = self.client.get("http://127.0.0.1:13000" + path, auth=self.grafana_auth)
        if optional and response.status_code == 404:
            return None
        require(response.status_code == 200, "grafana_http_" + str(response.status_code))
        return response.json()

    def prom(self, expression):
        value = self.grafana(
            "/api/datasources/proxy/uid/docmind-prometheus/api/v1/query?query="
            + quote(expression, safe="")
        )
        require(value.get("status") == "success", "prometheus_query_failed")
        return value["data"]["result"]

    def total(self, name, labels=""):
        rows = self.prom("sum(" + name + labels + ")")
        return float(rows[0]["value"][1]) if rows else 0

    def metric_snapshot(self):
        return {
            name: self.total(name)
            for name in (
                "docmind_model_calls_total",
                "docmind_model_input_tokens_total",
                "docmind_model_output_tokens_total",
                "docmind_ingestion_runs_total",
                "docmind_maintenance_runs_total",
            )
        }

    def trace(self, trace_id):
        require(bool(TRACE.fullmatch(trace_id)), "invalid_trace_id")
        return poll(
            lambda: self.grafana(
                "/api/datasources/proxy/uid/docmind-tempo/api/traces/" + trace_id, optional=True
            ),
            "tempo_trace_not_exported",
        )

    def assert_private(self, raw, canary=None):
        """Inspect in memory; neither secret values nor matched text enter reports."""
        needles = [self.body["question"], "云杉观测站的档案复核日在周二"]
        if canary:
            needles.append(canary)
        for name in type(self.settings).model_fields:
            value = getattr(self.settings, name)
            getter = getattr(value, "get_secret_value", None)
            if getter:
                needles.append(getter())
        needles.extend(token[1] for token in self.tokens.values())
        needles.extend(self.grafana_auth)
        require(
            all(not value or len(value) < 8 or value not in raw for value in needles),
            "private_content_in_telemetry",
        )

    def correlated(self, response, body=None):
        request_id = str(UUID(response.headers.get("x-request-id", "")))
        trace_id = response.headers.get("x-trace-id", "")
        require(bool(TRACE.fullmatch(trace_id)), "http_trace_id_missing")
        if body and "request_id" in body:
            require(request_id == str(body["request_id"]), "http_body_request_id_mismatch")
        return {"request_id": request_id, "trace_id": trace_id, "http_status": response.status_code}

    def read_stream(self, body, phase=None, *, headers=None):
        decoder, state, events = SSEDecoder(), AnswerStream(), []
        started = time.perf_counter()
        with self.client.stream(
            "POST",
            self.base + STREAM,
            json=body,
            headers=self.headers() | {"Accept": "text/event-stream"} | (headers or {}),
        ) as response:
            require(response.status_code == 200, "stream_http_" + str(response.status_code))
            require(
                response.headers.get("content-type", "").split(";")[0] == "text/event-stream",
                "stream_content_type",
            )
            correlation = self.correlated(response)
            if phase is not None:
                phase.update(correlation=correlation, events=events)
                self.save()
            for chunk in response.iter_bytes():
                for frame in decoder.feed(chunk):
                    value = state.consume(frame)
                    require(
                        state.request_id == correlation["request_id"],
                        "sse_accepted_http_id_mismatch",
                    )
                    event = {
                        "event": frame.event,
                        "sequence": value["sequence"],
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                    }
                    if frame.event == "draft_delta":
                        event.update(chars=len(value["text"]), unverified=value["unverified"])
                    elif frame.event == "progress":
                        event["stage"] = value["stage"]
                    elif frame.event == "accepted":
                        event["draft_enabled"] = value["draft_enabled"]
                    elif frame.event == "error":
                        event["code"] = value["code"]
                    events.append(event)
                    if phase is not None:
                        self.save()
            decoder.finish()
            state.finish()
        require(state.terminal == "final", "stream_terminal_not_final")
        return state, events, correlation

    def preflight(self):
        phase = self.begin("preflight")
        if phase is None:
            return
        schema = self.request("/openapi.json", role=None).json()
        require(schema["info"]["version"] == "0.23.0", "deployed_lesson23_required")
        phase["ready"] = self.request("/ready", role=None).json()
        require(phase["ready"].get("observability") == "ready", "observability_not_ready")
        with self.database.engine.connect() as connection:
            require(
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0014_observability_context",
                "schema14_required",
            )
        for role in ("reader", "editor", "admin"):
            context = self.request("/api/v1/access/context", role=role).json()
            require(
                context["principal_id"] == self.bindings["users"][role]["principal_id"],
                "real_pkce_identity_mismatch",
            )
        lifecycle = self.request("/api/v1/document-series/" + self.series_id + "/lifecycle").json()
        require(
            not lifecycle["deleted"] and lifecycle["generation"] == 2,
            "lesson22_restored_source_required",
        )
        dashboard = self.grafana("/api/dashboards/uid/docmind-overview")["dashboard"]
        phase["dashboard"] = {"uid": dashboard["uid"], "panel_count": len(dashboard["panels"])}
        require(len(dashboard["panels"]) == 17, "seventeen_dashboard_panels_required")
        phase["metrics_before"] = self.metric_snapshot()
        phase["paid_call_plan"] = {
            "answer_generation": 1,
            "support_verification": 1,
            "new_document_embedding": 1,
            "query_embedding": 0,
        }
        self.finish(phase)

    def answer(self):
        phase = self.begin("answer", generations=2, dependencies=("preflight",))
        if phase is None:
            return
        phase["request_body_sha256"] = digest(self.body)
        phase["metrics_before"] = self.metric_snapshot()
        self.save()
        state, events, correlation = self.read_stream(self.body, phase)
        result = state.result
        phase["received_result"] = {
            "request_id": str(result.request_id),
            "status": result.status,
            "answer_sha256": sha256(result.answer.encode()).hexdigest(),
            "claim_count": len(result.claims),
            "citation_count": len(result.citations),
            "support_check_present": bool(result.support_check),
            "cache": result.cache.model_dump(mode="json") if result.cache else None,
        }
        self.save()
        phase["result"] = self.assert_answer(result, "周五", "miss")
        rows = poll(
            lambda: self.delivered_rows(
                str(result.request_id), str(result.generation.model_call_id)
            ),
            "answer_receipts_not_settled",
        )
        require(
            len(rows) == 2 and all(row["details"].get("usage_complete") for row in rows),
            "two_complete_native_generation_receipts_required",
        )
        require(
            state.draft_enabled and any(event["event"] == "draft_delta" for event in events),
            "native_unverified_draft_missing",
        )
        phase["quotes_checked"] = self.verify_quotes(result)
        phase["source_readback_path"] = next(
            location.source_url
            for claim in result.claims
            for anchor in claim.anchors
            for location in anchor.locations
        )
        phase["model_call_ids"] = [row["id"] for row in rows]
        phase["correlation"] = correlation
        phase["paid_response_verified_at"] = stamp()
        self.save()
        expected = phase["metrics_before"]["docmind_model_calls_total"] + 2
        poll(
            lambda: self.total("docmind_model_calls_total") == expected,
            "cold_two_actual_provider_sends_not_exported",
        )
        phase["provider_send_metric_delta"] = 2
        self.finish(phase)

    def cache(self):
        phase = self.begin("cache", dependencies=("answer",))
        if phase is None:
            return
        phase["metrics_before"] = self.metric_snapshot()
        # Actual global Redis model leases make a miss fail before provider send.
        with native_app(self.settings) as (_, application), self.full_model_capacity(application):
            state, events, correlation = self.read_stream(self.body, phase)
        phase["result"] = self.assert_answer(state.result, "周五", "hit")
        require(
            not any(event["event"] == "draft_delta" for event in events),
            "cache_hit_generated_draft",
        )
        require(
            str(state.result.cache.provenance.origin_request_id)
            == self.report["phases"]["answer"]["result"]["request_id"],
            "cache_origin_mismatch",
        )
        phase["correlation"] = correlation
        phase["zero_fee_enforced_by_global_model_leases"] = True
        time.sleep(max(8, self.settings.observability_metric_interval_seconds + 3))
        require(
            self.total("docmind_model_calls_total")
            == phase["metrics_before"]["docmind_model_calls_total"],
            "cache_hit_increased_provider_send_metric",
        )
        phase["provider_send_metric_delta"] = 0
        self.finish(phase)

    def ingest(self):
        phase = self.begin("ingest", embeddings=1, dependencies=("cache",))
        if phase is None:
            return
        raw = (
            "# 第二十三课虚构观测资料\n\n此资料完全虚构，仅供分布式追踪验收。"
            "云杉观测站的档案复核日在周二。管理员保留原文、修订及引用。\n"
        ).encode()
        require(len(raw.decode()) < 256, "fixture_exceeds_single_chunk")
        filename = "lesson23-native-observability-fictional.md"
        fixture_path = DIRECTORY / filename
        require(not fixture_path.exists(), "existing_ingest_fixture_requires_review")
        fixture_path.write_bytes(raw)
        idem = '"' + str(uuid5(NAMESPACE_URL, "docmind/lesson23/native/observability")) + '"'
        phase.update(filename=filename, source_sha256=sha256(raw).hexdigest(), idempotency_key=idem)
        self.save()
        target = (
            "/api/v1/ingestion-jobs?knowledge_base_id="
            + self.bindings["knowledge_bases"]["general"]
            + "&max_chars=256&overlap_chars=16&include_heading=false"
        )
        response = self.request(
            target,
            role="editor",
            raw=(filename, raw),
            expected=(200, 202),
            headers={"Idempotency-Key": idem},
        )
        job = response.json()
        phase["correlation"] = self.correlated(response)
        self.jobs["fixture"] = job
        self.save()

        def terminal():
            value = self.request("/api/v1/ingestion-jobs/" + job["id"], role="editor").json()
            require(value["status"] not in {"failed", "needs_review"}, "native_ingestion_failed")
            return value if value["status"] == "succeeded" else None

        job = poll(terminal, "linux_ingestion_timeout", 180)
        self.jobs["fixture"] = job
        with self.database.sessions() as session:
            chunk_set = session.get(ChunkSetRow, UUID(job["chunk_set_id"]))
            require(chunk_set.chunk_count == 1, "exactly_one_embedding_chunk_required")
            attempt = session.get(IngestionAttemptRow, (UUID(job["id"]), 1))
            require(
                attempt.status == "succeeded" and validate_traceparent(attempt.telemetry_parent),
                "durable_ingestion_traceparent_missing",
            )
            phase["telemetry_parent"] = attempt.telemetry_parent
            require(
                attempt.telemetry_parent.split("-")[1] == phase["correlation"]["trace_id"],
                "ingestion_trace_context_changed",
            )
        rows = self.ledger(job["id"])
        require(
            len(rows) == 1
            and rows[0]["operation"] == "embedding"
            and rows[0]["status"] == "succeeded"
            and rows[0]["reserved_tokens"] <= 8192,
            "one_native_document_embedding_required",
        )
        phase["job_id"], phase["model_call_ids"] = job["id"], [rows[0]["id"]]
        self.save()
        self.finish(phase)

    def background(self):
        require(self.allow_fixture_mutations, "explicit_own_fixture_mutation_flag_required")
        phase = self.begin("background", dependencies=("ingest",))
        if phase is None:
            return
        path = "/api/v1/document-series/" + self.jobs["fixture"]["series_id"]
        before = self.request(path + "/lifecycle").json()
        require(not before["deleted"] and before["generation"] == 0, "new_fixture_lifecycle_drift")
        phase["delete_attempted_at"] = stamp()
        self.save()
        deleted = self.request(
            path + "/lifecycle", method="DELETE", role="admin", body={"expected_generation": 0}
        )
        phase["delete_correlation"] = self.correlated(deleted)
        deleted = deleted.json()
        require(deleted["generation"] == 1 and deleted["deleted"], "fixture_delete_failed")
        phase["tasks"] = {}
        for kind in ("cleanup", "restore"):
            phase[kind + "_attempted_at"] = stamp()
            self.save()
            response = self.request(
                path + "/maintenance",
                role="admin",
                expected=202,
                body={"kind": kind, "expected_generation": 1},
            )
            task = response.json()
            proof = {"id": task["id"], "correlation": self.correlated(response)}
            phase["tasks"][kind] = proof
            self.save()

            def terminal():
                value = self.request(path + "/maintenance/" + task["id"], role="admin").json()
                require(
                    value["status"] not in {"failed", "needs_review", "superseded"},
                    "fixture_maintenance_failed",
                )
                return value if value["status"] == "succeeded" else None

            completed = poll(terminal, "maintenance_timeout", 180)
            proof["status"] = completed["status"]
            with self.database.sessions() as session:
                row = session.get(DocumentMaintenanceRow, UUID(task["id"]))
                require(
                    validate_traceparent(row.telemetry_parent),
                    "durable_maintenance_traceparent_missing",
                )
                proof["telemetry_parent"] = row.telemetry_parent
                proof["producer_trace_id"] = row.telemetry_parent.split("-")[1]
        restored = self.request(path + "/lifecycle").json()
        require(not restored["deleted"] and restored["generation"] == 2, "fixture_restore_failed")
        phase["restored_generation"] = restored["generation"]
        self.finish(phase)

    def privacy(self):
        phase = self.begin("privacy", dependencies=("background",))
        if phase is None:
            return
        # Synthetic content canaries are never source/user data or credentials.
        canary = "SYNTHETIC_OBSERVABILITY_CANARY_" + self.report["run_id"].replace("-", "")
        inbound_trace, inbound_span = uuid4().hex, uuid4().hex[:16]
        headers = {
            "traceparent": f"00-{inbound_trace}-{inbound_span}-01",
            "tracestate": "synthetic=" + canary,
            "baggage": "synthetic=" + canary,
            "X-Request-ID": canary,
        }
        phase["canary_sha256"] = sha256(canary.encode()).hexdigest()
        phase["probes"] = []
        with native_app(self.settings) as (_, application), self.full_model_capacity(application):
            state, _, correlation = self.read_stream(
                self.body | {"question": canary}, headers=headers
            )
            require(
                state.result.status == "insufficient_evidence"
                and state.result.generation is None
                and state.result.verification is None,
                "canary_called_model",
            )
            phase["probes"].append(correlation)
            response = self.request(
                "/" + canary + "?raw_query=" + canary, role=None, expected=404, headers=headers
            )
            phase["probes"].append(self.correlated(response))
            source_path = self.report["phases"]["answer"]["source_readback_path"]
            response = self.request(
                source_path + ("&" if "?" in source_path else "?") + "private_query=" + canary,
                headers=headers,
            )
            phase["probes"].append(self.correlated(response))
            response = self.request(
                "/api/v1/access/context?raw_query=" + canary,
                role=None,
                expected=401,
                headers=headers | {"Authorization": "Bearer " + canary},
            )
            phase["probes"].append(self.correlated(response))
        for probe in phase["probes"]:
            require(
                probe["trace_id"] != inbound_trace and probe["request_id"] != canary,
                "client_carrier_was_trusted",
            )
            trace = self.trace(probe["trace_id"])
            self.assert_private(json.dumps(trace), canary)
        self.save()
        files, records = [], 0
        for folder in (ROOT / "data/observability/logs", ROOT / "data/worker/observability/logs"):
            require(folder.resolve().drive.lower() == "d:", "log_path_not_on_d")
            found = list(folder.glob("*.ndjson*"))
            require(found, "native_ndjson_logs_missing")
            for path in found:
                raw = path.read_text("utf-8")
                self.assert_private(raw, canary)
                for line in raw.splitlines():
                    json.loads(line)
                    records += 1
                files.append(
                    {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size}
                )
        metrics = self.prom('{__name__=~"docmind_.*"}')
        self.assert_private(json.dumps(metrics), canary)
        forbidden = {
            "request_id",
            "trace_id",
            "job_id",
            "model_call_id",
            "principal_id",
            "user_id",
            "organization_id",
            "knowledge_base_id",
            "document_id",
            "principal_ref",
            "organization_ref",
            "knowledge_base_ref",
        }
        require(
            all(not forbidden.intersection(row["metric"]) for row in metrics),
            "high_cardinality_metric_labels",
        )
        phase.update(
            inbound_context_ignored=True,
            tempo_canary_absent=True,
            logs_canary_absent=True,
            prometheus_canary_absent=True,
            metric_identifier_labels_absent=True,
            ndjson_files=files,
            ndjson_records_checked=records,
        )
        self.finish(phase)

    def traces(self):
        # This phase queries only. An export/query delay never repeats paid work.
        phase = self.begin("traces", dependencies=("privacy",))
        if phase is None:
            return
        proofs = {}
        for name in ("answer", "cache", "ingest"):
            source = self.report["phases"][name]
            raw_trace = self.trace(source["correlation"]["trace_id"])
            self.assert_private(json.dumps(raw_trace))
            rows = span_rows(raw_trace)
            require(rows, "empty_native_trace")
            require(
                all(row["resource"].get("service.version") == "0.23.0" for row in rows),
                "trace_service_version",
            )
            by_id = {row["span_id"]: row for row in rows}
            roots = [row for row in rows if not row["parent_span_id"]]
            require(
                len(roots) == 1 and roots[0]["attributes"].get("operation") == "http.request",
                "server_owned_http_root_required",
            )
            for row in rows:
                require(
                    not row["parent_span_id"] or row["parent_span_id"] in by_id,
                    "trace_parent_missing",
                )
                require(
                    row["attributes"].get("operation") == row["name"],
                    "collector_safe_span_name_mismatch",
                )
                require(
                    str(UUID(row["resource"]["service.instance.id"])),
                    "process_instance_uuid_missing",
                )
            model = [
                row
                for row in rows
                if row["attributes"].get("operation") in {"generation", "verify", "embedding"}
            ]
            if name == "cache":
                require(
                    not model and not self.ledger(source["result"]["request_id"]),
                    "cache_trace_or_ledger_called_model",
                )
            else:
                ledger = {
                    row["id"]: row for row in self.ledger() if row["id"] in source["model_call_ids"]
                }
                require(len(model) == len(ledger), "model_span_receipt_count")
                for row in ledger.values():
                    reference = row["details"].get("observability", {})
                    require(
                        reference.get("trace_id") == source["correlation"]["trace_id"],
                        "model_ledger_trace_mismatch",
                    )
                    span = by_id.get(reference.get("span_id"))
                    require(span in model, "ledger_does_not_reference_actual_model_span")
                    require(
                        span["attributes"].get("model_alias") == row["model"],
                        "model_span_alias_does_not_match_receipt",
                    )
                    if row["operation"] == "generation":
                        require(
                            span["attributes"].get("template_version")
                            == row["details"]["prompt_version"],
                            "model_span_template_does_not_match_actual_profile",
                        )
            if name == "ingest":
                operations = {row["attributes"].get("operation") for row in rows}
                require(
                    {
                        "http.request",
                        "ingestion.dispatch",
                        "ingestion.execute",
                        "ingestion.stage",
                        "embedding",
                    }
                    <= operations,
                    "distributed_ingestion_operations_missing",
                )
                services = {row["resource"].get("service.name") for row in rows}
                require(
                    {"docmind-api", "docmind-ingestion-worker", "docmind-ingestion-dispatcher"}
                    <= services,
                    "distributed_native_processes_missing",
                )
                require(
                    len({row["resource"].get("service.instance.id") for row in rows}) >= 3,
                    "distributed_process_instances_not_distinct",
                )
                require(
                    any(
                        row["attributes"].get("operation") == "ingestion.dispatch"
                        and row["attributes"].get("outcome") == "dispatched"
                        for row in rows
                    ),
                    "actual_dispatch_success_missing",
                )
                producer = source["telemetry_parent"].split("-")[2]
                require(producer in by_id, "persisted_producer_span_missing")
                require(
                    all(
                        row["parent_span_id"] == producer
                        for row in rows
                        if row["attributes"].get("operation")
                        in {"ingestion.dispatch", "ingestion.execute"}
                    ),
                    "durable_parent_relationship_mismatch",
                )
                require(
                    any(row["attributes"].get("principal_ref") for row in model),
                    "verified_worker_actor_pseudonym_missing",
                )
            proofs[name] = {
                "trace_id": source["correlation"]["trace_id"],
                "span_count": len(rows),
                "model_span_count": len(model),
                "spans": rows,
            }
        for kind, task in self.report["phases"]["background"]["tasks"].items():
            # DELETE automatically enqueues cleanup. A subsequent explicit
            # cleanup POST may return that same queued/running task; its original
            # durable producer, rather than the duplicate POST, owns ancestry.
            producer_trace_id = task["telemetry_parent"].split("-")[1]
            task["producer_trace_id"] = producer_trace_id
            rows = span_rows(self.trace(producer_trace_id))
            require(
                {"http.request", "maintenance.execute"}
                <= {row["attributes"].get("operation") for row in rows},
                "maintenance_distributed_trace_missing",
            )
            producer = task["telemetry_parent"].split("-")[2]
            require(
                any(row["span_id"] == producer for row in rows), "maintenance_producer_span_missing"
            )
            require(
                all(
                    row["parent_span_id"] == producer
                    for row in rows
                    if row["attributes"].get("operation") == "maintenance.execute"
                ),
                "maintenance_durable_parent_mismatch",
            )
            proofs[kind] = {
                "trace_id": producer_trace_id,
                "enqueue_response_trace_id": task["correlation"]["trace_id"],
                "returned_existing_task": producer_trace_id != task["correlation"]["trace_id"],
                "spans": rows,
            }
        expected_calls = (
            self.report["phases"]["preflight"]["metrics_before"]["docmind_model_calls_total"] + 3
        )
        poll(
            lambda: self.total("docmind_model_calls_total") == expected_calls,
            "actual_provider_send_metric_not_three",
        )
        calls = self.invariants()
        tokens_input = sum(
            row["details"]["input_tokens"]
            if row["operation"] == "generation"
            else row["reported_tokens"]
            for row in calls
        )
        tokens_output = sum(row["details"].get("output_tokens", 0) for row in calls)
        original = self.report["phases"]["preflight"]["metrics_before"]
        poll(
            lambda: (
                self.total("docmind_model_input_tokens_total")
                == original["docmind_model_input_tokens_total"] + tokens_input
                and self.total("docmind_model_output_tokens_total")
                == original["docmind_model_output_tokens_total"] + tokens_output
            ),
            "known_token_counters_do_not_match_terminal_usage",
        )
        phase.update(
            proofs=proofs,
            metrics_after=self.metric_snapshot(),
            actual_provider_send_delta=3,
            cache_model_spans=0,
            cache_model_ledger_rows=0,
            terminal_known_input_tokens=tokens_input,
            terminal_known_output_tokens=tokens_output,
        )
        self.finish(phase)

    def ledger(self, request_id=None):
        # Keep inherited stable historical-row encoding and receipt query.
        return super().ledger(request_id)

    def ledger_phase(self):
        phase = self.begin("ledger", dependencies=("traces",))
        if phase is None:
            return
        require(
            self.settings.observability_ledger_database_url is not None, "view_only_url_required"
        )
        engine = create_engine(self.settings.observability_ledger_database_url.get_secret_value())
        month = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m")
        try:
            with engine.connect() as connection:
                rows = list(
                    connection.execute(
                        text(
                            "SELECT operation,status,calls,amount_micro_cny,reported_tokens "
                            "FROM public.observability_model_usage WHERE budget_month=:month"
                        ),
                        {"month": month},
                    ).mappings()
                )
                require(
                    connection.scalar(text("SHOW default_transaction_read_only")) == "on",
                    "observer_not_default_read_only",
                )
            denied = False
            try:
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM public.model_calls LIMIT 1"))
            except DBAPIError as error:
                denied = getattr(error.orig, "sqlstate", None) == "42501"
            require(denied, "observer_can_read_private_model_rows")
        finally:
            engine.dispose()
        expected = sum(
            int(row["amount_micro_cny"])
            for row in rows
            if row["status"] in {"reserved", "succeeded", "uncertain"}
        )
        expr = '{service_name="docmind-ledger-exporter"}'
        poll(
            lambda: self.total("docmind_ledger_cost_micro_cny", expr) == expected,
            "ledger_gauge_does_not_match_pg",
            90,
        )
        require(
            self.total("docmind_ledger_snapshot_success", expr) == 1,
            "ledger_snapshot_not_successful",
        )
        series = self.prom("docmind_ledger_cost_micro_cny")
        require(
            all(row["metric"].get("service_name") == "docmind-ledger-exporter" for row in series),
            "duplicate_api_financial_gauge",
        )
        phase.update(
            budget_month=month,
            timezone="Asia/Shanghai",
            view_rows=[
                {
                    key: int(value) if isinstance(value, Decimal) else value
                    for key, value in row.items()
                }
                for row in rows
            ],
            postgres_total_micro_cny=expected,
            prometheus_total_micro_cny=expected,
            private_model_calls_select_denied=True,
            default_transaction_read_only=True,
            financial_writes_performed=False,
            dedicated_exporter_only=True,
        )
        self.finish(phase)

    def final(self):
        phase = self.begin("final", dependencies=PHASES[:-1])
        if phase is None:
            return
        rows = self.invariants()
        require(
            len(rows) == 3 and all(row["status"] == "succeeded" for row in rows),
            "exact_three_native_calls_required",
        )
        lifecycle = self.request("/api/v1/document-series/" + self.series_id + "/lifecycle").json()
        require(
            not lifecycle["deleted"] and lifecycle["generation"] == 2,
            "old_lesson22_lifecycle_changed",
        )
        phase.update(
            historical_files_unchanged=True,
            historical_model_rows_unchanged=True,
            original_lesson22_source_untouched=True,
            native_provider_calls=3,
            real_export_outage="not_run_shared_services_not_stopped",
            cancelled_unknown_fee_case="covered_by_controlled_tests_not_extra_paid_native_call",
            exactly_once_cloud_execution_claimed=False,
            performance_claim=False,
        )
        self.finish(phase)
        self.report["status"] = "verified"
        self.save()


def main(argv=None):
    parser = argparse.ArgumentParser(description="第二十三课原生可观测性验收；默认只做零费用预检。")
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--phase", choices=PHASES, default="preflight")
    parser.add_argument("--allow-paid-models", action="store_true")
    parser.add_argument("--allow-own-fixture-mutations", action="store_true")
    args = parser.parse_args(argv)
    verifier = None
    try:
        verifier = Verification(
            args.base_url, args.allow_paid_models, args.allow_own_fixture_mutations
        )
        getattr(verifier, "ledger_phase" if args.phase == "ledger" else args.phase)()
        print(json.dumps({"phase": args.phase, "status": "verified"}), flush=True)
        return 0
    except Exception as error:
        code = str(error) if isinstance(error, VerificationError) else "native_verification_failed"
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
