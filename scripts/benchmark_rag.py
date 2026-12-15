"""Lesson 24 native bounded diagnostic. Never replay an attempted load phase.

Plan/preflight/ledger/traces are free of provider requests. Paid phases require
an explicit flag; hot phases require a separate load flag and a real Redis
reader-model lease. This tool never starts a service or mutates a document.
"""

import argparse
import asyncio
import json
import os
import platform
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import httpx2
from dotenv import dotenv_values
from sqlalchemy import text

from app.access.context import AccessContext
from app.benchmark import LoadPlan, RequestSpec, run_load, summarize
from app.config import Settings
from app.database import Database
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.resources.redis_control import ResourceController
from scripts.lesson23_evidence import histories as older_histories
from scripts.stream_answer import local_url
from scripts.verify_observability import Verification as ObservabilityHelpers
from scripts.verify_observability import span_rows
from scripts.verify_streaming_answers import VerificationError, digest, require, stamp

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson24"
REPORT = DIRECTORY / "native-verification.json"
PAID = {"prime": 2, "cold_sse": 2, "cold_concurrent": 4}
HOT = ("hot_c1", "hot_c2", "hot_c4")
PHASES = ("preflight", "prime", *HOT, "cold_sse", "cold_concurrent", "ledger", "traces")
SAFE_ROW_FIELDS = (
    "id",
    "job_id",
    "model",
    "operation",
    "status",
    "amount_micro_cny",
    "reserved_tokens",
    "reported_tokens",
    "profile_sha256",
    "budget_month",
    "created_at",
)


def protected_files():
    result = older_histories()
    for path in sorted((ROOT / "data/lesson23").rglob("*")):
        if path.is_file() and not path.name.startswith("app-runtime"):
            result[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return result


def atomic_json(path, value):
    allowed = (ROOT / "data").resolve()
    resolved = path.resolve()
    require(allowed.drive.lower() == "d:" and resolved.is_relative_to(allowed), "data_path_on_d")
    path.parent.mkdir(parents=True, exist_ok=True)
    require(path.resolve().is_relative_to(allowed), "linked_data_path")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def plan_document(settings=None):
    per_call = (
        generation_cost(INPUT_RESERVATION, settings.generation_max_output_tokens)
        if settings
        else 106496
    )
    return {
        "schema": "lesson24-native-plan-v1",
        "created_at": stamp(),
        "automatic_paid_retry": False,
        "provider_requests_sent": 0,
        "maximum_generation_calls": 8,
        "maximum_embedding_calls": 0,
        "maximum_rerank_calls": 0,
        "planned_reservation_micro_cny": 8 * per_call,
        "validation_budget_micro_cny": 1000000,
        "monthly_budget_cny": 50,
        "job_budget_applies_to_this_verification": False,
        "request_plan": [
            {
                "phase": "prime",
                "requests": 1,
                "concurrency": 1,
                "principal": "reader",
                "endpoint": "/api/v1/answers",
                "cache_mode": "use",
                "generation_ceiling": 2,
            },
            *[
                {
                    "phase": phase,
                    "requests": 8,
                    "concurrency": concurrency,
                    "principal": "reader",
                    "endpoint": "/api/v1/answers/stream",
                    "cache_mode": "use",
                    "generation_ceiling": 0,
                    "miss_fence": "real_reader_model_lease",
                }
                for phase, concurrency in zip(HOT, (1, 2, 4), strict=True)
            ],
            {
                "phase": "cold_sse",
                "requests": 1,
                "concurrency": 1,
                "principal": "reader",
                "endpoint": "/api/v1/answers/stream",
                "cache_mode": "bypass",
                "generation_ceiling": 2,
            },
            {
                "phase": "cold_concurrent",
                "requests": 2,
                "concurrency": 2,
                "principals": ["reader", "admin"],
                "endpoint": "/api/v1/answers/stream",
                "cache_mode": "bypass",
                "generation_ceiling": 4,
                "single_principal_concurrency_claim": False,
            },
        ],
        "reader_maximum_requests": 27,
        "admin_maximum_requests": 1,
        "rate_policy": "read remaining credit; stop before insufficient budget; no limit change",
        "source_policy": "reuse restored lesson22 v2 series referenced by lesson23 proof",
        "corpus_policy": "same fixed fictional question within run; keyword; no rewrite/rerank",
        "measurement_limit": "bounded closed-loop small diagnostic; no production capacity claim",
        "phase_order": [
            "preflight",
            "prime",
            *HOT,
            "cold_sse",
            "cold_concurrent",
            "ledger",
            "traces",
        ],
        "recovery": "attempted paid/load phases never repost; ledger/traces reuse receipts",
    }


def host_snapshot():
    result = {
        "platform": platform.system(),
        "release": platform.release(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    if os.name == "nt":
        # No command lines, environment values, paths or user names are collected.
        command = (
            "$p=Get-Process; $o=Get-CimInstance Win32_OperatingSystem; "
            "[pscustomobject]@{process_count=$p.Count; "
            "free_memory_kib=$o.FreePhysicalMemory; total_memory_kib=$o.TotalVisibleMemorySize; "
            "python_process_count=@($p|Where-Object {$_.ProcessName -match '^python'}).Count; "
            "aggregate_working_set_bytes=($p|Measure-Object WorkingSet64 -Sum).Sum; "
            "aggregate_cpu_seconds=($p|Measure-Object CPU -Sum).Sum}|ConvertTo-Json -Compress"
        )
        try:
            value = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            result["shared_host_observation"] = json.loads(value.stdout)
        except (subprocess.SubprocessError, ValueError):
            result["shared_host_observation_unavailable"] = True
    result["other_projects_modified"] = False
    result["process_counters_are_cumulative_not_cpu_utilization"] = True
    return result


class NativeBenchmark(ObservabilityHelpers):
    """Borrow stable read-only helpers; never invoke historical constructors/save."""

    def __init__(self, base, *, allow_paid=False, allow_load=False):
        self.base = local_url(base, origin_only=True)
        self.allow_paid, self.allow_load = allow_paid, allow_load
        self.settings = Settings()
        require(
            self.settings.access_mode == "oidc"
            and self.settings.resource_enabled
            and self.settings.answer_cache_enabled
            and self.settings.observability_enabled
            and self.settings.stream_draft_enabled,
            "approved_native_features_required",
        )
        require(
            self.settings.model_monthly_budget_cny == Decimal("50")
            and self.settings.model_verification_budget_cny == Decimal("1")
            and self.settings.generation_model == "qwen-plus-2025-12-01"
            and self.settings.embedding_model == "text-embedding-v4"
            and self.settings.embedding_dimensions == 1024,
            "approved_model_budget_required",
        )
        require(
            plan_document(self.settings)["planned_reservation_micro_cny"] == 851968,
            "approved_reservation_changed",
        )
        self.database = Database(self.settings.database_url.get_secret_value())
        self.client = httpx2.Client(
            timeout=httpx2.Timeout(180, connect=10), trust_env=False, follow_redirects=False
        )
        self.tokens = {}
        self.bindings = json.loads((ROOT / "data/lesson17/demo-bindings.json").read_bytes())
        old_path = ROOT / "data/lesson23/native-verification.json"
        old = json.loads(old_path.read_bytes())
        require(old.get("status") == "verified", "lesson23_verified_proof_required")
        self.series_id = str(UUID(old["baseline_series_id"]))
        values = dotenv_values(ROOT / ".env", interpolate=False)
        self.grafana_auth = (
            values.get("DOCMIND_GRAFANA_ADMIN_USERNAME"),
            values.get("DOCMIND_GRAFANA_ADMIN_PASSWORD"),
        )
        require(all(self.grafana_auth), "grafana_credentials_required")
        if REPORT.exists():
            self.report = json.loads(REPORT.read_bytes())
            require(self.report["schema"] == "lesson24-native-benchmark-v1", "report_schema")
            require(self.report["base_url"] == self.base, "benchmark_origin_changed")
            require(self.report["series_id"] == self.series_id, "benchmark_source_changed")
        else:
            self.report = {
                "schema": "lesson24-native-benchmark-v1",
                "run_id": str(uuid4()),
                "started_at": stamp(),
                "base_url": self.base,
                "series_id": self.series_id,
                "plan": plan_document(self.settings),
                "phases": {},
                "failures": [],
                "old_model_rows": {row["id"]: digest(row) for row in self.ledger()},
                "protected_files_before": protected_files(),
                "old23_proof": {
                    "run_id": old["run_id"],
                    "sha256": sha256(old_path.read_bytes()).hexdigest(),
                },
                "old23_warm_trace": {
                    "trace_id": old["phases"]["traces"]["proofs"]["cache"]["trace_id"],
                    "durations_ms": {
                        row["name"]: row["duration_ms"]
                        for row in old["phases"]["traces"]["proofs"]["cache"]["spans"]
                        if row["name"] in {"http.request", "answer.execute", "answer_cache.access"}
                    },
                    "sample_count": 1,
                    "is_percentile": False,
                },
                "credentials_persisted": False,
                "content_persisted": False,
                "service_controls": False,
                "automatic_paid_retry": False,
            }
        self.run_dir = DIRECTORY / ("benchmark-" + str(UUID(self.report["run_id"])))
        self.body = {
            "question": "澄星资料的发布批准窗口为周几？（第二十四课诊断 "
            + self.report["run_id"]
            + "）",
            "series_ids": [self.series_id],
            "retrieval_mode": "keyword",
            "candidate_k": 5,
            "top_k": 5,
            "cache_mode": "use",
        }
        self.report["request_body_sha256"] = digest(self.body)
        self.report["model_profile"] = {
            "generation_model": self.settings.generation_model,
            "embedding_model": self.settings.embedding_model,
            "generation_max_output_tokens": self.settings.generation_max_output_tokens,
            "input_reservation_tokens": INPUT_RESERVATION,
            "single_rpc_reservation_micro_cny": generation_cost(
                INPUT_RESERVATION, self.settings.generation_max_output_tokens
            ),
            "answer_cache_ttl_seconds": self.settings.answer_cache_ttl_seconds,
            "stream_draft_enabled": self.settings.stream_draft_enabled,
            "provider_counter_scope": "whole service; other traffic can contribute",
            "actual_cost_source": "new PostgreSQL model_calls rows; no cache provenance billing",
        }
        self.save()

    def save(self):
        self.report["updated_at"] = stamp()
        atomic_json(REPORT, self.report)

    def close(self):
        self.client.close()
        self.database.close()

    def invariants(self):
        rows = self.ledger()
        mapping = {row["id"]: digest(row) for row in rows}
        require(
            all(mapping.get(key) == value for key, value in self.report["old_model_rows"].items()),
            "historical_ledger_changed",
        )
        require(
            protected_files() == self.report["protected_files_before"], "historical_files_changed"
        )
        added = [row for row in rows if row["id"] not in self.report["old_model_rows"]]
        require(
            len(added) <= 8 and all(row["operation"] == "generation" for row in added),
            "eight_generation_zero_embedding_ceiling",
        )
        amount = sum(row["amount_micro_cny"] for row in added)
        require(amount <= 1000000, "one_cny_verification_ceiling")
        self.report.update(
            new_model_calls=[
                {key: row[key] for key in SAFE_ROW_FIELDS}
                | {"usage_complete": bool(row["details"].get("usage_complete"))}
                for row in added
            ],
            actual_retained_micro_cny=amount,
            known_usage_micro_cny=sum(
                row["amount_micro_cny"]
                for row in added
                if row["status"] == "succeeded" and row["details"].get("usage_complete")
            ),
            uncertain_retained_micro_cny=sum(
                row["amount_micro_cny"] for row in added if row["status"] == "uncertain"
            ),
        )
        return added

    def scope(self, role):
        actor = self.report["phases"]["preflight"]["actors"][role]
        return AccessContext(
            principal_id=UUID(actor["principal_id"]), organization_id=UUID(actor["organization_id"])
        )

    def rate_snapshot(self, role):
        controller = ResourceController(self.settings)
        try:
            client = controller._redis()
            seconds, micros = client.time()
            now = seconds * 1000 + micros // 1000
            period = self.settings.resource_request_rate_period_seconds * 1000
            keys = controller._keys(self.scope(role), "request")[:3]
            result = {}
            for dimension, key in zip(("global", "organization", "principal"), keys, strict=True):
                limit = getattr(self.settings, "resource_request_" + dimension + "_burst")
                # Use the existing least-privilege control ACL; HGETALL is
                # intentionally unavailable. These two reads remain observational.
                stored_credit, stored_ts = client.hget(key, "credit"), client.hget(key, "ts")
                credit = int(stored_credit) if stored_credit is not None else limit * period
                prior = int(stored_ts) if stored_ts is not None else now
                available = min(limit * period, credit + max(0, min(now - prior, period)) * limit)
                result[dimension] = {
                    "remaining_requests_floor": available // period,
                    "burst": limit,
                }
            return {
                "observed_at": stamp(),
                "not_atomic_admission_guarantee": True,
                "dimensions": result,
            }
        finally:
            controller.close()

    def code_identity(self):
        paths = [
            Path(__file__),
            ROOT / "app/benchmark/load.py",
            ROOT / "app/config.py",
            ROOT / "app/database.py",
            ROOT / "app/resources/redis_control.py",
        ]
        return {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in paths
        }

    def preflight(self):
        previous = self.report["phases"].get("preflight")
        if previous and previous["status"] == "verified":
            return
        phase = {"status": "attempted", "started_at": stamp(), "actors": {}}
        self.report["phases"]["preflight"] = phase
        self.save()
        added = self.invariants()
        require(not added, "preflight_requires_zero_new_model_rows")
        schema = self.request("/openapi.json", role=None).json()
        require(schema["info"]["version"] == "0.23.0", "approved_running_api_version_required")
        ready = self.request("/ready", role=None).json()
        require(
            ready.get("observability") == "ready"
            and ready.get("resource_control") == "ok"
            and ready.get("answer_cache") == "ok",
            "native_dependencies_not_ready",
        )
        for role in ("reader", "admin"):
            actor = self.request("/api/v1/access/context", role=role).json()
            require(
                actor["principal_id"] == self.bindings["users"][role]["principal_id"],
                "real_pkce_actor_mismatch",
            )
            phase["actors"][role] = {key: actor[key] for key in ("principal_id", "organization_id")}
        require(
            phase["actors"]["reader"]["principal_id"] != phase["actors"]["admin"]["principal_id"],
            "two_distinct_principals_required",
        )
        lifecycle = self.request("/api/v1/document-series/" + self.series_id + "/lifecycle").json()
        require(
            not lifecycle["deleted"] and lifecycle["generation"] == 2, "restored_source_required"
        )
        phase["source"] = {
            "series_id": self.series_id,
            "generation": lifecycle["generation"],
            "deleted": lifecycle["deleted"],
        }
        controls = {
            name: getattr(self.settings, name)
            for name in type(self.settings).model_fields
            if name.startswith("resource_")
            and isinstance(getattr(self.settings, name), (int, float, bool))
        }
        require(
            controls["resource_local_max_requests"] == 8
            and controls["resource_request_principal_capacity"] == 4
            and controls["resource_request_organization_capacity"] == 8
            and controls["resource_request_global_capacity"] == 16
            and controls["resource_model_principal_capacity"] == 1
            and controls["resource_model_global_capacity"] == 2,
            "approved_service_limits_changed",
        )
        with self.database.engine.connect() as connection:
            pg = dict(
                connection.execute(
                    text(
                        "SELECT count(*)::int AS connections, "
                        "count(*) FILTER (WHERE state='active')::int AS active, "
                        "count(*) FILTER (WHERE datname=current_database())::int AS same_database, "
                        "count(*) FILTER (WHERE datname<>current_database())::int "
                        "AS other_database "
                        "FROM pg_stat_activity WHERE backend_type='client backend'"
                    )
                )
                .mappings()
                .one()
            )
            pg["schema_revision"] = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
        pool = self.database.engine.pool
        month = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m")
        retained = sum(
            row["amount_micro_cny"]
            for row in self.ledger()
            if row["budget_month"] == month
            and row["status"] in {"reserved", "succeeded", "uncertain"}
        )
        require(retained + 851968 <= 50000000, "monthly_budget_insufficient")
        phase.update(
            api_version=schema["info"]["version"],
            ready=ready,
            controls=controls,
            pg_observation=pg,
            pg_pool={"size": pool.size(), "max_overflow": 5, "timeout_seconds": pool.timeout()},
            monthly_retained_micro_cny=retained,
            code_sha256=self.code_identity(),
            host=host_snapshot(),
            metrics_before=self.metric_snapshot(),
            request_rate={role: self.rate_snapshot(role) for role in ("reader", "admin")},
            status="verified",
            finished_at=stamp(),
        )
        require(not self.invariants(), "preflight_created_model_call")
        self.save()

    def begin_native(self, name):
        existing = self.report["phases"].get(name)
        if existing:
            require(existing["status"] == "verified", "attempted_phase_never_replayed")
            return None
        require(
            self.report["phases"].get("preflight", {}).get("status") == "verified",
            "preflight_required",
        )
        generations = PAID.get(name, 0)
        require(
            self.allow_paid if generations else self.allow_load, "explicit_execution_gate_required"
        )
        controls = self.report["phases"]["preflight"].get("controls")
        require(
            bool(controls)
            and all(
                getattr(self.settings, key, None) == expected for key, expected in controls.items()
            ),
            "preflight_resource_configuration_changed",
        )
        if name != "prime":
            require(
                self.report["phases"].get("prime", {}).get("status") == "verified", "prime_required"
            )
        # Keep the primed cache inside its normal TTL by running hot phases first.
        if name in {"cold_sse", "cold_concurrent"}:
            require(
                all(self.report["phases"].get(h, {}).get("status") == "verified" for h in HOT),
                "hot_measurement_first_required",
            )
        added = self.invariants()
        require(all(row["status"] == "succeeded" for row in added), "unsettled_paid_outcome_stop")
        require(len(added) + generations <= 8, "generation_plan_exhausted")
        reserve = generation_cost(INPUT_RESERVATION, self.settings.generation_max_output_tokens)
        require(
            sum(row["amount_micro_cny"] for row in added) + generations * reserve <= 1000000,
            "phase_reservation_exceeds_budget",
        )
        roles = ("reader", "admin") if name == "cold_concurrent" else ("reader",)
        needed = 8 if name in HOT else 1
        rate = {role: self.rate_snapshot(role) for role in roles}
        require(
            all(
                all(
                    item["remaining_requests_floor"] >= needed
                    for item in value["dimensions"].values()
                )
                for value in rate.values()
            ),
            "request_rate_credit_insufficient_no_limits_changed",
        )
        phase = {
            "status": "attempted",
            "started_at": stamp(),
            "maximum_generation_calls": generations,
            "request_rate_before": rate,
            "ledger_ids_before": [row["id"] for row in self.ledger()],
            "code_sha256": self.code_identity(),
            "host_before": host_snapshot(),
            "metrics_before": self.metric_snapshot(),
            "attempts": [],
        }
        self.report["phases"][name] = phase
        self.save()
        return phase

    async def load_one(self, phase, role, endpoint, body, count=1, concurrency=1):
        # Refresh PKCE before entering measured time. Persist the finite attempt
        # BEFORE handing control to the core that sends its first POST.
        headers = self.headers(role)
        phase["attempts"].append(
            {
                "principal": role,
                "request_count": count,
                "concurrency": concurrency,
                "endpoint": endpoint,
                "recorded_before_post_at": stamp(),
            }
        )
        self.save()
        async with httpx2.AsyncClient(
            headers=headers, trust_env=False, follow_redirects=False
        ) as client:
            return await run_load(
                LoadPlan(self.base, endpoint, count, concurrency, 180, seed=24),
                [RequestSpec("fictional-restored-v2", body)],
                client=client,
            )

    @contextmanager
    def reader_model_fence(self):
        controller, stop = ResourceController(self.settings), threading.Event()
        lease, heartbeat, errors = None, None, []
        try:
            lease = controller.acquire(self.scope("reader"), "model", uuid4())

            def renew():
                while not stop.wait(0.1):
                    try:
                        lease.renew()
                    except Exception:
                        errors.append(True)
                        return

            heartbeat = threading.Thread(target=renew, daemon=True)
            heartbeat.start()
            lease.check()
            yield lease
            require(not errors, "reader_model_fence_lost")
            lease.check()
        finally:
            stop.set()
            if heartbeat:
                heartbeat.join(5)
            if lease:
                lease.release()
            controller.close()

    def run_phase(self, name):
        phase = self.begin_native(name)
        if phase is None:
            return
        if name in HOT:
            with self.reader_model_fence():
                results = [
                    asyncio.run(
                        self.load_one(
                            phase, "reader", "/api/v1/answers/stream", self.body, 8, int(name[-1])
                        )
                    )
                ]
            phase["miss_fence"] = "reader_principal_real_redis_model_capacity_1_held"
            phase["fence_heartbeat_seconds"] = 0.1
            phase["fence_overhead_in_measurement"] = True
        elif name == "cold_concurrent":

            async def concurrent():
                # Both real PKCE logins finish before either measured HTTP window.
                for role in ("reader", "admin"):
                    self.token(role, fresh=True)
                started = time.perf_counter()
                values = await asyncio.gather(
                    *[
                        self.load_one(
                            phase,
                            role,
                            "/api/v1/answers/stream",
                            self.body | {"cache_mode": "bypass"},
                        )
                        for role in ("reader", "admin")
                    ]
                )
                phase["combined_window_seconds"] = time.perf_counter() - started
                return values

            results = asyncio.run(concurrent())
            phase["different_principals_experiment"] = True
            phase["combined_window_definition"] = (
                "after both PKCE logins; includes attempt-file writes, AsyncClient preparation, "
                "both HTTP request lifetimes and client cleanup"
            )
            combined = [sample for result in results for sample in result["samples"]]
            phase["combined_summary"] = summarize(combined, phase["combined_window_seconds"])
        else:
            endpoint = "/api/v1/answers" if name == "prime" else "/api/v1/answers/stream"
            body = self.body if name == "prime" else self.body | {"cache_mode": "bypass"}
            results = [asyncio.run(self.load_one(phase, "reader", endpoint, body))]
        phase["results"] = results
        atomic_json(self.run_dir / (name + ".json"), results)
        self.save()  # Receipts survive subsequent validation/telemetry failures.
        added = self.invariants()
        fresh = [row for row in added if row["id"] not in phase["ledger_ids_before"]]
        phase["new_model_call_ids"] = [row["id"] for row in fresh]
        phase["actual_retained_micro_cny"] = sum(row["amount_micro_cny"] for row in fresh)
        require(len(fresh) == PAID.get(name, 0), "phase_actual_generation_count_mismatch")
        require(
            all(
                row["status"] == "succeeded" and row["details"].get("usage_complete")
                for row in fresh
            ),
            "unknown_or_incomplete_paid_outcome_stop",
        )
        samples = [sample for result in results for sample in result["samples"]]
        expected_cache = "hit" if name in HOT else "miss" if name == "prime" else "bypass"
        require(
            all(
                sample["outcome"] == "success"
                and sample.get("result_status") == "answered"
                and sample.get("cache_state") == expected_cache
                and sample.get("new_model_requests") == (0 if name in HOT else 2)
                for sample in samples
            ),
            "native_answer_or_cache_expectation_failed",
        )
        ids = {sample["request_id"] for sample in samples}
        require(
            all(row["job_id"] in ids for row in fresh), "unattributed_concurrent_provider_calls"
        )
        phase.update(
            status="verified",
            finished_at=stamp(),
            host_after=host_snapshot(),
            metrics_after=self.metric_snapshot(),
        )
        self.save()

    def ledger_phase(self):
        added = self.invariants()
        self.report["phases"]["ledger"] = {
            "status": "verified",
            "checked_at": stamp(),
            "generation_calls": len(added),
            "embedding_calls": 0,
            "actual_retained_micro_cny": sum(row["amount_micro_cny"] for row in added),
            "all_terminal_succeeded": all(row["status"] == "succeeded" for row in added),
            "unreplayed_attempts": [
                name
                for name, phase in self.report["phases"].items()
                if phase.get("status") == "attempted"
            ],
        }
        self.save()

    def traces(self):
        rows = []
        for name, phase in self.report["phases"].items():
            for result in phase.get("results", []):
                samples = result["samples"]
                # At most one trace per load result; existing IDs, no new answers.
                for sample in samples[:1]:
                    trace_id = sample.get("trace_id")
                    if not trace_id:
                        continue
                    spans = span_rows(self.trace(trace_id))
                    rows.append(
                        {
                            "phase": name,
                            "trace_id": trace_id,
                            "request_id": sample["request_id"],
                            "spans": [
                                {
                                    "name": span["name"],
                                    "span_id": span["span_id"],
                                    "parent_span_id": span["parent_span_id"],
                                    "duration_ms": span["duration_ms"],
                                }
                                for span in spans
                            ],
                        }
                    )
        self.report["phases"]["traces"] = {
            "status": "verified",
            "checked_at": stamp(),
            "proofs": rows,
            "sample_selection": "first request per load result",
        }
        self.invariants()
        self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--allow-paid-models", action="store_true")
    parser.add_argument("--allow-load", action="store_true")
    args = parser.parse_args()
    require(
        sum((args.plan_only, args.preflight, bool(args.phase))) == 1,
        "choose_one_plan_preflight_or_phase",
    )
    if args.plan_only:
        value = plan_document()
        atomic_json(DIRECTORY / "native-plan.json", value)
        print(
            json.dumps(
                {
                    "status": "planned",
                    "provider_requests_sent": 0,
                    "planned_reservation_micro_cny": value["planned_reservation_micro_cny"],
                }
            )
        )
        return
    benchmark = None
    phase_name = "preflight" if args.preflight else args.phase
    try:
        benchmark = NativeBenchmark(
            args.base_url, allow_paid=args.allow_paid_models, allow_load=args.allow_load
        )
        if phase_name == "preflight":
            benchmark.preflight()
        elif phase_name == "ledger":
            benchmark.ledger_phase()
        elif phase_name == "traces":
            benchmark.traces()
        else:
            benchmark.run_phase(phase_name)
        print(
            json.dumps(
                {"status": "completed", "phase": phase_name, "run_id": benchmark.report["run_id"]}
            )
        )
    except Exception as error:
        code = str(error) if isinstance(error, VerificationError) else "native_benchmark_failed"
        if benchmark:
            benchmark.report["failures"].append({"phase": phase_name, "code": code, "at": stamp()})
            benchmark.save()
        print(json.dumps({"status": "stopped", "phase": phase_name, "code": code}))
        raise SystemExit(1) from None
    finally:
        if benchmark:
            benchmark.close()


if __name__ == "__main__":
    main()
