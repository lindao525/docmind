"""Lesson 24 controlled-provider lab: real local services, synthetic model HTTP.

Default is a configuration-only preflight. --run explicitly creates owned isolated
resources and removes them on exit. It never starts/stops the main API or Docker.
"""

import argparse
import asyncio
import json
import math
import threading
import traceback
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter, time
from uuid import UUID

import httpx2
import jwt
from sqlalchemy import create_engine, event, text

from app.benchmark.load import LoadPlan, RequestSpec, run_load, summarize
from app.config import Settings
from scripts.benchmark_lab_fixtures import (
    ROOT,
    ControlledProvider,
    Delays,
    OwnedRedisKeys,
    OwnedResources,
    clear_owned_redis,
    lab_application,
    preflight,
    real_lab,
)
from scripts.stream_answer import login

UNSUPPORTED_ASGI = (
    "headers_seconds",
    "first_event_seconds",
    "first_draft_seconds",
    "final_seconds",
)
LIMIT_FIELDS = (
    "generation_max_parallel",
    "retrieval_max_parallel",
    "resource_local_max_requests",
    "resource_request_global_capacity",
    "resource_request_organization_capacity",
    "resource_request_principal_capacity",
    "resource_request_global_burst",
    "resource_request_organization_burst",
    "resource_request_principal_burst",
    "resource_model_global_capacity",
    "resource_model_organization_capacity",
    "resource_model_principal_capacity",
    "resource_model_global_burst",
    "resource_model_organization_burst",
    "resource_model_principal_burst",
    "resource_model_wait_seconds",
    "answer_cache_wait_seconds",
)


def buffered_transport_report(report):
    """Discard fake network timing from buffered HTTPX ASGITransport before export."""
    for sample in report["samples"]:
        for field in UNSUPPORTED_ASGI:
            sample[field] = None
    report["summary"] = summarize(report["samples"], report["summary"]["window_seconds"])
    report["transport"] = "httpx2.ASGITransport buffered same-event-loop; no real socket"
    report["unsupported_timings"] = list(UNSUPPORTED_ASGI)
    report["headers_timing_definition"] = "unsupported: ASGITransport buffers the response"
    report["final_timing_definition"] = "unsupported as network timing; see total_seconds"
    report["total_timing_definition"] = "in-process request through validated done and EOF"
    return report


def authorization_lifetime(expiry, count, concurrency, deadline, *, now=None):
    required = math.ceil(count / concurrency) * deadline + 15
    remaining = expiry - (time() if now is None else now)
    if type(expiry) not in {int, float} or not math.isfinite(expiry) or remaining < required:
        raise ValueError("Fresh JWT lifetime cannot cover the bounded window")
    return remaining, required


def public_ledger_snapshot(settings):
    """Read-only count and opaque fingerprint; never export ledger rows or details."""
    engine = create_engine(
        settings.database_url.get_secret_value(), connect_args={"connect_timeout": 5}
    )
    try:
        with engine.connect() as connection:
            count, digest = connection.execute(
                text(
                    "SELECT count(*), md5(COALESCE(string_agg(md5(row_to_json(m)::text), "
                    "'' ORDER BY id), '')) FROM public.model_calls AS m"
                )
            ).one()
            return {"rows": count, "fingerprint": digest}
    finally:
        engine.dispose()


class Diagnostics:
    """SQL and native-call counts/elapsed time only: no SQL, parameters or bodies."""

    def __init__(self):
        self.lock = threading.Lock()
        self.values = {
            "sql_calls": 0,
            "sql_seconds": 0.0,
            "pool_checked_out": 0,
            "pool_peak_checked_out": 0,
            "pool_checkout_events": 0,
            "qdrant_calls": 0,
            "qdrant_seconds": 0.0,
            "opensearch_calls": 0,
            "opensearch_seconds": 0.0,
        }

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def _before(self, connection, cursor, statement, parameters, context, many):
        context._l24_started = perf_counter()
        with self.lock:
            self.values["sql_calls"] += 1

    def _after(self, connection, cursor, statement, parameters, context, many):
        with self.lock:
            self.values["sql_seconds"] += perf_counter() - context._l24_started

    def _checkout(self, connection, record, proxy):
        with self.lock:
            self.values["pool_checked_out"] += 1
            self.values["pool_checkout_events"] += 1
            self.values["pool_peak_checked_out"] = max(
                self.values["pool_peak_checked_out"], self.values["pool_checked_out"]
            )

    def _checkin(self, connection, record):
        with self.lock:
            self.values["pool_checked_out"] -= 1

    @contextmanager
    def observe(self, lab):
        registrations = [
            ("before_cursor_execute", self._before),
            ("after_cursor_execute", self._after),
            ("checkout", self._checkout),
            ("checkin", self._checkin),
        ]
        native = [
            (lab.vectors.store, "_request", "qdrant"),
            (lab.keywords.store, "request", "opensearch"),
        ]
        originals = []
        for name, callback in registrations:
            event.listen(lab.database.engine, name, callback)
        try:
            for target, name, label in native:
                original = getattr(target, name)
                originals.append((target, name, original))

                def wrapper(*args, _call=original, _label=label, **kwargs):
                    started = perf_counter()
                    try:
                        return _call(*args, **kwargs)
                    finally:
                        with self.lock:
                            self.values[_label + "_calls"] += 1
                            self.values[_label + "_seconds"] += perf_counter() - started

                setattr(target, name, wrapper)
            yield self
        finally:
            for target, name, original in originals:
                setattr(target, name, original)
            for name, callback in registrations:
                event.remove(lab.database.engine, name, callback)


async def loop_lag(stop, values, interval=0.01):
    """Monitor the actual ASGI/driver loop; this is not a production API probe."""
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        started = loop.time()
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except TimeoutError:
            values.append(max(0.0, loop.time() - started - interval))


def diagnostic_profile(settings):
    return settings.model_copy(
        update={
            "generation_max_parallel": 4,
            "retrieval_max_parallel": 4,
            "resource_model_global_capacity": 4,
            "resource_model_organization_capacity": 4,
            "resource_model_principal_capacity": 4,
            "resource_model_global_burst": 120,
            "resource_model_organization_burst": 120,
            "resource_model_principal_burst": 120,
            "resource_model_wait_seconds": 2,
        }
    )


def principal_capacity_profile(settings):
    # A single-factor comparison. The next organization/global/local limits stay visible.
    return settings.model_copy(update={"resource_model_principal_capacity": 2})


def scenario_plan(name):
    if name == "smoke":
        return (
            [("/api/v1/answers", "cold_bypass", c) for c in (1, 2, 4)]
            + [("/api/v1/answers/stream", "hot_hit", c) for c in (1, 2, 4)]
            + [("/api/v1/answers/stream", "singleflight_cold", 4)]
            + [("/api/v1/retrieval/search", "keyword", c) for c in (1, 4)]
        )
    if name != "matrix":
        raise ValueError("Unknown lab scenario set")
    return (
        [
            (endpoint, case, c)
            for endpoint in ("/api/v1/answers", "/api/v1/answers/stream")
            for c in (1, 2, 4)
            for case in ("cold_bypass", "hot_hit")
        ]
        + [
            (endpoint, "singleflight_cold", 4)
            for endpoint in ("/api/v1/answers", "/api/v1/answers/stream")
        ]
        + [("/api/v1/retrieval/search", "keyword", c) for c in (1, 4)]
    )


def expected_calls(case, count):
    executions = count if case == "cold_bypass" else 1 if case == "singleflight_cold" else 0
    return {
        "embedding_document": 0,
        "embedding_query": executions,
        "generate": executions,
        "verify": executions,
    }


async def await_closed_streams(lab):
    manager = lab.applications[-1].state.answer_stream_manager
    pending = manager.snapshot() if manager is not None else ()
    if pending:
        try:
            async with asyncio.timeout(10):
                await asyncio.gather(*(session.closed.wait() for session in pending))
        except TimeoutError:
            lab.lifecycle["retain"] = True
            return False
    workers = getattr(lab, "workers", None)
    if workers is not None and not await asyncio.to_thread(workers.wait, 60):
        lab.lifecycle["retain"] = True
        return False
    return True


async def window(
    lab, client, endpoint, case, concurrency, count, deadline, refresh_authorization=None
):
    # Each window begins with a fresh request/model rate bucket, after the previous
    # window's complete EOF/close. Hot cache control pointers and bodies survive.
    if not await await_closed_streams(lab):
        raise RuntimeError("Previous actual workers have not closed")
    await asyncio.to_thread(
        clear_owned_redis, lab.settings, lab.owned, tracker=lab.key_tracker, body=case != "hot_hit"
    )
    body = {
        "question": "虚构企业甲方差旅报销上限是多少？",
        "series_ids": [str(lab.series_id)],
        "retrieval_mode": "hybrid",
        "rerank": False,
        "rewrite_query": False,
        "candidate_k": 5,
        "top_k": 1,
        "cache_mode": "bypass" if case == "cold_bypass" else "use",
    }
    if case == "keyword":
        body.pop("cache_mode")
        body["retrieval_mode"] = "keyword"
    spec = RequestSpec("synthetic-policy-v1", body)
    if case == "hot_hit":
        # Warmup has its own recorded result and is never counted in measured RPC deltas.
        warmup = await run_load(
            LoadPlan("http://127.0.0.1:8001", endpoint, 1, 1, deadline), [spec], client=client
        )
        await await_closed_streams(lab)
        if warmup["summary"]["outcomes"]["success"] != 1:
            return {
                "case": case,
                "concurrency": concurrency,
                "status": "warmup_failed",
                "warmup": buffered_transport_report(warmup),
            }
        await asyncio.to_thread(
            clear_owned_redis, lab.settings, lab.owned, tracker=lab.key_tracker, body=False
        )
        if refresh_authorization is not None:
            measured_authorization = await refresh_authorization()
        else:
            measured_authorization = None
    else:
        measured_authorization = None
    before = lab.provider.snapshot()
    diagnostics = Diagnostics()
    lag, stopped = [], asyncio.Event()
    monitor = asyncio.create_task(loop_lag(stopped, lag))
    await asyncio.sleep(0)
    try:
        with diagnostics.observe(lab):
            report = await run_load(
                LoadPlan("http://127.0.0.1:8001", endpoint, count, concurrency, deadline),
                [spec],
                client=client,
            )
            drain_started = perf_counter()
            await await_closed_streams(lab)
            drain_seconds = perf_counter() - drain_started
    finally:
        stopped.set()
        await monitor
    observed = {key: value - before[key] for key, value in lab.provider.snapshot().items()}
    expected = expected_calls(case, count)
    all_success = report["summary"]["outcomes"]["success"] == count
    return {
        "case": case,
        "concurrency": concurrency,
        "fresh_bucket": True,
        "status": "completed",
        "actual_workers_closed": not lab.lifecycle["retain"],
        "drain_seconds_outside_request_window": drain_seconds,
        "measured_authorization": measured_authorization,
        "provider_rpc": {
            "observed": observed,
            "expected_when_all_success": expected,
            "all_success": all_success,
            "matches_expected": observed == expected if all_success else None,
            "finality": "all_actual_workers_closed"
            if not lab.lifecycle["retain"]
            else "snapshot_may_precede_synchronous_worker_exit",
        },
        "diagnostics": diagnostics.snapshot(),
        "loop_lag": {
            "n": len(lag),
            "max_seconds": max(lag, default=None),
            "mean_seconds": sum(lag) / len(lag) if lag else None,
            "scope": "same loop as ASGI driver; includes client/driver overhead",
        },
        "load": buffered_transport_report(report),
    }


async def experiment(
    lab,
    token,
    organization_id,
    knowledge_base_id,
    *,
    count,
    deadline,
    profiles,
    scenario_set="smoke",
    role="editor",
    results=None,
    on_update=None,
):
    results = results if results is not None else []
    for name in profiles:
        profile_token = await asyncio.to_thread(login, role)
        configured = {
            "production_limits": lambda s: s,
            "principal_capacity_only": principal_capacity_profile,
            "diagnostic": diagnostic_profile,
        }[name](lab.settings)
        application = lab_application(lab, configured)
        profile = {
            "profile": name,
            "limits": {field: getattr(configured, field) for field in LIMIT_FIELDS},
            "changes_from_production": {
                field: {"before": getattr(lab.settings, field), "after": getattr(configured, field)}
                for field in LIMIT_FIELDS
                if getattr(lab.settings, field) != getattr(configured, field)
            },
            "pool": {
                "size": 5,
                "max_overflow": 5,
                "timeout_seconds": 5,
                "pool_pre_ping": True,
                "pool_wait_measurement": "not measured",
            },
            "windows": [],
        }
        results.append(profile)
        async with application.router.lifespan_context(application):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=application),
                trust_env=False,
                headers={
                    "Authorization": "Bearer " + profile_token,
                    "x-docmind-organization-id": str(organization_id),
                    "x-docmind-knowledge-base-id": str(knowledge_base_id),
                },
            ) as client:
                verified = await client.get("http://127.0.0.1:8001/api/v1/access/context")
                if verified.status_code != 200:
                    raise ValueError("Actual HTTP OIDC scope verification failed")
                principal = verified.json()["principal_id"]

                async def refresh(requests, concurrency):
                    # Refresh genuine PKCE credentials outside all measured request windows.
                    fresh_token = await asyncio.to_thread(login, role)
                    expiry = jwt.decode(fresh_token, options={"verify_signature": False})["exp"]
                    client.headers["Authorization"] = "Bearer " + fresh_token
                    checked = await client.get("http://127.0.0.1:8001/api/v1/access/context")
                    if checked.status_code != 200 or checked.json()["principal_id"] != principal:
                        raise ValueError("Fresh actual OIDC identity differs or is not authorized")
                    remaining, required_lifetime = authorization_lifetime(
                        expiry, requests, concurrency, deadline
                    )
                    return {
                        "fresh_pkce_outside_timing": True,
                        "verified_same_actor": True,
                        "remaining_seconds_at_start": remaining,
                        "required_bounded_seconds": required_lifetime,
                    }

                for endpoint, case, concurrency in scenario_plan(scenario_set):
                    authorization = await refresh(
                        1 if case == "hot_hit" else count, 1 if case == "hot_hit" else concurrency
                    )

                    async def measured_refresh():
                        return await refresh(count, concurrency)

                    row = await window(
                        lab,
                        client,
                        endpoint,
                        case,
                        concurrency,
                        count,
                        deadline,
                        refresh_authorization=measured_refresh if case == "hot_hit" else None,
                    )
                    row["authorization"] = row.pop("measured_authorization", None) or authorization
                    if case == "hot_hit":
                        row["warmup_authorization"] = authorization
                    profile["windows"].append(row)
                    if on_update is not None:
                        on_update()
                    outcomes = (
                        row.get("load", row.get("warmup", {})).get("summary", {}).get("outcomes")
                    )
                    print(
                        json.dumps(
                            {
                                "profile": name,
                                "case": case,
                                "concurrency": concurrency,
                                "outcomes": outcomes,
                                "provider_rpc": row.get("provider_rpc"),
                            }
                        ),
                        flush=True,
                    )
                    if lab.lifecycle["retain"]:
                        raise RuntimeError("Saved timed-out window; stopped before another window")
    return results


def output_directory(owned):
    owned.guard()
    data = (ROOT / "data").resolve()
    target = data / "lesson24" / ("lab-" + owned.run_id)
    if data.drive.lower() != "d:" or not target.resolve().is_relative_to(data):
        raise ValueError("Lab evidence must remain in the project's D: data directory")
    target.mkdir(parents=True, exist_ok=False)
    return target


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def markdown_report(report):
    lines = [
        "# 第 24 课 controlled-provider 实验",
        "",
        f"状态：{report['status']}；真实付费调用：0。",
        "",
        "真实 OIDC、PostgreSQL、S3、Qdrant、OpenSearch、Redis、权限、预算、缓存与流式栈；"
        "模型 JSON/SSE 与 embedding 的 HTTP transport 显式合成。",
        "ASGITransport 缓冲响应且不经过真实 socket；headers/首事件/首草稿/final 时延均为 null。",
        "total_seconds 为进程内完整调用；loop lag 同时包含驱动开销；"
        "不代表云模型、生产容量或网络 TTFT。",
        "各窗口在完整关闭前窗请求后，仅重置本 run 的资源限流桶；hot 保留本 run 缓存。",
        "样本很小，p95/p99 仅描述该批样本；闭环负载存在 coordinated omission。",
        "",
        "| limits | endpoint | case | c | success | RPC expected match |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for profile in report.get("profiles", []):
        for row in profile["windows"]:
            if row["status"] == "completed":
                load = row["load"]
                lines.append(
                    f"| {profile['profile']} | {load['plan']['endpoint']} | {row['case']} | "
                    f"{row['concurrency']} | {load['summary']['outcomes']['success']} | "
                    f"{row['provider_rpc']['matches_expected']} |"
                )
            else:
                lines.append(
                    f"| {profile['profile']} | warmup | {row['case']} | "
                    f"{row['concurrency']} | failed | inconclusive |"
                )
    lines.extend(["", "清理未确认资源：" + ", ".join(report.get("cleanup_errors", []))])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--role", choices=("admin", "editor"), default="editor")
    parser.add_argument("--organization-id", type=UUID)
    parser.add_argument("--knowledge-base-id", type=UUID)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--deadline", type=float, default=25)
    parser.add_argument(
        "--profile",
        choices=("production_limits", "principal_capacity_only", "diagnostic", "both"),
        default="both",
    )
    parser.add_argument("--scenario-set", choices=("smoke", "matrix"), default="smoke")
    parser.add_argument("--first-delay", type=float, default=0.08)
    parser.add_argument("--increment-delay", type=float, default=0.04)
    parser.add_argument("--verify-delay", type=float, default=0.04)
    parser.add_argument("--embedding-delay", type=float, default=0.01)
    args = parser.parse_args(argv)
    if not 4 <= args.count <= 8:
        parser.error("--count must be between 4 and 8 for this small diagnostic lab")
    # Reuse the core bounds rather than accepting unbounded/NaN deadlines.
    LoadPlan("http://127.0.0.1:8001", "/api/v1/answers", args.count, 4, args.deadline)
    delays = Delays(args.first_delay, args.increment_delay, args.verify_delay, args.embedding_delay)
    settings, owned = Settings(), OwnedResources.fresh()
    readiness = preflight(settings)
    if args.run and (not args.organization_id or not args.knowledge_base_id):
        parser.error("--run requires explicit organization and knowledge-base IDs")
    target = output_directory(owned)
    save_json(target / "owner.json", owned.manifest())
    report = {
        "schema_version": "benchmark24-controlled-provider-v1",
        "run_id": owned.run_id,
        "status": "preflight_only",
        "preflight": readiness,
        "delays": asdict(delays),
        "paid_provider_requests": 0,
        "paid_cost_cny": "0",
        "profiles": [],
        "cleanup_errors": [],
        "scenario_set": args.scenario_set,
        "matrix_executed": False,
        "resources": owned.manifest(),
    }
    save_json(target / "run.json", report)
    if args.run:
        if not readiness["configuration_ready"]:
            report["status"] = "prerequisites_missing"
        else:
            lab = None
            provider = None
            try:
                report["public_ledger_before"] = public_ledger_snapshot(settings)
                report["status"] = "running"
                save_json(target / "run.json", report)
                token = login(args.role)
                provider = ControlledProvider(delays)
                with (
                    OwnedRedisKeys(owned).install() as tracker,
                    real_lab(
                        settings,
                        owned,
                        token,
                        args.organization_id,
                        args.knowledge_base_id,
                        provider,
                        cleanup_errors=report["cleanup_errors"],
                        tracker=tracker,
                    ) as lab,
                ):
                    profiles = (
                        ("production_limits", "principal_capacity_only")
                        if args.profile == "both"
                        else (args.profile,)
                    )
                    report["profiles"] = asyncio.run(
                        experiment(
                            lab,
                            token,
                            args.organization_id,
                            args.knowledge_base_id,
                            count=args.count,
                            deadline=args.deadline,
                            profiles=profiles,
                            scenario_set=args.scenario_set,
                            role=args.role,
                            results=report["profiles"],
                            on_update=lambda: save_json(target / "run.json", report),
                        )
                    )
                report["status"] = "completed"
                report["matrix_executed"] = args.scenario_set == "matrix"
                report["provider_total_counts"] = provider.snapshot()
                report["provider_counts_finality"] = "all_actual_workers_closed"
            except Exception as error:
                # Never serialize exception messages, HTTP bodies, credentials or SQL errors.
                report["status"] = "failed"
                report["error_category"] = type(error).__name__
                report["error_location"] = [
                    {
                        "file": frame.filename.replace("\\", "/").rsplit("/", 1)[-1],
                        "function": frame.name,
                        "line": frame.lineno,
                    }
                    for frame in traceback.extract_tb(error.__traceback__)
                ]
                chained = error.__context__
                report["error_context"] = []
                while chained is not None and len(report["error_context"]) < 4:
                    report["error_context"].append(
                        {
                            "category": type(chained).__name__,
                            "locations": [
                                {
                                    "file": frame.filename.replace("\\", "/").rsplit("/", 1)[-1],
                                    "function": frame.name,
                                    "line": frame.lineno,
                                }
                                for frame in traceback.extract_tb(chained.__traceback__)
                            ],
                        }
                    )
                    chained = chained.__context__
                if getattr(error, "code", None) and isinstance(error.code, str):
                    report["error_code"] = error.code
            finally:
                if lab is not None:
                    report["cleanup_errors"] = lab.cleanup_errors
                if provider is not None:
                    report["provider_total_counts"] = provider.snapshot()
                    if report["status"] != "completed":
                        report["provider_counts_finality"] = (
                            "snapshot_before_process_exit_incomplete"
                        )
                report["public_ledger_after"] = public_ledger_snapshot(settings)
                report["public_ledger_unchanged"] = (
                    report.get("public_ledger_before") == report["public_ledger_after"]
                )
    save_json(target / "run.json", report)
    (target / "report.md").write_text(markdown_report(report), encoding="utf-8")
    print(str(target))
    return (
        0
        if report["status"] in {"preflight_only", "completed"} and not report["cleanup_errors"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
