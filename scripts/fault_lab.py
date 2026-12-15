"""Lesson 25 real-dependency isolation lab; default preflight performs no writes/I/O.

Only model HTTP transport is controlled/nonbillable. Existing stores stay running.
All fault switches belong to this process; resources use lesson 24's guarded factory
with a fresh owner ID, but every evidence file belongs under data/lesson25.
"""

import argparse
import asyncio
import json
import math
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from uuid import UUID

import httpx2
import jwt
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.benchmark.load import LoadPlan, RequestSpec, run_load
from app.config import Settings
from app.embeddings.dashscope import make_profile
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.object_store import S3ObjectStore
from app.observability.core import Runtime
from app.vectors.qdrant import QdrantStore
from scripts.benchmark_lab import (
    authorization_lifetime,
    buffered_transport_report,
    public_ledger_snapshot,
)
from scripts.benchmark_lab_fixtures import (
    ROOT,
    ControlledProvider,
    Delays,
    OwnedRedisKeys,
    OwnedResources,
    clear_owned_redis,
    isolated_settings,
    lab_application,
    preflight,
    real_lab,
)
from scripts.fault_lab_proxy import TCPFaultProxy, replace_port
from scripts.stream_answer import login

DEPENDENCIES = {
    "s3": ("s3_endpoint_url", 80),
    "qdrant": ("qdrant_url", 6333),
    "opensearch": ("opensearch_url", 443),
    "control_redis": ("control_redis_url", 6379),
    "body_redis": ("answer_cache_redis_url", 6379),
}
SCENARIOS = (
    ("postgres_new_request", "postgres", "bypass", "fail_closed"),
    ("qdrant_warm_cache", "qdrant", "use", "fail_closed"),
    ("opensearch_warm_cache", "opensearch", "use", "fail_closed"),
    ("control_redis_new_request", "control_redis", "bypass", "fail_closed"),
    ("control_redis_warm_cache", "control_redis", "use", "fail_closed"),
    ("body_redis_warm_cache", "body_redis", "use", "cache_bypass"),
    ("s3_original_download", "s3", "original", "download_failure"),
    ("s3_answer_from_published_indexes", "s3", "bypass", "answer_without_original"),
)


def safe_error(error):
    # Exception messages can contain credentials, SQL, request bodies or provider text.
    return {"error_category": type(error).__name__}


def verify_cleanup(settings, target):
    """Independent read-only checks of exact owned names; never enumerate namespaces."""
    from botocore.exceptions import ClientError

    target = Path(target).resolve()
    base = (ROOT / "data" / "lesson25").resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Cleanup readback requires an existing lesson25 evidence directory")
    manifest = json.loads((target / "owner.json").read_text(encoding="utf-8"))
    owned = OwnedResources.for_id(manifest["run_id"])
    if any(manifest.get(key) != value for key, value in owned.manifest().items()):
        raise ValueError("Cleanup readback owner manifest mismatch")
    recorded = json.loads((target / "run.json").read_text(encoding="utf-8"))
    configured = isolated_settings(settings, owned)
    result = {
        "schema_version": "lesson25-cleanup-readback-v1",
        "run_id": owned.run_id,
        "read_only_external_operations": True,
        "checks": {},
    }

    def check(name, action):
        try:
            result["checks"][name] = {"absent": bool(action())}
        except Exception as error:
            result["checks"][name] = {"absent": None, **safe_error(error)}

    admin_url = make_url(settings.database_url.get_secret_value()).set(
        username="docmind_admin", password=settings.postgres_admin_password.get_secret_value()
    )
    engine = create_engine(admin_url, connect_args={"connect_timeout": 5})
    try:

        def schema_absent():
            with engine.connect() as connection:
                return (
                    connection.execute(
                        text(
                            "SELECT count(*) FROM information_schema.schemata "
                            "WHERE schema_name=:name"
                        ),
                        {"name": owned.schema},
                    ).scalar_one()
                    == 0
                )

        check("postgres_schema", schema_absent)
    finally:
        engine.dispose()
    objects = S3ObjectStore(configured)
    try:

        def bucket_absent():
            try:
                objects.client.head_bucket(Bucket=owned.bucket)
            except ClientError as error:
                return str(error.response["Error"]["Code"]) in {"404", "NoSuchBucket", "NotFound"}
            return False

        check("s3_bucket", bucket_absent)
    finally:
        objects.close()
    qdrant = QdrantStore(configured.qdrant_url, configured.qdrant_api_key.get_secret_value())
    try:
        fingerprint = make_profile(
            configured.model_api_host, configured.embedding_dimensions
        ).fingerprint
        collection = f"{owned.vector_prefix}_{fingerprint}_cosine_v1"
        check(
            "qdrant_collection",
            lambda: qdrant._request("GET", f"collections/{collection}", missing=True) is None,
        )
    finally:
        qdrant.close()
    lexical = OpenSearchStore(configured)
    try:
        index = f"{owned.keyword_prefix}_{SCHEMA_SHA[:20]}"
        check("opensearch_index", lambda: lexical.request("GET", index, allow_missing=True) is None)
    finally:
        lexical.close()
    result["redis_cleanup"] = {
        "method": "factory OwnedRedisKeys tracker -> exact DEL only; no SCAN/KEYS/HGETALL",
        "factory_reported_redis_cleanup_error": "redis" in recorded.get("cleanup_errors", []),
        "independent_whole_namespace_absence_proven": False,
        "scope_limit": "No whole-namespace proof; only the factory's tracked exact DEL result",
    }
    result["public_ledger_now"] = public_ledger_snapshot(settings)
    result["public_ledger_matches_run_baseline"] = result["public_ledger_now"] == recorded.get(
        "public_ledger_before"
    )
    result["all_exact_store_names_absent"] = all(
        value["absent"] is True for value in result["checks"].values()
    )
    path = target / "cleanup-readback.json"
    index = 2
    while path.exists():
        path = target / f"cleanup-readback-{index:03d}.json"
        index += 1
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


def recover_postgres_cleanup(settings, target):
    """Recover only the recorded owned schema after every lab process has exited."""
    target = Path(target).resolve()
    base = (ROOT / "data" / "lesson25").resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Recovery requires the owned lesson25 evidence directory")
    if (target / "cleanup-recovery.json").exists():
        raise ValueError("Cleanup recovery already has an immutable result; do not replay")
    manifest = json.loads((target / "owner.json").read_text(encoding="utf-8"))
    owned = OwnedResources.for_id(manifest["run_id"])
    if any(manifest.get(key) != value for key, value in owned.manifest().items()):
        raise ValueError("Recovery ownership guard failed")
    recorded = json.loads((target / "run.json").read_text(encoding="utf-8"))
    readback = json.loads((target / "cleanup-readback.json").read_text(encoding="utf-8"))
    processes = json.loads(
        (target / "proxy-process-drain-readback.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(processes, list):
        processes = [processes]
    if (
        recorded.get("cleanup_errors") != ["postgres"]
        or not all(row["status"] == "passed" for row in recorded["scenarios"])
        or not recorded["scenarios"]
        or any(
            not phase.get("actual_workers_closed")
            for row in recorded["scenarios"]
            for phase in row["phases"].values()
        )
        or any(not value["process_absent"] or value["ports_still_listening"] for value in processes)
        or any(
            not readback["checks"][name]["absent"]
            for name in ("s3_bucket", "qdrant_collection", "opensearch_index")
        )
    ):
        raise ValueError(
            "Cleanup recovery requires failed PostgreSQL-only cleanup and drained workers"
        )
    result = {
        "schema_version": "lesson25-owned-cleanup-recovery-v1",
        "run_id": owned.run_id,
        "operation": "DROP only exact guarded owned schema using a fresh direct connection",
        "original_run_report_preserved": True,
        "scenarios_replayed": 0,
        "diagnosis": "stale admin pooled connection after proxy cut (factory lifecycle inference)",
    }
    result["public_ledger_before"] = public_ledger_snapshot(settings)
    if result["public_ledger_before"] != recorded["public_ledger_before"]:
        raise ValueError("Public ledger changed before isolated cleanup recovery")
    admin_url = make_url(settings.database_url.get_secret_value()).set(
        username="docmind_admin", password=settings.postgres_admin_password.get_secret_value()
    )
    engine = create_engine(admin_url, pool_pre_ping=True, connect_args={"connect_timeout": 5})
    try:
        with engine.begin() as connection:
            exists = connection.execute(
                text("SELECT count(*) FROM information_schema.schemata WHERE schema_name=:name"),
                {"name": owned.schema},
            ).scalar_one()
            result["schema_existed_before"] = exists == 1
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{owned.schema}" CASCADE'))
        with engine.connect() as connection:
            result["schema_absent_after"] = (
                connection.execute(
                    text(
                        "SELECT count(*) FROM information_schema.schemata WHERE schema_name=:name"
                    ),
                    {"name": owned.schema},
                ).scalar_one()
                == 0
            )
    except Exception as error:
        result.update(status="failed", **safe_error(error))
        raise
    finally:
        engine.dispose()
        result["public_ledger_after"] = public_ledger_snapshot(settings)
        result["public_ledger_unchanged"] = (
            result["public_ledger_after"] == result["public_ledger_before"]
        )
        result.setdefault(
            "status",
            "passed"
            if result.get("schema_absent_after") and result["public_ledger_unchanged"]
            else "failed",
        )
        with (target / "cleanup-recovery.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


class Evidence:
    """Immutable phase samples survive failed assertions and later cleanup errors."""

    def __init__(self, target):
        self.target = target
        self.sequence = 0

    def sample(self, value):
        self.sequence += 1
        path = self.target / f"sample-{self.sequence:03d}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)

    def summary(self, report):
        temporary = self.target / "run.json.tmp"
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(self.target / "run.json")


def evidence_directory(owned, requested=None):
    owned.guard()
    base = (ROOT / "data" / "lesson25").resolve()
    target = (Path(requested) if requested else base / ("fault-" + owned.run_id)).resolve()
    if base.drive.lower() != "d:" or not target.is_relative_to(base) or target == base:
        raise ValueError("Fault evidence must be in a new directory under D: data/lesson25")
    target.mkdir(parents=True, exist_ok=False)
    return target


def proxied_settings(settings, stack):
    """Port substitution preserves HTTPS hostname, CA validation and SNI."""
    proxies, updates = {}, {}
    database = make_url(settings.database_url.get_secret_value())
    proxy = stack.enter_context(TCPFaultProxy(database.host, database.port or 5432))
    proxies["postgres"] = proxy
    updates["database_url"] = SecretStr(
        database.set(port=proxy.port).render_as_string(hide_password=False)
    )
    for name, (field, fallback) in DEPENDENCIES.items():
        value = getattr(settings, field)
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        url = urlsplit(raw)
        proxy = stack.enter_context(TCPFaultProxy(url.hostname, url.port or fallback))
        proxies[name] = proxy
        replaced = replace_port(raw, proxy.port)
        updates[field] = SecretStr(replaced) if isinstance(value, SecretStr) else replaced
    return settings.model_copy(update=updates), proxies


def ledger_snapshot(lab):
    with lab.database.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT status, count(*) FROM model_calls GROUP BY status ORDER BY status")
        ).all()
    return {status: count for status, count in rows}


async def refresh_authorization(client, principal, deadline):
    """Fresh PKCE + actual signed actor/scope check outside every measured operation."""
    fresh_token = await asyncio.to_thread(login, "editor")
    expiry = jwt.decode(fresh_token, options={"verify_signature": False})["exp"]
    client.headers["Authorization"] = "Bearer " + fresh_token
    async with asyncio.timeout(15):
        checked = await client.get("http://127.0.0.1:8001/api/v1/access/context")
    if checked.status_code != 200 or checked.json().get("principal_id") != principal:
        raise RuntimeError("Fresh actual OIDC actor/scope verification failed")
    remaining, required = authorization_lifetime(expiry, 1, 1, deadline)
    return {
        "fresh_pkce_outside_operation": True,
        "verified_same_actor": True,
        "remaining_seconds": remaining,
        "required_seconds": required,
    }


async def drain(lab, timeout=10):
    """ASGI cancellation is not proof that the synchronous service stopped."""
    manager = lab.applications[-1].state.answer_stream_manager
    pending = manager.snapshot() if manager else ()
    try:
        async with asyncio.timeout(timeout):
            await asyncio.gather(*(session.closed.wait() for session in pending))
            closed = await asyncio.to_thread(lab.workers.wait, timeout)
    except TimeoutError:
        closed = False
    if not closed:
        lab.lifecycle["retain"] = True
    return closed


async def operation(lab, client, body, mode, deadline, document_id):
    started = perf_counter()
    before = lab.provider.snapshot()
    result = {}
    try:
        if mode == "original":
            async with asyncio.timeout(deadline):
                response = await client.get(
                    f"http://127.0.0.1:8001/api/v1/documents/{document_id}/original"
                )
            result = {
                "http_status": response.status_code,
                "success": response.status_code == 200,
                "sha256": sha256(response.content).hexdigest()
                if response.status_code == 200
                else None,
            }
        else:
            request = {**body, "cache_mode": mode}
            report = await run_load(
                LoadPlan("http://127.0.0.1:8001", "/api/v1/answers/stream", 1, 1, deadline),
                [RequestSpec("lesson25-policy", request)],
                client=client,
            )
            sample = report["samples"][0]
            result = {
                "success": sample["outcome"] == "success",
                "final_observed": sample["final_seconds"] is not None,
                "load": buffered_transport_report(report),
            }
    except Exception as error:
        result = {"success": False, **safe_error(error)}
    finally:
        closed = await drain(lab)
        after = lab.provider.snapshot()
        result.update(
            actual_workers_closed=closed,
            total_seconds=perf_counter() - started,
            provider_rpc={key: after[key] - before[key] for key in before},
        )
    return result


async def telemetry_fault(lab, application, client, evidence, report, refresh=None):
    """Real SDK -> owned proxy -> real Gateway; health traffic has no model usage."""
    settings = lab.settings
    endpoint = urlsplit(settings.observability_otlp_endpoint)
    if not settings.observability_ingest_token or endpoint.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ValueError("Telemetry fault requires the configured local Gateway and ingest token")
    row = {
        "scenario": "telemetry_gateway_health",
        "dependency": "telemetry_gateway",
        "expectation": "business_healthy_export_degraded_then_recovers",
        "status": "running",
        "phases": {},
    }
    report["scenarios"].append(row)
    evidence.summary(report)
    original_runtime = application.state.observability
    with TCPFaultProxy(endpoint.hostname, endpoint.port or 14318) as proxy:
        configured = settings.model_copy(
            update={
                "observability_enabled": True,
                "observability_otlp_endpoint": replace_port(
                    settings.observability_otlp_endpoint, proxy.port
                ),
                "observability_export_timeout_seconds": 1,
                "observability_shutdown_timeout_seconds": 4,
                "observability_metric_interval_seconds": 30,
                "observability_batch_delay_ms": 60000,
            }
        )
        runtime = Runtime(configured, install_logs=False)
        try:
            application.state.observability = runtime
            for phase in ("baseline", "fault", "recovery_readback"):
                if phase == "recovery_readback":
                    proxy.recover()
                application.state.observability = original_runtime
                authorization = await refresh() if refresh is not None else None
                application.state.observability = runtime
                if phase == "fault":
                    proxy.arm()
                before = lab.provider.snapshot()
                try:
                    async with asyncio.timeout(10):
                        response = await client.get("http://127.0.0.1:8001/health")
                        await asyncio.to_thread(lab.workers.wrap(runtime.force_flush))
                    value = {
                        "http_status": response.status_code,
                        "success": response.status_code == 200,
                    }
                except Exception as error:
                    value = {"success": False, **safe_error(error)}
                value.update(
                    authorization=authorization,
                    telemetry=runtime.health(),
                    actual_workers_closed=await drain(lab),
                    provider_rpc={
                        key: number - before[key] for key, number in lab.provider.snapshot().items()
                    },
                )
                row["phases"][phase] = value
                evidence.sample({"scenario": row["scenario"], "phase": phase, **value})
                evidence.summary(report)
            baseline, fault, recovered = (
                row["phases"][name] for name in ("baseline", "fault", "recovery_readback")
            )
            row["assertions"] = {
                "all_health_requests_200": all(
                    value["success"] for value in row["phases"].values()
                ),
                "baseline_export_ready": baseline["telemetry"]["state"] == "ready",
                "baseline_real_gateway_accepted_exports": all(
                    baseline["telemetry"]["export"][kind]["success"] > 0
                    for kind in ("traces", "metrics")
                ),
                "fault_export_degraded": fault["telemetry"]["state"] == "degraded",
                "recovery_export_ready": recovered["telemetry"]["state"] == "ready",
                "traces_export_failed_then_recovered": (
                    fault["telemetry"]["export"]["traces"]["failure"] > 0
                    and recovered["telemetry"]["export"]["traces"]["success"]
                    > baseline["telemetry"]["export"]["traces"]["success"]
                ),
                "zero_model_rpc": all(
                    not any(value["provider_rpc"].values()) for value in row["phases"].values()
                ),
                "all_actual_workers_closed": all(
                    value["actual_workers_closed"] for value in row["phases"].values()
                ),
            }
            row["status"] = "passed" if all(row["assertions"].values()) else "failed"
            evidence.sample(
                {
                    "scenario": row["scenario"],
                    "phase": "assertions",
                    "status": row["status"],
                    "assertions": row["assertions"],
                }
            )
            evidence.summary(report)
        finally:
            proxy.recover()
            application.state.observability = original_runtime
            await asyncio.to_thread(runtime.close)
        if row["status"] != "passed":
            raise RuntimeError("Telemetry fault assertions failed; evidence retained")


def assertions(expectation, baseline, fault, recovery, ledger_before, ledger_after):
    values = {
        "baseline_success": baseline["success"],
        "recovery_success": recovery["success"],
        "all_actual_workers_closed": all(
            row["actual_workers_closed"] for row in (baseline, fault, recovery)
        ),
    }
    rpc = fault["provider_rpc"]
    if expectation in {"fail_closed", "download_failure"}:
        values.update(
            fault_rejected=not fault["success"],
            no_final=not fault.get("final_observed", False),
            zero_model_rpc=not any(rpc.values()),
            no_new_model_ledger_rows=ledger_before == ledger_after,
        )
    else:
        values.update(
            fault_answer_validated=fault["success"],
            controlled_rpc_count=rpc
            == {"embedding_document": 0, "embedding_query": 1, "generate": 1, "verify": 1},
        )
    if expectation == "cache_bypass":
        measured = fault.get("load", {}).get("samples", [{}])[0]
        values["body_failure_is_cache_bypass"] = measured.get("cache_state") == "bypass"
    if expectation == "download_failure":
        values["restored_original_hash_matches"] = bool(baseline.get("sha256")) and (
            baseline.get("sha256") == recovery.get("sha256")
        )
    return values


async def experiment(lab, proxies, token, organization, knowledge_base, deadline, evidence, report):
    # The download route is synchronous too; cancellation must track its real exit.
    lab.documents.original = lab.workers.wrap(lab.documents.original)
    application = lab_application(lab, lab.settings)
    body = {
        "question": "虚构企业甲方差旅报销上限是多少？",
        "series_ids": [str(lab.series_id)],
        "retrieval_mode": "hybrid",
        "rerank": False,
        "rewrite_query": False,
        "candidate_k": 5,
        "top_k": 1,
    }
    with lab.database.engine.connect() as connection:
        document_id = connection.execute(text("SELECT id FROM documents LIMIT 1")).scalar_one()
    async with application.router.lifespan_context(application):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=application, raise_app_exceptions=False),
            trust_env=False,
            headers={
                "Authorization": "Bearer " + token,
                "x-docmind-organization-id": str(organization),
                "x-docmind-knowledge-base-id": str(knowledge_base),
            },
        ) as client:
            verified = await client.get("http://127.0.0.1:8001/api/v1/access/context")
            if verified.status_code != 200:
                raise RuntimeError("Real OIDC actor verification failed")
            principal = verified.json()["principal_id"]

            async def refresh():
                return await refresh_authorization(client, principal, deadline)

            for name, dependency, mode, expectation in SCENARIOS:
                await asyncio.to_thread(
                    clear_owned_redis, lab.settings, lab.owned, tracker=lab.key_tracker, body=True
                )
                row = {
                    "scenario": name,
                    "dependency": dependency,
                    "expectation": expectation,
                    "status": "running",
                    "phases": {},
                }
                report["scenarios"].append(row)
                evidence.summary(report)

                async def capture(phase, authorization):
                    value = await operation(lab, client, body, mode, deadline, document_id)
                    value["authorization"] = authorization
                    row["phases"][phase] = value
                    evidence.sample({"scenario": name, "phase": phase, **value})
                    evidence.summary(report)
                    if not value["actual_workers_closed"]:
                        raise RuntimeError("Fault lab actual workers did not drain")
                    return value

                baseline = await capture("baseline", await refresh())
                if not baseline["success"]:
                    raise RuntimeError("Healthy dependency baseline failed")
                if mode == "use":
                    warm = await capture("warm_cache_readback", await refresh())
                    sample = warm.get("load", {}).get("samples", [{}])[0]
                    if not warm["success"] or sample.get("cache_state") != "hit":
                        raise RuntimeError("Healthy signed cache hit baseline failed")
                ledger_before = await asyncio.to_thread(ledger_snapshot, lab)
                row["ledger_before_fault"] = ledger_before
                proxy = proxies[dependency]
                fault_authorization = await refresh()
                proxy.arm()
                try:
                    fault = await capture("fault", fault_authorization)
                    row["proxy_fault"] = proxy.snapshot()
                finally:
                    proxy.recover()
                ledger_after = await asyncio.to_thread(ledger_snapshot, lab)
                row["ledger_after_fault"] = ledger_after
                recovery = await capture("recovery_readback", await refresh())
                row["assertions"] = assertions(
                    expectation, baseline, fault, recovery, ledger_before, ledger_after
                )
                row["status"] = "passed" if all(row["assertions"].values()) else "failed"
                evidence.sample(
                    {
                        "scenario": name,
                        "phase": "assertions",
                        "status": row["status"],
                        "assertions": row["assertions"],
                    }
                )
                evidence.summary(report)
                print(json.dumps({"scenario": name, "status": row["status"]}), flush=True)
                if row["status"] != "passed":
                    raise RuntimeError("Fault lab scenario assertion failed; evidence retained")
            await telemetry_fault(lab, application, client, evidence, report, refresh=refresh)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--organization-id", type=UUID)
    parser.add_argument("--knowledge-base-id", type=UUID)
    parser.add_argument("--deadline", type=float, default=25)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--verify-cleanup",
        type=Path,
        help="Read-only exact-name checks for a completed run directory",
    )
    parser.add_argument(
        "--recover-postgres-cleanup",
        type=Path,
        help="Cleanup-only recovery for a recorded, drained PostgreSQL fault run",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.deadline) or not 1 <= args.deadline <= 60:
        parser.error("--deadline must be finite and between 1 and 60")
    if args.run and args.preflight:
        parser.error("--preflight and --run are mutually exclusive")
    settings = Settings()
    if args.recover_postgres_cleanup:
        if args.run or args.preflight or args.verify_cleanup:
            parser.error("--recover-postgres-cleanup must be used alone")
        result = recover_postgres_cleanup(settings, args.recover_postgres_cleanup)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "passed" else 1
    if args.verify_cleanup:
        if args.run or args.preflight:
            parser.error("--verify-cleanup cannot be combined with --run or --preflight")
        result = verify_cleanup(settings, args.verify_cleanup)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return (
            0
            if (
                result["all_exact_store_names_absent"]
                and result["public_ledger_matches_run_baseline"]
            )
            else 1
        )
    ready = {
        **preflight(settings),
        "lab": "lesson25-owned-tcp-faults",
        "scenarios": [name for name, *_ in SCENARIOS] + ["telemetry_gateway_health"],
        "fault_scope": "owned localhost proxy sockets only",
    }
    if not args.run:
        print(json.dumps(ready, ensure_ascii=False, indent=2))
        return 0 if ready["configuration_ready"] else 1
    if not args.organization_id or not args.knowledge_base_id:
        parser.error("--run requires explicit organization and knowledge-base IDs")
    if not ready["configuration_ready"]:
        print(json.dumps(ready, ensure_ascii=False, indent=2))
        return 1
    owned = OwnedResources.fresh()
    target = evidence_directory(owned, args.output_dir)
    evidence = Evidence(target)
    manifest = {
        **owned.manifest(),
        "lesson": 25,
        "factory": "benchmark_lab_fixtures (l24 prefix factory reused, fresh UUID)",
        "evidence_directory": str(target),
    }
    with (target / "owner.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    report = {
        "schema_version": "lesson25-real-dependency-fault-v1",
        "status": "running",
        "resources": manifest,
        "paid_provider_requests": 0,
        "paid_cost_cny": "0",
        "preflight": ready,
        "scenarios": [],
        "cleanup_errors": [],
        "transport": "buffered ASGI; real TCP dependency proxies; no network TTFT claim",
    }
    evidence.summary(report)
    provider = ControlledProvider(Delays())
    try:
        report["public_ledger_before"] = public_ledger_snapshot(settings)
        token = login("editor")
        with ExitStack() as stack:
            configured, proxies = proxied_settings(settings, stack)
            tracker = stack.enter_context(OwnedRedisKeys(owned).install())
            lab = stack.enter_context(
                real_lab(
                    configured,
                    owned,
                    token,
                    args.organization_id,
                    args.knowledge_base_id,
                    provider,
                    tracker,
                    cleanup_errors=report["cleanup_errors"],
                )
            )
            asyncio.run(
                experiment(
                    lab,
                    proxies,
                    token,
                    args.organization_id,
                    args.knowledge_base_id,
                    args.deadline,
                    evidence,
                    report,
                )
            )
        report["status"] = "passed" if not report["cleanup_errors"] else "cleanup_incomplete"
    except Exception as error:
        report.update(status="failed", **safe_error(error))
        for row in report["scenarios"]:
            if row["status"] == "running":
                row.update(status="failed", **safe_error(error))
        evidence.sample({"phase": "run_failure", **safe_error(error)})
    finally:
        report["provider_total_counts"] = provider.snapshot()
        try:
            report["public_ledger_after"] = public_ledger_snapshot(settings)
            report["public_ledger_unchanged"] = (
                report.get("public_ledger_before") == report["public_ledger_after"]
            )
        except Exception as error:
            report["public_ledger_check"] = safe_error(error)
        if not report.get("public_ledger_unchanged") and report["status"] == "passed":
            report["status"] = "failed"
        evidence.summary(report)
    print(json.dumps({"status": report["status"], "evidence": str(target)}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
