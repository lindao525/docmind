"""Lesson 25 isolation/protocol boundaries; never require Docker or a paid model."""

import asyncio
import json
import socket
import ssl
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from time import time
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from scripts.fault_lab import (
    Evidence,
    assertions,
    main,
    refresh_authorization,
    safe_error,
    telemetry_fault,
)
from scripts.fault_lab_proxy import TCPFaultProxy, replace_port


@contextmanager
def echo_server(tls=None):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    listener.settimeout(0.1)
    port = listener.getsockname()[1]
    stop, connections, threads = threading.Event(), [], []

    def echo(client):
        connections.append(client)
        try:
            client.settimeout(2)
            if tls:
                client = tls.wrap_socket(client, server_side=True)
                connections.append(client)
            while not stop.is_set():
                part = client.recv(65536)
                if not part:
                    return
                client.sendall(part)
        except OSError:
            pass
        finally:
            client.close()

    def accept():
        while not stop.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            thread = threading.Thread(target=echo, args=(client,), daemon=True)
            threads.append(thread)
            thread.start()

    worker = threading.Thread(target=accept, daemon=True)
    worker.start()
    try:
        yield port
    finally:
        stop.set()
        listener.close()
        for client in connections:
            TCPFaultProxy._close(client)
        worker.join(3)
        for thread in threads:
            thread.join(3)
        assert not worker.is_alive()
        assert not any(thread.is_alive() for thread in threads)


def receive_eof_or_reset(client):
    try:
        assert client.recv(1) == b""
    except (ConnectionResetError, ConnectionAbortedError):
        pass


def test_owned_switch_cuts_existing_connections_rejects_new_and_recovers_same_port():
    with echo_server() as backend, TCPFaultProxy("127.0.0.1", backend) as proxy:
        port = proxy.port
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            payload = bytes(range(256)) * 4
            client.sendall(payload)
            assert client.recv(len(payload)) == payload
            proxy.arm()
            receive_eof_or_reset(client)
        with socket.create_connection(("127.0.0.1", port), timeout=2) as rejected:
            receive_eof_or_reset(rejected)
        # Faulting our listener has no effect on the actual shared backend.
        with socket.create_connection(("127.0.0.1", backend), timeout=2) as direct:
            direct.sendall(b"backend-still-running")
            assert direct.recv(64) == b"backend-still-running"
        proxy.recover()
        assert proxy.port == port
        with socket.create_connection(("127.0.0.1", port), timeout=2) as recovered:
            recovered.sendall(b"recovered")
            assert recovered.recv(64) == b"recovered"
        snapshot = proxy.snapshot()
        assert snapshot["rejected"] >= 1
        assert snapshot["cut_pairs"] >= 1
    assert proxy.snapshot()["active_workers"] == 0


def test_tls_is_end_to_end_and_binary_payload_is_unchanged(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(UTC) - timedelta(minutes=1))
        .not_valid_after(datetime.now(UTC) + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    certfile, keyfile = tmp_path / "test-cert.pem", tmp_path / "test-key.pem"
    certfile.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certfile, keyfile)
    client_context = ssl.create_default_context(cafile=str(certfile))
    with echo_server(server) as backend, TCPFaultProxy("127.0.0.1", backend) as proxy:
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=2) as raw:
            with client_context.wrap_socket(raw, server_hostname="127.0.0.1") as secure:
                payload = b"\x00\xff\x80\r\n" * 200
                secure.sendall(payload)
                assert secure.recv(4096) == payload
                assert secure.getpeercert()["subjectAltName"] == (("IP Address", "127.0.0.1"),)


@pytest.mark.parametrize(
    "url",
    ["https://127.0.0.1:9200/", "redis://user:pass@localhost:6379/1", "https://[::1]:443/path"],
)
def test_port_substitution_preserves_tls_hostname_path_and_credentials(url):
    from urllib.parse import urlsplit

    before, after = urlsplit(url), urlsplit(replace_port(url, 12345))
    assert after.port == 12345
    assert (before.scheme, before.hostname, before.username, before.password, before.path) == (
        after.scheme,
        after.hostname,
        after.username,
        after.password,
        after.path,
    )


@pytest.mark.parametrize("host,port", [("example.com", 443), ("10.0.0.1", 5432), ("127.0.0.1", 0)])
def test_proxy_refuses_nonlocal_or_invalid_backend(host, port):
    with pytest.raises(ValueError):
        TCPFaultProxy(host, port)


def test_failed_samples_are_immutable_and_exception_bodies_are_not_exported(tmp_path):
    evidence = Evidence(tmp_path)
    failure = {"phase": "fault", **safe_error(RuntimeError("bearer-token secret SQL"))}
    evidence.sample(failure)
    evidence.sample({"phase": "recovery", "success": True})
    evidence.summary({"status": "failed"})
    evidence.summary({"status": "cleanup_incomplete"})
    assert json.loads((tmp_path / "sample-001.json").read_text()) == failure
    assert "secret" not in (tmp_path / "sample-001.json").read_text()
    assert len(tuple(tmp_path.glob("sample-*.json"))) == 2


def test_default_preflight_cannot_create_resources_or_evidence(monkeypatch, capsys):
    import scripts.fault_lab as module

    monkeypatch.setattr(module, "Settings", lambda: object())
    monkeypatch.setattr(
        module, "preflight", lambda _: {"configuration_ready": True, "network_requests": 0}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Preflight attempted a network request or resource/evidence mutation")

    for name in ("evidence_directory", "login", "real_lab", "proxied_settings"):
        monkeypatch.setattr(module, name, forbidden)
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["network_requests"] == 0


def test_failclosed_assertions_reject_hidden_model_calls_and_undrained_workers():
    healthy = {"success": True, "actual_workers_closed": True}
    fault = {
        "success": False,
        "actual_workers_closed": False,
        "provider_rpc": {"generate": 1},
        "final_observed": True,
    }
    results = assertions("fail_closed", healthy, fault, healthy, {"succeeded": 1}, {"succeeded": 2})
    assert results["zero_model_rpc"] is False
    assert results["no_final"] is False
    assert results["no_new_model_ledger_rows"] is False
    assert results["all_actual_workers_closed"] is False


def test_actual_sdk_and_owned_proxy_report_telemetry_failure_without_model_usage(tmp_path):
    import httpx2
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )
    from pydantic import SecretStr

    from app.config import Settings
    from app.main import DocMindAPI
    from scripts.benchmark_lab_fixtures import ControlledProvider, WorkerDrain

    payloads = []

    class Sink(BaseHTTPRequestHandler):
        def do_POST(self):
            payloads.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    sink = ThreadingHTTPServer(("127.0.0.1", 0), Sink)
    thread = threading.Thread(target=lambda: sink.serve_forever(poll_interval=0.05), daemon=True)
    thread.start()
    application = DocMindAPI()
    application.state.answer_stream_manager = None
    application.state.observability = None

    @application.get("/health")
    async def health():
        return {"status": "ok"}

    settings = Settings().model_copy(
        update={
            "observability_otlp_endpoint": f"http://127.0.0.1:{sink.server_port}",
            "observability_ingest_token": SecretStr("nonbillable-unit-test-token"),
        }
    )
    lab = SimpleNamespace(
        settings=settings,
        provider=ControlledProvider(),
        workers=WorkerDrain(),
        applications=[application],
        lifecycle={"retain": False},
    )
    report = {"scenarios": []}

    async def exercise():
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=application), trust_env=False
        ) as client:
            await telemetry_fault(lab, application, client, Evidence(tmp_path), report)

    try:
        asyncio.run(exercise())
    finally:
        sink.shutdown()
        sink.server_close()
        thread.join(3)
    assert report["scenarios"][0]["status"] == "passed"
    assert application.state.observability is None
    assert not any(lab.provider.snapshot().values())
    spans, metrics = [], []
    for path, body in payloads:
        if path == "/v1/traces":
            message = ExportTraceServiceRequest.FromString(body)
            spans.extend(
                span.name
                for resource in message.resource_spans
                for scope in resource.scope_spans
                for span in scope.spans
            )
        elif path == "/v1/metrics":
            message = ExportMetricsServiceRequest.FromString(body)
            metrics.extend(
                metric.name
                for resource in message.resource_metrics
                for scope in resource.scope_metrics
                for metric in scope.metrics
            )
    assert "http.request" in spans
    assert not any("model" in name or "ledger" in name for name in metrics)
    assert not any("model" in name or "generation" in name for name in spans)


def test_proxy_nodelay_is_enabled_on_both_forwarding_sockets():
    with echo_server() as backend, TCPFaultProxy("127.0.0.1", backend) as proxy:
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=2) as client:
            client.sendall(b"nodelay")
            assert client.recv(64) == b"nodelay"
            with proxy.lock:
                (pair,) = tuple(proxy.pairs)
                assert all(
                    sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1 for sock in pair
                )


@pytest.mark.parametrize("mismatched_actor, lifetime", [(False, 120), (True, 120), (False, 30)])
def test_fresh_authorization_checks_real_scope_and_remaining_lifetime(
    monkeypatch, mismatched_actor, lifetime
):
    import httpx2
    import jwt

    import scripts.fault_lab as module

    actor = "00000000-0000-4000-8000-000000000001"
    events = []

    def fresh_login(role):
        assert role == "editor"
        events.append("fresh_pkce")
        return jwt.encode(
            {"exp": time() + lifetime, "jti": str(len(events))},
            "non-production-unit-secret-32-bytes",
            algorithm="HS256",
        )

    def scope(request):
        assert request.headers["authorization"].startswith("Bearer ey")
        assert request.url.path == "/api/v1/access/context"
        events.append("scope_verified")
        return httpx2.Response(
            200, json={"principal_id": "different" if mismatched_actor else actor}
        )

    monkeypatch.setattr(module, "login", fresh_login)

    async def exercise():
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(scope), trust_env=False
        ) as client:
            if mismatched_actor or lifetime < 75:
                with pytest.raises((RuntimeError, ValueError)):
                    await refresh_authorization(client, actor, 60)
            else:
                for _ in range(2):
                    result = await refresh_authorization(client, actor, 60)
                    events.append("operation_can_start")
                    assert result["fresh_pkce_outside_operation"]
                    assert result["required_seconds"] == 75
                assert events == ["fresh_pkce", "scope_verified", "operation_can_start"] * 2

    asyncio.run(exercise())
    assert events[:2] == ["fresh_pkce", "scope_verified"]


@pytest.mark.parametrize("unsafe", ["ownership_mismatch", "active_worker"])
def test_cleanup_recovery_rejects_unsafe_owner_or_active_worker_without_io(
    monkeypatch, tmp_path, unsafe
):
    import scripts.fault_lab as module
    from scripts.benchmark_lab_fixtures import OwnedResources

    monkeypatch.setattr(module, "ROOT", tmp_path / "workspace")
    target = module.ROOT / "data" / "lesson25" / "fault-owned"
    target.mkdir(parents=True)
    owner = OwnedResources.for_id("b" * 20)
    manifest = owner.manifest()
    if unsafe == "ownership_mismatch":
        manifest["schema"] = "public"
    documents = {
        "owner.json": manifest,
        "run.json": {
            "cleanup_errors": ["postgres"],
            "scenarios": [
                {
                    "status": "passed",
                    "phases": {"fault": {"actual_workers_closed": unsafe != "active_worker"}},
                }
            ],
        },
        "cleanup-readback.json": {
            "checks": {
                key: {"absent": True}
                for key in ("s3_bucket", "qdrant_collection", "opensearch_index")
            }
        },
        "proxy-process-drain-readback.json": [
            {"process_absent": True, "ports_still_listening": []}
        ],
    }
    for name, value in documents.items():
        (target / name).write_text(json.dumps(value), encoding="utf-8")

    def forbidden(*args, **kwargs):
        pytest.fail("Unsafe cleanup crossed its guard and contacted a real service")

    monkeypatch.setattr(module, "public_ledger_snapshot", forbidden)
    monkeypatch.setattr(module, "create_engine", forbidden)
    with pytest.raises(ValueError):
        module.recover_postgres_cleanup(object(), target)
    assert not (target / "cleanup-recovery.json").exists()


def test_real_admin_pool_recovers_after_owned_postgres_connection_cut():
    """Opt-in real PG regression; no RAG pipeline, provider, public writes or service control."""
    import os

    if os.environ.get("DOCMIND_REAL_L25_ADMIN_POOL") != "1":
        pytest.skip("Explicit lesson25 real PostgreSQL pool regression opt-in required")

    from pathlib import Path
    from time import perf_counter

    from pydantic import SecretStr
    from sqlalchemy import event, text
    from sqlalchemy.engine import make_url

    from app.config import Settings
    from scripts.benchmark_lab import public_ledger_snapshot
    from scripts.benchmark_lab_fixtures import (
        ROOT,
        OwnedResources,
        create_administration_engine,
    )

    settings, owner = Settings(), OwnedResources.fresh()
    owner.guard()
    database_url = make_url(settings.database_url.get_secret_value())
    assert database_url.host in {"127.0.0.1", "localhost"}
    assert database_url.port == 15432
    target = Path(ROOT / "data" / "lesson25" / "admin-pool-recovery-tests.json").resolve()
    assert target.drive.lower() == "d:"
    assert not target.exists(), "Keep the previous single-case evidence; do not replay it"
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": "lesson25-admin-pool-real-regression-v1",
        "status": "running",
        "run_id": owner.run_id,
        "owned_schema": owner.schema,
        "paid_provider_requests": 0,
        "public_writes": 0,
        "rag_phases_replayed": 0,
        "scope": "one owned schema; one owned proxy -> existing real loopback PG15432",
    }

    def save():
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    result["public_ledger_before"] = public_ledger_snapshot(settings)
    save()
    started, connection_events = perf_counter(), []
    proxy, engine, schema_created = None, None, False
    try:
        with TCPFaultProxy(database_url.host, database_url.port) as proxy:
            configured = settings.model_copy(
                update={
                    "database_url": SecretStr(
                        database_url.set(port=proxy.port).render_as_string(hide_password=False)
                    )
                }
            )
            engine = create_administration_engine(configured)

            def connected(dbapi_connection, connection_record):
                connection_events.append(1)

            event.listen(engine, "connect", connected)
            with engine.begin() as connection:
                connection.execute(text("SET LOCAL statement_timeout = 5000"))
                existing = connection.execute(
                    text(
                        "SELECT count(*) FROM information_schema.schemata WHERE schema_name=:name"
                    ),
                    {"name": owner.schema},
                ).scalar_one()
                assert existing == 0, "Refuse a pre-existing schema; this test never owns it"
                connection.execute(text(f'CREATE SCHEMA "{owner.schema}" AUTHORIZATION docmind'))
            schema_created = True
            result["connect_events_before_fault"] = len(connection_events)
            assert len(connection_events) == 1
            proxy.arm()
            result["proxy_fault"] = proxy.snapshot()
            assert result["proxy_fault"]["cut_pairs"] == 1
            proxy.recover()
            # This must use the same Engine/pool, whose only old connection was just cut.
            with engine.begin() as connection:
                connection.execute(text("SET LOCAL statement_timeout = 5000"))
                connection.execute(text(f'DROP SCHEMA "{owner.schema}" CASCADE'))
            result["connect_events_after_recovery"] = len(connection_events)
            assert len(connection_events) == 2
            with engine.connect() as connection:
                result["schema_absent_after_same_engine_drop"] = (
                    connection.execute(
                        text(
                            "SELECT count(*) FROM information_schema.schemata "
                            "WHERE schema_name=:name"
                        ),
                        {"name": owner.schema},
                    ).scalar_one()
                    == 0
                )
            assert result["schema_absent_after_same_engine_drop"]
            result["proxy_recovered"] = proxy.snapshot()
            engine.dispose()
            engine = None
        result["proxy_closed"] = proxy.snapshot()
        result["actual_proxy_threads_closed"] = (
            not proxy.acceptor.is_alive()
            and not proxy.snapshot()["active_workers"]
            and not proxy.snapshot()["active_pairs"]
        )
        assert result["actual_proxy_threads_closed"]
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", error_category=type(error).__name__)
        raise
    finally:
        if engine is not None:
            engine.dispose()
        # A fresh direct admin connection cleans only this test's fenced unique schema.
        cleanup = create_administration_engine(settings)
        try:
            owner.guard()
            if schema_created:
                with cleanup.begin() as connection:
                    connection.execute(text("SET LOCAL statement_timeout = 5000"))
                    connection.execute(text(f'DROP SCHEMA IF EXISTS "{owner.schema}" CASCADE'))
            with cleanup.connect() as connection:
                result["schema_absent_after_independent_cleanup_readback"] = (
                    connection.execute(
                        text(
                            "SELECT count(*) FROM information_schema.schemata "
                            "WHERE schema_name=:name"
                        ),
                        {"name": owner.schema},
                    ).scalar_one()
                    == 0
                )
        except Exception as error:
            result.update(status="failed", cleanup_error_category=type(error).__name__)
            raise
        finally:
            cleanup.dispose()
            result["public_ledger_after"] = public_ledger_snapshot(settings)
            result["public_ledger_unchanged"] = (
                result["public_ledger_before"] == result["public_ledger_after"]
            )
            result["seconds"] = perf_counter() - started
            if not result["public_ledger_unchanged"]:
                result["status"] = "failed"
            save()
    assert result["schema_absent_after_independent_cleanup_readback"]
    assert result["public_ledger_unchanged"]
