"""Financial gauges, internal carriers, and actual PG least-privilege boundaries."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.config import Settings
from app.observability.ledger_exporter import LedgerSnapshot, budget_month, read_snapshot
from app.observability.propagation import DurableTraceContext, _context
from scripts.provision_observability_ledger import (
    OWNERSHIP_MARKER,
    initialize_credentials,
    provision,
)


def test_carriers_are_strict_private_and_missing_history_remains_empty():
    valid = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    assert _context((valid, valid)) == DurableTraceContext(valid, valid)
    assert _context(None).links == ()
    for invalid in (
        None,
        "",
        valid.upper(),
        valid + "\n",
        "01" + valid[2:],
        "00-" + "0" * 32 + "-" + "b" * 16 + "-01",
    ):
        assert _context((invalid, invalid)) == DurableTraceContext()
    from app.documents.lifecycle_models import DocumentMaintenanceInfo
    from app.ingestion.models import IngestionAttemptInfo, IngestionJobInfo, JobSnapshot

    for model in (DocumentMaintenanceInfo, IngestionAttemptInfo, IngestionJobInfo):
        assert not {"telemetry_parent", "telemetry_link"} & model.model_fields.keys()
    assert not {"telemetry_parent", "telemetry_link"} & JobSnapshot.__dataclass_fields__.keys()


def test_gauges_can_fall_on_release_and_failure_keeps_last_snapshot():
    class Runtime:
        def __init__(self):
            self.callbacks = {}

        def register_gauge(self, name, callback):
            self.callbacks[name] = callback

    runtime = Runtime()
    snapshot = LedgerSnapshot(runtime)
    row = {"operation": "embedding", "status": "reserved", "calls": 1, "amount_micro_cny": 123}
    snapshot.update([row], budget_month())
    assert sum(value for value, _ in snapshot.cost()) == 123
    snapshot.update([], budget_month())
    assert sum(value for value, _ in snapshot.cost()) == 0
    snapshot.update([row], budget_month())
    snapshot.failed()
    assert list(snapshot.success()) == [(0, {})]
    assert sum(value for value, _ in snapshot.cost()) == 123
    assert all(set(attrs) == {"operation", "fee_state"} for _, attrs in snapshot.cost())
    snapshot.update([row], "1999-01")
    assert sum(value for value, _ in snapshot.cost()) == 0
    assert list(snapshot.success()) == [(0, {})]


def test_credential_initialization_is_idempotent_and_preserves_unrelated_values(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# retained\nOTHER=unchanged\n", encoding="utf-8")
    first = initialize_credentials(path)
    assert initialize_credentials(path) == first
    content = path.read_text(encoding="utf-8")
    assert "# retained\nOTHER=unchanged\n" in content
    assert content.count("DOCMIND_OBSERVABILITY_LEDGER_PASSWORD=") == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_downgrade_rejects_retained_context_before_any_schema_mutation(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "versions"
        / "0014_observability_context.py"
    )
    specification = importlib.util.spec_from_file_location("observability_migration_test", path)
    migration = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(migration)
    mutations = []

    class Connection:
        def scalar(self, statement):
            source = str(statement)
            assert "ingestion_attempts" in source
            assert "document_maintenance_jobs" in source
            assert "telemetry_parent IS NOT NULL OR telemetry_link IS NOT NULL" in source
            return True

    monkeypatch.setattr(migration.op, "get_bind", lambda: Connection())
    monkeypatch.setattr(migration.op, "execute", lambda *args: mutations.append(args))
    monkeypatch.setattr(migration.op, "drop_column", lambda *args: mutations.append(args))
    with pytest.raises(RuntimeError, match="would_discard_evidence"):
        migration.downgrade()
    assert mutations == []


@pytest.fixture(scope="module")
def ledger_pg():
    settings = Settings()
    if settings.database_url is None or settings.postgres_admin_password is None:
        pytest.skip("Real isolated PG requires configured local administration")
    base = make_url(settings.database_url.get_secret_value())
    admin = base.set(
        drivername="postgresql",
        username="docmind_admin",
        password=settings.postgres_admin_password.get_secret_value(),
    )
    suffix = uuid4().hex
    database, role = "docmind_l23_" + suffix, "observer_l23_" + suffix
    password = uuid4().hex + uuid4().hex
    with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as control:
        control.execute(
            sql.SQL("CREATE DATABASE {} OWNER docmind").format(sql.Identifier(database))
        )
        try:
            isolated_admin = admin.set(database=database)
            engine = create_engine(base.set(database=database))
            try:
                config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
                with engine.begin() as connection:
                    config.attributes["connection"] = connection
                    command.upgrade(config, "0013_document_lifecycle")
                    old_columns = connection.execute(
                        text("""
                        SELECT table_name, column_name, data_type, is_nullable
                        FROM information_schema.columns
                        WHERE table_schema='public' ORDER BY table_name, ordinal_position
                    """)
                    ).all()
                    command.upgrade(config, "head")
                    new_columns = connection.execute(
                        text("""
                        SELECT table_name, column_name, data_type, is_nullable
                        FROM information_schema.columns
                        WHERE table_schema='public' AND table_name != 'observability_model_usage'
                        ORDER BY table_name, ordinal_position
                    """)
                    ).all()
                    assert all(row in new_columns for row in old_columns)
                    assert len(new_columns) == len(old_columns) + 4
                    # A legacy/empty deployment may still roll back safely.
                    command.downgrade(config, "0013_document_lifecycle")
                    rolled_back = connection.execute(
                        text("""
                        SELECT table_name, column_name, data_type, is_nullable
                        FROM information_schema.columns
                        WHERE table_schema='public' ORDER BY table_name, ordinal_position
                    """)
                    ).all()
                    assert rolled_back == old_columns
                    command.upgrade(config, "head")
                with psycopg.connect(isolated_admin.render_as_string(hide_password=False)) as owner:
                    provision(owner, password, role=role)
                    provision(owner, password, role=role)
                observer = base.set(database=database, username=role, password=password)
                yield engine, observer, isolated_admin, role
            finally:
                engine.dispose()
        finally:
            # Only generated test database/role; never terminate other project processes.
            control.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )
            control.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))


def test_actual_pg_projection_and_observer_privileges(ledger_pg):
    engine, observer_url, admin_url, role = ledger_pg
    month = budget_month()
    with engine.begin() as connection:
        for operation, state, cost, tokens in (
            ("embedding", "reserved", 100, None),
            ("embedding", "reserved", 200, None),
            ("generation", "succeeded", 50, 25),
            ("rerank", "uncertain", 20, None),
        ):
            connection.execute(
                text("""
                INSERT INTO model_calls (id, job_id, budget_month, model, operation,
                    profile_sha256, status, amount_micro_cny, reserved_tokens, reported_tokens,
                    details, created_at)
                VALUES (:id, :job, :month, 'private-model', :operation, :profile,
                    :state, :cost, 42, :tokens, '{"private":"never project"}', :created)
            """),
                {
                    "id": uuid4(),
                    "job": uuid4(),
                    "month": month,
                    "operation": operation,
                    "profile": "a" * 64,
                    "state": state,
                    "cost": cost,
                    "tokens": tokens,
                    "created": datetime.now(UTC),
                },
            )
    observer_engine = create_engine(observer_url)
    try:
        rows = read_snapshot(observer_engine, month)
        assert sum(row["amount_micro_cny"] for row in rows) == 370
        assert sum(row["reported_tokens"] for row in rows) == 25
        assert sum(row["calls"] for row in rows) == 4
        assert all(
            set(row) == {"operation", "status", "calls", "amount_micro_cny", "reported_tokens"}
            for row in rows
        )
        native_url = observer_url.set(drivername="postgresql").render_as_string(hide_password=False)
        with psycopg.connect(native_url, autocommit=True) as observer:
            assert observer.execute("SHOW default_transaction_read_only").fetchone() == ("on",)
            assert observer.execute("SHOW statement_timeout").fetchone() == ("5s",)
            for query in (
                "SELECT * FROM public.model_calls",
                "INSERT INTO public.model_calls SELECT * FROM public.model_calls WHERE false",
                "DELETE FROM public.model_calls WHERE false",
                "UPDATE public.observability_model_usage SET calls=0 WHERE false",
            ):
                with pytest.raises(psycopg.Error):
                    observer.execute(query)
            assert not observer.execute(
                "SELECT has_table_privilege(current_user, 'public.model_calls', 'SELECT')"
            ).fetchone()[0]
            assert not observer.execute(
                "SELECT has_table_privilege(current_user, 'public.model_calls', 'INSERT')"
            ).fetchone()[0]
        with psycopg.connect(admin_url.render_as_string(hide_password=False)) as owner:
            flags = owner.execute(
                """
                SELECT rolsuper, rolcreatedb, rolcreaterole,
                       rolinherit, rolreplication, rolbypassrls
                FROM pg_roles WHERE rolname=%s
            """,
                (role,),
            ).fetchone()
            assert flags == (False,) * 6
            assert owner.execute(
                "SELECT shobj_description(oid, 'pg_authid') FROM pg_roles WHERE rolname=%s",
                (role,),
            ).fetchone() == (OWNERSHIP_MARKER,)
    finally:
        observer_engine.dispose()


def test_existing_unowned_privileged_role_is_rejected_without_mutation(ledger_pg):
    _, _, admin_url, _ = ledger_pg
    unknown = "unowned_l23_" + uuid4().hex
    member_of = "member_l23_" + uuid4().hex
    with psycopg.connect(admin_url.render_as_string(hide_password=False), autocommit=True) as owner:
        owner.execute(
            sql.SQL("CREATE ROLE {} LOGIN CREATEDB CREATEROLE INHERIT").format(
                sql.Identifier(unknown)
            )
        )
        owner.execute(sql.SQL("CREATE ROLE {}").format(sql.Identifier(member_of)))
        try:
            owner.execute(
                sql.SQL("GRANT {} TO {}").format(sql.Identifier(member_of), sql.Identifier(unknown))
            )
            owner.execute(
                sql.SQL("GRANT SELECT ON model_calls TO {}").format(sql.Identifier(unknown))
            )

            def state():
                return owner.execute(
                    """
                    SELECT rolcreatedb, rolcreaterole, rolinherit,
                           shobj_description(oid, 'pg_authid'),
                           pg_has_role(rolname, %s, 'MEMBER'),
                           has_table_privilege(rolname, 'model_calls', 'SELECT')
                    FROM pg_roles WHERE rolname=%s
                """,
                    (member_of, unknown),
                ).fetchone()

            before = state()
            assert before == (True, True, True, None, True, True)
            with pytest.raises(ValueError, match="role_ownership_mismatch"):
                provision(owner, "x" * 64, role=unknown)
            assert state() == before
        finally:
            owner.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(unknown)))
            owner.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(unknown)))
            owner.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(member_of)))
