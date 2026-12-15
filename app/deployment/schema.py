"""Read-only schema and effective application-role compatibility checks."""

from functools import lru_cache
from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import text


class SchemaCompatibilityError(RuntimeError):
    """Only a fixed code may leave the compatibility boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@lru_cache(maxsize=1)
def expected_heads() -> frozenset[str]:
    root = Path(__file__).resolve().parents[2]
    config = Config()
    config.set_main_option("script_location", str(root / "migrations"))
    return frozenset(ScriptDirectory.from_config(config).get_heads())


def required_privileges(settings=None) -> dict[str, str]:
    """Privileges used by current routes/workers, never broad ALL/DDL grants.

    Identity enrollment is administrative CLI work. Sources and ledgers are retained;
    lifecycle deletion is logical. Only resumable ingestion embedding rows are deleted.
    """
    privileges = {}

    def add(names, operations):
        for name in names.split():
            for operation in operations.split():
                privileges[name + ":" + operation] = operation

    add(
        "organizations principals organization_memberships "
        "ingestion_jobs ingestion_job_events ingestion_attempts",
        "SELECT",
    )
    add(
        "document_contents chunk_sets document_chunks document_lifecycle_events",
        "SELECT INSERT",
    )
    add(
        "knowledge_bases knowledge_base_memberships documents document_series document_revisions "
        "document_lifecycles document_maintenance_jobs",
        "SELECT INSERT UPDATE",
    )
    if settings is None or settings.vector_enabled:
        add("vector_indexes", "SELECT INSERT UPDATE")
        add("vector_points", "SELECT INSERT")
    if settings is None or settings.keyword_enabled:
        add("keyword_indexes", "SELECT INSERT UPDATE")
    if settings is None or any(
        (settings.vector_enabled, settings.retrieval_enabled, settings.generation_enabled)
    ):
        add("model_calls", "SELECT INSERT UPDATE")
    if settings is None or settings.ingestion_enabled:
        add(
            "ingestion_jobs ingestion_outbox ingestion_attempts ingestion_idempotency",
            "SELECT INSERT UPDATE",
        )
        add("ingestion_job_events", "SELECT INSERT")
        add("ingestion_embeddings", "SELECT INSERT DELETE")
    return privileges


def check_schema(database, settings=None) -> None:
    """Use the actual application connection, without granting or mutating anything.

    The transaction is read only, with bounded SQL/lock waits. No row bodies are read.
    An injected adapter without a SQLAlchemy engine retains its own check contract.
    """
    engine = getattr(database, "engine", None)
    if engine is None:
        check = getattr(database, "check", None)
        if check is not None:
            check()
        return
    if engine.dialect.name != "postgresql":
        raise SchemaCompatibilityError("database_driver_incompatible")
    try:
        with engine.connect() as connection, connection.begin():
            connection.execute(text("SET TRANSACTION READ ONLY"))
            connection.execute(text("SET LOCAL statement_timeout = '1500ms'"))
            connection.execute(text("SET LOCAL lock_timeout = '1000ms'"))
            actual = frozenset(MigrationContext.configure(connection).get_current_heads())
            if actual != expected_heads():
                raise SchemaCompatibilityError("database_schema_incompatible")
            # Check the effective role and the search_path used by business requests.
            # Privilege names are separate: PostgreSQL's comma form means ANY, not ALL.
            needed = required_privileges(settings)
            pairs = [key.split(":") for key in sorted(needed)]
            permitted = connection.scalar(
                text(
                    "SELECT bool_and(has_table_privilege(current_user, t, p)) "
                    "FROM unnest(CAST(:tables AS text[]), CAST(:privileges AS text[])) AS r(t, p)"
                ),
                {"tables": [pair[0] for pair in pairs], "privileges": [pair[1] for pair in pairs]},
            )
            if permitted is not True:
                raise SchemaCompatibilityError("database_permissions_incompatible")
    except SchemaCompatibilityError:
        raise
    except Exception:
        raise SchemaCompatibilityError("database_unavailable") from None
