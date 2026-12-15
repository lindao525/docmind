"""One dedicated process publishes the current Beijing-month PostgreSQL ledger.

Financial totals are observable gauges: a reserved amount may legitimately fall
when a no-charge call is released. API/worker processes never publish these totals.
"""

import signal
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine, text

from app.config import Settings
from app.observability import (
    close_runtime,
    emit_event,
    operation,
    retain_runtime,
    telemetry_scope,
)

SERVICE = "docmind-ledger-exporter"
FEE_STATES = ("reserved", "succeeded", "uncertain")
MODEL_OPERATIONS = frozenset({"embedding", "generation", "rerank", "tokenize", "rewrite", "query"})


def budget_month() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m")


class LedgerSnapshot:
    """Callbacks only read an in-memory snapshot; SDK collection never queries PG."""

    def __init__(self, runtime):
        self._lock = threading.Lock()
        self._values = {}
        self._month = None
        self._last_success = None
        self._started = time.monotonic()
        self._success = False
        runtime.register_gauge("ledger_cost_micro_cny", self.cost)
        runtime.register_gauge("ledger_calls", self.calls)
        runtime.register_gauge("ledger_snapshot_age", self.age)
        runtime.register_gauge("ledger_snapshot_success", self.success)

    def update(self, rows, month):
        values = {}
        for row in rows:
            state = row["status"]
            if state not in FEE_STATES:
                continue
            label = row["operation"]
            label = label if label in MODEL_OPERATIONS else "model.call"
            key = (label, state)
            amount, calls = values.get(key, (0, 0))
            values[key] = (amount + int(row["amount_micro_cny"]), calls + int(row["calls"]))
        with self._lock:
            self._values, self._month = values, month
            self._last_success, self._success = time.monotonic(), True

    def failed(self):
        with self._lock:
            self._success = False

    def _financial(self, index):
        with self._lock:
            values = dict(self._values) if self._month == budget_month() else {}
        # Explicit zeros remove old label values after releases/month rollover.
        for label in sorted(MODEL_OPERATIONS | {"model.call"}):
            for state in FEE_STATES:
                yield (
                    values.get((label, state), (0, 0))[index],
                    {"operation": label, "fee_state": state},
                )

    def cost(self):
        yield from self._financial(0)

    def calls(self):
        yield from self._financial(1)

    def age(self):
        with self._lock:
            age = time.monotonic() - (self._last_success or self._started)
        yield max(0.0, age), {}

    def success(self):
        with self._lock:
            success = self._success and self._month == budget_month()
        yield int(success), {}


def read_snapshot(engine, month):
    with engine.connect() as connection, connection.begin():
        connection.execute(text("SET TRANSACTION READ ONLY"))
        connection.execute(text("SET LOCAL statement_timeout = '5s'"))
        connection.execute(text("SET LOCAL lock_timeout = '2s'"))
        return list(
            connection.execute(
                text("""
            SELECT operation, status, calls, amount_micro_cny, reported_tokens
            FROM public.observability_model_usage WHERE budget_month = :month
        """),
                {"month": month},
            ).mappings()
        )


def run(settings: Settings, stop: threading.Event | None = None):
    if settings.observability_ledger_database_url is None:
        raise ValueError("observability_ledger_database_url_required")
    stop = stop or threading.Event()
    runtime = retain_runtime(settings, SERVICE)
    engine = None
    try:
        engine = create_engine(
            settings.observability_ledger_database_url.get_secret_value(),
            pool_size=1,
            max_overflow=0,
            pool_timeout=2,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
        )
        snapshot = LedgerSnapshot(runtime)
        while not stop.is_set():
            with telemetry_scope(runtime, root=True), operation("ledger.snapshot") as span:
                try:
                    month = budget_month()
                    snapshot.update(read_snapshot(engine, month), month)
                    span.set_outcome("ok")
                    emit_event("ledger_snapshot", outcome="ok")
                except Exception:
                    # Raw database errors can contain credentials/SQL: never format them.
                    snapshot.failed()
                    span.set_outcome("error")
                    emit_event("ledger_snapshot", outcome="error", error_category="database")
            stop.wait(settings.observability_ledger_snapshot_interval_seconds)
    finally:
        if engine is not None:
            engine.dispose()
        close_runtime(settings, SERVICE)


def main():
    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, name), lambda *_: stop.set())
    # Only explicitly passed process environment; do not load business .env credentials.
    try:
        run(Settings(_env_file=None), stop)
    except Exception:
        raise SystemExit("ledger_exporter_start_failed") from None


if __name__ == "__main__":
    main()
