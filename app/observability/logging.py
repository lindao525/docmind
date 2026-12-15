"""NDJSON only: standard logging messages and exception text are never rendered."""

import json
import logging
import os
import threading
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

from app.observability.privacy import EVENTS, safe_attributes

_lock = threading.RLock()
_handler = None
_references = 0
_pid = None
_log_instance_id = None


class PrivacyFormatter(logging.Formatter):
    def format(self, record):
        # Never call record.getMessage(), repr(args), formatException or formatStack.
        event = (
            record.msg if record.name == "docmind.telemetry" and type(record.msg) is str else None
        )
        if event not in EVENTS:
            event = "runtime_error" if record.levelno >= logging.ERROR else "runtime_notice"
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": logging.getLevelName(record.levelno)
            if record.levelno in (10, 20, 30, 40, 50)
            else "INFO",
            "event": event,
            "logger": "application" if record.name == "docmind.telemetry" else "runtime",
        }
        from app.observability.core import current_request_id, current_span_reference

        request_id = current_request_id()
        if request_id is not None:
            payload["request_id"] = str(request_id)
        reference = current_span_reference()
        if reference:
            payload.update(reference)
        values = getattr(record, "telemetry_attributes", {})
        if type(values) is dict:
            payload.update(safe_attributes(values))
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def checked_log_directory(value) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    # Container deployment uses a verified Compose bind under /opt/docmind/data; local paths
    # must stay on D:. No C: fallback is permitted when the requested path is invalid.
    if os.name == "nt":
        if path.drive.lower() != "d:":
            raise ValueError("observability_log_directory_requires_d_drive")
    elif path != Path("/opt/docmind/data/observability/logs"):
        raise ValueError("observability_log_directory_requires_data_bind")
    path.mkdir(parents=True, exist_ok=True)
    return path


def retain_logging(directory, *, max_bytes=5 * 1024 * 1024, backups=2):
    global _handler, _references, _pid, _log_instance_id
    with _lock:
        if _pid != os.getpid():
            if _handler is not None:
                _handler.close()
            _handler, _references, _pid = None, 0, os.getpid()
            # Separate containers frequently share PID 1 and the same host bind.
            # Generate after PID/fork detection, and retain across logging owners.
            _log_instance_id = uuid4().hex
        path = checked_log_directory(directory)
        if _handler is None:
            _handler = RotatingFileHandler(
                path / f"docmind-{_pid}-{_log_instance_id}.ndjson",
                maxBytes=max_bytes,
                backupCount=backups,
                encoding="utf-8",
                delay=False,
            )
            _handler.setFormatter(PrivacyFormatter())
            root = logging.getLogger()
            for handler in tuple(root.handlers):
                root.removeHandler(handler)
            root.addHandler(_handler)
            root.setLevel(logging.INFO)
            # Existing uvicorn, requests and SQL loggers must not bypass the safe
            # formatter through a preconfigured handler or exception formatter.
            for logger in tuple(logging.Logger.manager.loggerDict.values()):
                if isinstance(logger, logging.Logger):
                    for handler in tuple(logger.handlers):
                        logger.removeHandler(handler)
                    logger.propagate = True
            logging.raiseExceptions = False
        _references += 1
    return _handler


def release_logging():
    global _handler, _references
    with _lock:
        _references = max(0, _references - 1)
        if not _references and _handler is not None:
            logging.getLogger().removeHandler(_handler)
            _handler.close()
            _handler = None
            # Suppress logging.lastResort's unsafe raw-message fallback after shutdown.
            logging.getLogger().addHandler(logging.NullHandler())
