"""Real HTTP verification across application and optional project service restarts."""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.database import Database
from app.object_store import ObjectStoreError, S3ObjectStore

root = Path(__file__).resolve().parents[1]


def wait_for_storage():
    settings = Settings()
    database = Database.for_local_cli(settings)
    objects = S3ObjectStore(settings)
    try:
        deadline = time.monotonic() + 45
        while True:
            try:
                database.check()
                objects.check()
                return
            except (SQLAlchemyError, ObjectStoreError):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Storage did not become ready; check services and migrations"
                    ) from None
                time.sleep(0.5)
    finally:
        database.close()
        objects.close()


@contextmanager
def server(startup_timeout_seconds=20):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    log_directory = root / "data" / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix="api-verification-", suffix=".log", dir=log_directory, delete=False
    ) as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=root,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + startup_timeout_seconds
            while True:
                try:
                    with urlopen(base + "/ready", timeout=1) as response:
                        assert response.status == 200
                    break
                except (URLError, TimeoutError):
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Verification API failed to start; diagnostics: {log.name}"
                        ) from None
                    time.sleep(0.1)
            yield base
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def read(base, path):
    with urlopen(base + path, timeout=15) as response:
        assert response.status == 200
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart-services", action="store_true")
    args = parser.parse_args()
    wait_for_storage()
    original = (root / "examples/expense-policy.md").read_bytes()
    boundary = "docmind-persistence-verification"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="expense-policy.md"\r\nContent-Type: text/markdown\r\n\r\n'
        ).encode()
        + original
        + f"\r\n--{boundary}--\r\n".encode()
    )
    with server() as base:
        request = Request(
            base + "/api/v1/documents",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urlopen(request, timeout=15) as response:
            assert response.status == 201
            metadata = json.load(response)
        document_id = metadata["id"]
        prefix = f"/api/v1/documents/{document_id}"
        assert metadata["status"] == "parsed" and metadata["persisted"] is True
        assert read(base, prefix + "/original") == original
        content = json.loads(read(base, prefix + "/content"))
        assert content["text"] == original.decode("utf-8-sig").replace("\r\n", "\n").replace(
            "\r", "\n"
        )
    if args.restart_services:
        result = subprocess.run(
            ["docker", "compose", "restart", "postgres", "objects"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError("Project service restart failed; inspect Docker service state")
    wait_for_storage()
    with server() as base:
        recovered = json.loads(read(base, prefix))
        assert recovered == metadata
        assert json.loads(read(base, prefix + "/content")) == content
        assert read(base, prefix + "/original") == original
    report = {
        "document_id": document_id,
        "http_create_status": 201,
        "size_bytes": len(original),
        "char_count": metadata["char_count"],
        "original_sha256": sha256(original).hexdigest(),
        "application_restarted": True,
        "storage_services_restarted": args.restart_services,
        "metadata_unchanged": True,
        "full_text_unchanged": True,
        "original_bytes_unchanged": True,
    }
    output = root / "data" / "lesson03-verification.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    print("Verification API processes stopped. Development data and storage services retained.")


if __name__ == "__main__":
    main()
