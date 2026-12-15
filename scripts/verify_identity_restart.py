"""Verify persistence of the project's local IdP without touching other services."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import httpx2
from dotenv import dotenv_values

from app.access.tokens import KeycloakTokenVerifier
from app.config import Settings
from app.evaluation.artifacts import read_json, write_json
from scripts.keycloak_demo import authorization_code_login

ROOT = Path(__file__).resolve().parents[1]


def keyset_digest(client, issuer):
    response = client.get(issuer + "/protocol/openid-connect/certs")
    response.raise_for_status()
    keys = response.json()["keys"]
    keys.sort(key=lambda entry: entry["kid"])
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def main():
    settings = Settings()
    if settings.oidc_issuer != "http://127.0.0.1:18080/realms/docmind":
        raise RuntimeError(
            "Restart verification is limited to the project loopback identity service"
        )
    directory = ROOT / "data/lesson17"
    bindings = read_json(directory / "demo-bindings.json")
    values = dotenv_values(ROOT / ".env")
    with httpx2.Client(timeout=5, trust_env=False, follow_redirects=False) as client:
        before = keyset_digest(client, settings.oidc_issuer)
        with (directory / "identity-restart.log").open("wb") as output:
            process = subprocess.run(
                ["docker", "compose", "restart", "keycloak-postgres", "keycloak"],
                cwd=ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if process.returncode:
            raise RuntimeError("Project identity-service restart failed; inspect its D-drive log")
        deadline = time.monotonic() + 90
        while True:
            try:
                ready = client.get("http://127.0.0.1:19090/health/ready")
                if ready.status_code == 200 and ready.json()["status"] == "UP":
                    break
            except (httpx2.HTTPError, ValueError, KeyError):
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("Project identity services did not become ready after restart")
            time.sleep(0.5)
        after = keyset_digest(client, settings.oidc_issuer)
        if before != after:
            raise RuntimeError("The persisted identity-service signing keys changed unexpectedly")
    tokens = authorization_code_login(
        "dm-admin", values["DOCMIND_DEMO_ADMIN_PASSWORD"], issuer=settings.oidc_issuer
    )
    verifier = KeycloakTokenVerifier(settings)
    try:
        identity = verifier.verify(tokens["access_token"])
    finally:
        verifier.close()
    if identity.subject != bindings["users"]["admin"]["subject"]:
        raise RuntimeError("The persisted identity-service account binding changed unexpectedly")
    result = {
        "status": "verified",
        "services_restarted": ["keycloak-postgres", "keycloak"],
        "signing_keys_unchanged": True,
        "keyset_sha256": after,
        "realm_and_client_persisted": True,
        "same_user_can_login_again": True,
        "access_token_verified": True,
        "tokens_persisted": False,
        "new_model_calls": 0,
    }
    write_json(directory / "identity-restart-verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
