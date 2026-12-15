"""Release source contracts: render Compose without starting or contacting services."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "deploy" / "release"


@pytest.fixture(scope="module")
def compositions():
    if not shutil.which("docker"):
        pytest.skip("Docker Compose is required to validate release composition")
    values = {}
    for lab in (False, True):
        command = [
            "docker",
            "compose",
            "--env-file",
            os.devnull,
            "-f",
            str(RELEASE / "compose.yaml"),
        ]
        if lab:
            command += ["-f", str(RELEASE / "compose.lab.yaml")]
        command += ["config", "--no-interpolate", "--no-path-resolution", "--format", "json"]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=45)
        assert result.returncode == 0, result.stderr
        values[lab] = json.loads(result.stdout)
        # Compose preserves merged environment entries as KEY=value under --no-interpolate.
        for service in values[lab]["services"].values():
            environment = service.get("environment", {})
            if isinstance(environment, list):
                service["environment"] = {
                    entry.partition("=")[0]: entry.partition("=")[2] if "=" in entry else None
                    for entry in environment
                }
    return values


def test_complete_architecture_and_isolation(compositions):
    required = {
        "postgres",
        "objects",
        "qdrant",
        "opensearch",
        "redis",
        "resource-control",
        "answer-cache",
        "keycloak-postgres",
        "keycloak",
        "api",
        "frontend",
        "migrate",
        "ingestion-worker",
        "ingestion-dispatcher",
        "maintenance-worker",
        "ledger-exporter",
        "otel-privacy-gateway",
        "otel-collector",
        "tempo",
        "prometheus",
        "grafana",
    }
    config = compositions[False]
    assert set(config["services"]) == required
    assert not config.get("volumes"), "Release data must use explicit host bind mounts"
    for name, service in config["services"].items():
        assert service["mem_limit"] and service["cpus"] and service["pids_limit"], name
        for volume in service.get("volumes", []):
            assert volume["type"] == "bind", (name, volume)
            assert not volume["bind"]["create_host_path"], (name, volume)
            if not volume.get("read_only"):
                assert volume["source"].startswith("${DOCMIND_DATA_ROOT:"), (name, volume)
        if name != "frontend":
            assert not service.get("ports"), name


def test_app_runtime_is_bounded_and_migrations_are_explicit(compositions):
    services = compositions[False]["services"]
    names = (
        "api",
        "frontend",
        "ingestion-worker",
        "ingestion-dispatcher",
        "maintenance-worker",
        "migrate",
    )
    for name in names:
        service = services[name]
        assert service["user"] == "10001:10001"
        assert service["read_only"] is True
        assert "ALL" in service["cap_drop"]
        assert service["tmpfs"]
        assert "no-new-privileges:true" in service["security_opt"]
    assert services["migrate"]["command"] == ["alembic", "upgrade", "head"]
    assert services["api"]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert "--no-proxy-headers" in services["api"]["command"]
    assert "health/live" in " ".join(services["api"]["healthcheck"]["test"])
    assert services["api"]["environment"]["DOCMIND_ACCESS_MODE"] == "oidc"


def test_third_party_images_are_pinned_and_context_is_explicit(compositions):
    for name, service in compositions[False]["services"].items():
        if "build" not in service:
            assert re.search(r"@sha256:[a-f0-9]{64}$", service["image"]), name
    api = (RELEASE / "Dockerfile.api").read_text(encoding="utf-8")
    frontend = (RELEASE / "Dockerfile.frontend").read_text(encoding="utf-8")
    assert "uv sync --locked --no-dev" in api
    assert "COPY migrations ./migrations" in api and "COPY alembic.ini" in api
    assert "COPY . " not in api and "COPY . " not in frontend
    assert "npm ci --ignore-scripts" in frontend
    for line in (api + "\n" + frontend).splitlines():
        if line.startswith("FROM "):
            assert re.search(r"@sha256:[a-f0-9]{64}(?: AS \w+)?$", line), line


def test_lab_port_override_does_not_leave_production_listener(compositions):
    services = compositions[True]["services"]
    assert len(services["frontend"]["ports"]) == 1
    for service in services.values():
        for port in service.get("ports", []):
            if isinstance(port, str):
                assert port.startswith("127.0.0.1:"), port
            else:
                assert port["host_ip"] == "127.0.0.1", port
    assert services["api"]["environment"]["DOCMIND_OIDC_ALLOW_LOOPBACK_HTTP"] == "true"
    assert services["frontend"]["environment"]["DOCMIND_EDGE_MODE"] == "lab"
    assert services["keycloak"]["environment"].get("KC_HTTPS_CERTIFICATE_FILE") is None


def test_api_proxy_is_allowlisted_and_stream_safe():
    nginx = (RELEASE / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_pass_request_headers off;" in nginx
    assert "proxy_set_header Authorization $http_authorization;" in nginx
    assert "proxy_set_header X-Request-ID $request_id;" in nginx
    assert "map $upstream_http_x_request_id $docmind_request_id" in nginx
    assert "add_header X-Request-ID $docmind_request_id always;" in nginx
    assert "proxy_intercept_errors off;" in nginx
    assert "location ^~ /api/" in nginx and "proxy_pass http://docmind_api;" in nginx
    assert "proxy_buffering off;" in nginx and "proxy_request_buffering off;" in nginx
    assert "proxy_cache off;" in nginx and "proxy_read_timeout 300s;" in nginx
    assert "proxy_next_upstream off;" in nginx
    assert "try_files $uri $uri/ /index.html;" in nginx
    assert "${DOCMIND_ISSUER_ORIGIN}" in nginx


def test_runtime_identity_and_lab_jwks_transport_are_separate(compositions):
    frontend = (RELEASE / "Dockerfile.frontend").read_text(encoding="utf-8")
    assert "VITE_OIDC_ISSUER" not in frontend and "VITE_OIDC_CLIENT_ID" not in frontend
    assert "npm run build -- --outDir /opt/frontend-dist" in frontend
    base = compositions[False]["services"]
    lab = compositions[True]["services"]
    assert set(base["frontend"]["build"]["args"]) == {"SOURCE_REVISION", "SOURCE_URL"}
    assert base["api"]["environment"]["DOCMIND_OIDC_JWKS_URL"] == "${DOCMIND_OIDC_JWKS_URL:-}"
    assert lab["api"]["environment"]["DOCMIND_OIDC_JWKS_URL"] == (
        "http://keycloak:8080/realms/docmind/protocol/openid-connect/certs"
    )
    assert lab["api"]["environment"]["DOCMIND_OIDC_ISSUER"] == (
        "${DOCMIND_OIDC_ISSUER:?Initialize the isolated release environment first}"
    )


def test_lab_only_ingress_reaches_host_while_dispatcher_stays_idle_and_live(compositions):
    lab = compositions[True]
    services = lab["services"]
    assert lab["networks"]["default"]["internal"] is True
    assert lab["networks"]["edge"]["internal"] is False
    assert set(services["frontend"]["networks"]) == {"default", "edge"}
    for name, service in services.items():
        if name == "frontend":
            assert service["ports"] == ["127.0.0.1:${DOCMIND_LAB_PORT:-28000}:8443"]
            assert service["environment"]["DOCMIND_EDGE_PORT"] == "8443"
            continue
        assert set(service["networks"]) == {"default"}, name
        assert not service.get("ports"), name
    assert services["api"]["environment"]["DOCMIND_INGESTION_ENABLED"] == "false"
    assert services["api"]["environment"]["DOCMIND_GENERATION_ENABLED"] == "false"
    assert services["ingestion-worker"]["environment"]["DOCMIND_INGESTION_ENABLED"] == "false"
    assert services["ingestion-dispatcher"]["environment"]["DOCMIND_INGESTION_ENABLED"] == "true"
    nginx = (RELEASE / "nginx.conf").read_text(encoding="utf-8")
    public_server = nginx.split("listen ${DOCMIND_LISTEN};", 1)[1]
    for probe in ("live", "ready"):
        location = re.search(
            r"location = /health/" + probe + r" \{(.*?)\n        \}", public_server, re.DOTALL
        )
        assert location is not None
        directives = location.group(1)
        assert f"proxy_pass http://docmind_api/health/{probe};" in directives
        assert "proxy_intercept_errors off;" in directives
        assert "try_files" not in directives and "no-store" in directives
    entrypoint = (RELEASE / "frontend-entrypoint.sh").read_text(encoding="utf-8")
    lab_mode = entrypoint.split("  lab)\n", 1)[1].split("\n    ;;\n", 1)[0]
    assert 'DOCMIND_LISTEN="$DOCMIND_EDGE_PORT"' in lab_mode
    assert "ssl" not in lab_mode


def test_lab_opensearch_uses_owned_configuration_without_replacing_other_mounts(compositions):
    target = "/usr/share/opensearch/config/opensearch.yml"
    base = compositions[False]["services"]["opensearch"]["volumes"]
    lab = compositions[True]["services"]["opensearch"]["volumes"]
    base_by_target = {volume["target"]: volume for volume in base}
    lab_by_target = {volume["target"]: volume for volume in lab}
    assert len(lab) == len(lab_by_target) == len(base)
    assert base_by_target[target]["source"] == "../../deploy/opensearch/opensearch.yml"
    assert lab_by_target[target] == {
        "type": "bind",
        "source": (
            "${DOCMIND_DATA_ROOT:?Initialize the isolated release environment first}"
            "/opensearch/opensearch.yml"
        ),
        "target": target,
        "read_only": True,
        "bind": {"create_host_path": False},
    }
    assert {key: value for key, value in lab_by_target.items() if key != target} == {
        key: value for key, value in base_by_target.items() if key != target
    }


def test_native_upstream_dns_refresh_preserves_routes_and_production_tls():
    nginx = (RELEASE / "nginx.conf").read_text(encoding="utf-8")
    entrypoint = (RELEASE / "frontend-entrypoint.sh").read_text(encoding="utf-8")
    assert "resolver 127.0.0.11 valid=5s ipv6=off;" in nginx
    assert "resolver_timeout 2s;" in nginx
    assert "zone docmind_api 64k;" in nginx and "server api:8000 resolve;" in nginx
    assert "zone docmind_keycloak 64k;" in nginx
    assert "server ${DOCMIND_KEYCLOAK_ADDRESS} resolve;" in nginx
    assert "proxy_pass http://docmind_api;" in nginx
    assert "proxy_pass http://docmind_api/;" not in nginx
    for probe in ("live", "ready"):
        assert f"proxy_pass http://docmind_api/health/{probe};" in nginx
    assert "proxy_pass ${DOCMIND_KEYCLOAK_UPSTREAM};" in nginx
    assert "${DOCMIND_KEYCLOAK_ADDRESS}" in entrypoint.split("envsubst", 1)[1]
    for scheme, port in (("http", "8080"), ("https", "8443")):
        assert f"DOCMIND_KEYCLOAK_UPSTREAM='{scheme}://docmind_keycloak'" in entrypoint
        assert f"DOCMIND_KEYCLOAK_ADDRESS='keycloak:{port}'" in entrypoint
    assert "proxy_ssl_verify on; proxy_ssl_server_name on;" in entrypoint
    assert "proxy_ssl_trusted_certificate /etc/ssl/cert.pem;" in entrypoint
    assert "proxy_ssl_name ${DOCMIND_KEYCLOAK_HOST};" in nginx
    assert "proxy_next_upstream off;" in nginx
