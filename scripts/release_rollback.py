"""Image-only rollback for reviewed, immutable images in one owned local release lab.

No build, pull, migration, database downgrade, volume deletion or network mutation.
An exact JSON readiness gate rejects a 200 SPA response. Any unsuccessful rollout
restores the previously verified ImageIDs and probes readiness again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values
from urllib3.exceptions import HTTPError

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from scripts.release_backup import (  # noqa: E402
    LAB_ROOT,
    BackupError,
    canonical,
    command,
    compose,
    contained,
    inventory,
    load_owner,
    sha,
    utc,
)
from scripts.release_environment import _save, compose_command  # noqa: E402

COMPONENTS = frozenset({
    "api", "frontend", "ingestion-worker", "ingestion-dispatcher", "maintenance-worker",
    "ledger-exporter",
})
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
DIGEST_REFERENCE = re.compile(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}")
MAX_JSON = 1024 * 1024


class RollbackError(BackupError):
    """Stable, credential-free operator error."""


def read_json(path: Path) -> dict:
    path = contained(path, LAB_ROOT)
    if path.stat().st_size > MAX_JSON:
        raise RollbackError("rollback_json_size_limit")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise RollbackError("rollback_json_object_required")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def binding(owner_path: Path, owner: dict) -> dict:
    values = dotenv_values(owner["env_file"], interpolate=False)
    configuration = json.loads(compose(owner, "config", "--format", "json"))
    return {
        "owner_sha256": sha(owner_path), "environment_sha256": owner["env_sha256"],
        "source_revision": values["DOCMIND_SOURCE_REVISION"],
        "source_url": values["DOCMIND_SOURCE_URL"],
        "compose_sha256": {file: sha(Path(file)) for file in owner["compose_files"]},
        "resolved_config_sha256": hashlib.sha256(canonical(configuration)).hexdigest(),
    }


def actual_schema(containers: dict) -> list[str]:
    postgres = containers.get("postgres")
    if not postgres or not postgres["State"]["Running"]:
        raise RollbackError("rollback_requires_running_owned_postgres")
    result = command([
        "docker", "exec", postgres["Id"], "psql", "-X", "-v", "ON_ERROR_STOP=1",
        "-U", "docmind_admin", "-d", "docmind", "-At", "-c",
        "SELECT version_num FROM alembic_version ORDER BY version_num;",
    ]).decode().splitlines()
    if not result or any(not re.fullmatch(r"[A-Za-z0-9_]{1,64}", v) for v in result):
        raise RollbackError("unproven_actual_schema_heads")
    return sorted(set(result))


def validate_schema(actual: list[str], compatible: object) -> None:
    if (not isinstance(compatible, list) or not compatible
            or any(not isinstance(heads, list) or not heads
                   or any(not isinstance(h, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,64}", h)
                          for h in heads) or len(set(heads)) != len(heads)
                   for heads in compatible)):
        raise RollbackError("explicit_compatible_schema_head_sets_required")
    if actual not in [sorted(heads) for heads in compatible]:
        raise RollbackError("target_image_is_not_compatible_with_actual_schema")


def inspect_image(reference: str, component: str, expected: dict, source_url: str) -> dict:
    if not (IMAGE_ID.fullmatch(reference) or DIGEST_REFERENCE.fullmatch(reference)):
        raise RollbackError("only_existing_immutable_image_ids_or_reviewed_digests")
    images = json.loads(command(["docker", "image", "inspect", reference]))
    if len(images) != 1:
        raise RollbackError("image_inspection_mismatch")
    item = images[0]
    labels = item.get("Config", {}).get("Labels") or {}
    revision = labels.get("org.opencontainers.image.revision", "")
    source = labels.get("org.opencontainers.image.source")
    title = ("DocMind same-origin web ingress" if component == "frontend"
             else "DocMind API and background services")
    if (
        not IMAGE_ID.fullmatch(item.get("Id", ""))
        or (IMAGE_ID.fullmatch(reference) and item["Id"] != reference)
        or ("@" in reference and reference not in item.get("RepoDigests", []))
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
        or revision != expected.get("source_revision")
        or source != source_url or source != expected.get("source_url")
        or labels.get("org.opencontainers.image.title") != title
    ):
        raise RollbackError("immutable_image_oci_provenance_mismatch")
    return {"image_id": item["Id"], "source_revision": revision, "source_url": source,
            "title": title, "reference": reference}


def health_once(owner: dict) -> dict:
    values = dotenv_values(owner["env_file"], interpolate=False)
    origin = values["DOCMIND_PUBLIC_ORIGIN"]
    parsed = urlsplit(origin)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.port != owner["ports"]["DOCMIND_LAB_PORT"]
            or parsed.path or parsed.query or parsed.fragment or parsed.username):
        raise RollbackError("rollback_health_requires_exact_owned_loopback_origin")
    result = {"checked_at": utc(), "path": "/health/ready", "ready": False}
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.get(origin + "/health/ready", timeout=(3, 7),
                             allow_redirects=False, stream=True) as response:
                payload = response.raw.read(65537, decode_content=True)
                media = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                result.update({"http_status": response.status_code, "content_type": media,
                               "body_sha256": hashlib.sha256(payload).hexdigest(),
                               "body_bytes": len(payload)})
                if len(payload) > 65536:
                    result["reason"] = "oversized_readiness_response"
                elif response.status_code == 200 and media != "application/json":
                    result["reason"] = "ready_contract_requires_json_not_spa"
                elif response.status_code != 200:
                    result["reason"] = "readiness_http_unavailable"
                else:
                    try:
                        value = json.loads(payload)
                    except ValueError:
                        result["reason"] = "invalid_readiness_json"
                    else:
                        result["ready"] = isinstance(value, dict) and value.get("status") == "ready"
                        result["reason"] = "ready" if result["ready"] else "json_status_not_ready"
    except (requests.RequestException, HTTPError):
        result["reason"] = "readiness_connection_unavailable"
    return result


def wait_health(owner: dict, *, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    history = []
    while True:
        result = health_once(owner)
        history.append(result)
        if result["ready"] or result["reason"] in {
            "ready_contract_requires_json_not_spa", "invalid_readiness_json",
            "oversized_readiness_response",
        } or time.monotonic() >= deadline:
            return {**result, "attempts": len(history), "history": history}
        time.sleep(1)


def current_images(containers: dict, components: list[str]) -> dict[str, str]:
    result = {}
    for component in components:
        container = containers.get(component)
        if not container or not container["State"]["Running"]:
            raise RollbackError("rollback_component_must_already_be_running")
        identifier = container["Image"]
        if not IMAGE_ID.fullmatch(identifier):
            raise RollbackError("current_image_id_not_immutable")
        result[component] = identifier
    return result


def validate_candidate(candidate: dict, current: dict) -> list[str]:
    if (candidate.get("schema_version") != 1
            or candidate.get("kind") != "docmind-release-rollback-candidate-v1"
            or candidate.get("binding") != current
            or candidate.get("reviewed") is not True
            or not isinstance(candidate.get("reviewer"), str) or not candidate["reviewer"].strip()
            or not isinstance(candidate.get("accept_on_healthy"), bool)):
        raise RollbackError("reviewed_candidate_source_owner_config_binding_required")
    components = candidate.get("components")
    if (not isinstance(components, dict) or not components
            or not set(components) <= COMPONENTS):
        raise RollbackError("rollback_component_not_allowlisted")
    for image in components.values():
        if set(image) != {"reference", "source_revision", "source_url"}:
            raise RollbackError("candidate_image_contract_mismatch")
    return sorted(components)


def plan_rollback(owner_path: Path, candidate_path: Path, output: Path) -> dict:
    owner = load_owner(owner_path)
    if owner.get("restore_pending"):
        raise RollbackError("cannot_roll_back_pending_restore")
    current = binding(owner_path, owner)
    candidate = read_json(candidate_path)
    components = validate_candidate(candidate, current)
    containers = inventory(owner)
    schema = actual_schema(containers)
    validate_schema(schema, candidate.get("compatible_schema_heads"))
    images = current_images(containers, components)
    target = {name: inspect_image(item["reference"], name, item, current["source_url"])
              for name, item in candidate["components"].items()}
    previous = {}
    for component, identifier in images.items():
        inspected = json.loads(command(["docker", "image", "inspect", identifier]))[0]
        labels = inspected.get("Config", {}).get("Labels") or {}
        expected = {"source_revision": labels.get("org.opencontainers.image.revision"),
                    "source_url": labels.get("org.opencontainers.image.source")}
        previous[component] = inspect_image(identifier, component, expected, current["source_url"])
    health = wait_health(owner)
    if not health["ready"]:
        raise RollbackError("original_release_is_not_verified_ready")
    output = contained(output, LAB_ROOT)
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema_version": 1, "kind": "docmind-release-rollback-plan-v1", "planned_at": utc(),
        "run_id": owner["run_id"], "project": owner["project_name"], "binding": current,
        "schema_heads": schema,
        "schema_heads_sha256": hashlib.sha256(canonical(schema)).hexdigest(),
        "candidate_sha256": hashlib.sha256(canonical(candidate)).hexdigest(),
        "candidate_file_sha256": sha(candidate_path), "candidate": candidate,
        "original_images": previous, "target_images": target, "baseline_health": health,
        "status": "planned_not_applied",
    }
    write_json(output / "plan.json", plan)
    return plan


def deploy_images(owner: dict, images: dict[str, dict], overlay: Path) -> None:
    document = {"services": {name: {"image": image["image_id"]}
                             for name, image in sorted(images.items())}}
    if not overlay.exists():
        write_json(overlay, document)
    elif read_json(overlay) != document:
        raise RollbackError("temporary_overlay_content_mismatch")
    # Check the complete merged configuration is identical except approved image fields.
    before = json.loads(compose(owner, "config", "--format", "json"))
    argv = compose_command(owner, "--file", str(overlay))
    after = json.loads(command([*argv, "config", "--format", "json"]))
    expected = json.loads(json.dumps(before))
    for name, image in images.items():
        expected["services"][name]["image"] = image["image_id"]
    if canonical(expected) != canonical(after):
        raise RollbackError("overlay_would_change_more_than_allowlisted_images")
    command([*argv, "up", "--detach", "--no-deps", "--no-build", "--pull", "never",
             "--force-recreate", *sorted(images)])


def assert_deployed(owner: dict, images: dict[str, dict]) -> None:
    actual = current_images(inventory(owner), sorted(images))
    if actual != {name: item["image_id"] for name, item in images.items()}:
        raise RollbackError("deployed_image_id_mismatch")


def persist_lineage(owner_path: Path, owner: dict, plan: dict, result_path: Path,
                    health: dict) -> None:
    overlay = contained(Path(owner["data_root"]) / "compose.owner.json", Path(owner["data_root"]))
    original_owner, original_overlay = owner_path.read_bytes(), overlay.read_bytes()
    try:
        value = json.loads(original_overlay)
        for name, image in plan["target_images"].items():
            value["services"][name]["image"] = image["image_id"]
        write_json(overlay, value)
        owner["files_sha256"]["compose.owner.json"] = sha(overlay)
        owner.setdefault("release_lineage", []).append({
            "action": "image_only_rollback", "accepted_at": utc(),
            "previous_owner_sha256": plan["binding"]["owner_sha256"],
            "candidate_sha256": plan["candidate_sha256"], "schema_heads": plan["schema_heads"],
            "original_images": plan["original_images"], "accepted_images": plan["target_images"],
            "readiness_sha256": hashlib.sha256(canonical(health)).hexdigest(),
            "result_path": str(result_path),
        })
        _save(owner)
        load_owner(owner_path)
    except Exception:
        overlay.write_bytes(original_overlay)
        owner_path.write_bytes(original_owner)
        raise


def apply_rollback(owner_path: Path, plan_path: Path) -> dict:
    owner = load_owner(owner_path)
    plan = read_json(plan_path)
    if (plan.get("kind") != "docmind-release-rollback-plan-v1"
            or plan.get("schema_version") != 1 or plan.get("run_id") != owner["run_id"]
            or owner.get("restore_pending")
            or plan.get("project") != owner["project_name"]
            or plan.get("binding") != binding(owner_path, owner)
            or hashlib.sha256(canonical(plan["candidate"])).hexdigest()
            != plan["candidate_sha256"]):
        # Candidate hashes use canonical JSON, independent of pretty source formatting.
        raise RollbackError("rollback_plan_binding_or_candidate_hash_mismatch")
    components = validate_candidate(plan["candidate"], plan["binding"])
    if (set(plan["target_images"]) != set(components)
            or set(plan["original_images"]) != set(components)
            or hashlib.sha256(canonical(plan["schema_heads"])).hexdigest()
            != plan["schema_heads_sha256"]):
        raise RollbackError("rollback_plan_component_or_schema_hash_mismatch")
    for name, item in plan["target_images"].items():
        candidate_image = plan["candidate"]["components"][name]
        if any(item[key] != candidate_image[key]
               for key in ("reference", "source_revision", "source_url")):
            raise RollbackError("rollback_plan_target_not_reviewed_candidate")
    containers = inventory(owner)
    schema = actual_schema(containers)
    if schema != plan["schema_heads"]:
        raise RollbackError("actual_schema_changed_since_plan")
    validate_schema(schema, plan["candidate"]["compatible_schema_heads"])
    if current_images(containers, components) != {
        name: item["image_id"] for name, item in plan["original_images"].items()
    }:
        raise RollbackError("original_images_changed_since_plan")
    for name, item in plan["target_images"].items():
        if inspect_image(item["reference"], name, item, plan["binding"]["source_url"]) != item:
            raise RollbackError("target_image_provenance_changed_since_plan")
    health = wait_health(owner)
    if not health["ready"]:
        raise RollbackError("original_release_is_not_verified_ready")
    lock = Path(owner["data_root"]) / "rollback.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"plan_sha256": sha(plan_path), "started_at": utc()}))
    attempt = contained(plan_path.parent / ("attempt-" + str(uuid.uuid4())), LAB_ROOT)
    attempt.mkdir()
    result_path = attempt / "result.json"
    result = {"schema_version": 1, "started_at": utc(), "project": owner["project_name"],
              "result_path": str(result_path),
              "plan_sha256": sha(plan_path), "status": "applying", "accepted": False,
              "baseline_health": health, "original_images": plan["original_images"],
              "target_images": plan["target_images"]}
    write_json(result_path, result)
    changed = False
    registered = False
    original_owner_bytes = owner_path.read_bytes()
    permanent_overlay = Path(owner["data_root"]) / "compose.owner.json"
    original_overlay_bytes = permanent_overlay.read_bytes()
    try:
        # Prepare recovery without relying on a later successful filesystem write.
        write_json(attempt / "original.override.json", {"services": {
            name: {"image": item["image_id"]} for name, item in plan["original_images"].items()
        }})
        changed = True  # A failed compose command may already have recreated a container.
        deploy_images(owner, plan["target_images"], attempt / "candidate.override.json")
        assert_deployed(owner, plan["target_images"])
        if actual_schema(inventory(owner)) != schema:
            raise RollbackError("candidate_changed_schema_without_authorization")
        candidate_health = wait_health(owner)
        result["candidate_health"] = candidate_health
        write_json(result_path, result)
        if not candidate_health["ready"]:
            raise RollbackError("candidate_failed_exact_json_readiness")
        if not plan["candidate"]["accept_on_healthy"]:
            raise RollbackError("healthy_candidate_not_authorized_for_acceptance")
        persist_lineage(owner_path, owner, plan, result_path, candidate_health)
        registered = True
        result.update({"status": "accepted", "accepted": True,
                       "accepted_owner_sha256": sha(owner_path), "completed_at": utc()})
        write_json(result_path, result)
        return result
    except Exception as exc:
        result["accepted"] = False
        result.pop("accepted_owner_sha256", None)
        if registered:
            permanent_overlay.write_bytes(original_overlay_bytes)
            owner_path.write_bytes(original_owner_bytes)
        result["candidate_error"] = str(exc) if isinstance(exc, BackupError) else type(exc).__name__
        result["status"] = ("restoring_original_images" if changed
                            else "candidate_rejected_before_deployment")
        try:
            write_json(result_path, result)
        except OSError:
            result["journal_write_failed"] = True
        if changed:
            try:
                deploy_images(owner, plan["original_images"], attempt / "original.override.json")
                assert_deployed(owner, plan["original_images"])
                restored_health = wait_health(owner)
                result["restored_health"] = restored_health
                if not restored_health["ready"]:
                    raise RollbackError("original_release_readiness_not_recovered")
                if actual_schema(inventory(owner)) != schema:
                    raise RollbackError("original_schema_not_recovered_no_automatic_downgrade")
                if binding(owner_path, load_owner(owner_path)) != plan["binding"]:
                    raise RollbackError("original_owner_config_binding_not_recovered")
                result["status"] = "candidate_rejected_original_restored"
            except Exception as recovery:
                result["status"] = "original_recovery_failed_manual_attention_required"
                result["recovery_error"] = (str(recovery) if isinstance(recovery, BackupError)
                                            else type(recovery).__name__)
        result["completed_at"] = utc()
        try:
            write_json(result_path, result)
        except OSError:
            result["journal_write_failed"] = True
        return result
    finally:
        lock.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("binding", "plan", "apply"))
    parser.add_argument("--owner", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "binding":
            print(json.dumps(binding(args.owner, load_owner(args.owner)), indent=2))
        elif args.action == "plan" and args.candidate and args.output:
            result = plan_rollback(args.owner, args.candidate, args.output)
            print(json.dumps({"status": result["status"], "plan": str(args.output / "plan.json")}))
        elif args.action == "apply" and args.plan:
            result = apply_rollback(args.owner, args.plan)
            print(json.dumps({"status": result["status"], "accepted": result["accepted"],
                              "result_path": result["result_path"],
                              "journal_write_failed": result.get("journal_write_failed", False)}))
            return 0 if result["accepted"] else 2
        else:
            parser.error("plan requires --candidate/--output; apply requires --plan")
    except (BackupError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)
                          if isinstance(exc, BackupError) else type(exc).__name__}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
