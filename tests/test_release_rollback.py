"""Narrow image-rollout safety tests: synthetic files/HTTP/Docker, no real services."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from scripts import release_rollback as rollback

OLD = "sha256:" + "0" * 64
NEW = "sha256:" + "1" * 64
REVISION = "a" * 40
SOURCE = "urn:docmind:local-worktree"


@pytest.fixture
def sandbox(monkeypatch):
    base = rollback.LAB_ROOT / "rollback-tests"
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="safety-", dir=base)).resolve()
    monkeypatch.setattr(rollback, "LAB_ROOT", directory)
    yield directory
    assert directory.is_relative_to(base.resolve())
    shutil.rmtree(directory)


def image(identifier):
    return {"image_id": identifier, "reference": identifier, "source_revision": REVISION,
            "source_url": SOURCE, "title": "DocMind same-origin web ingress"}


@pytest.fixture
def rollout(sandbox, monkeypatch):
    owner = {"data_root": str(sandbox), "run_id": "test", "project": "docmind-release-lab-test",
             "project_name": "docmind-release-lab-test", "files_sha256": {},
             "env_file": str(sandbox / "environment.env"), "ports": {"DOCMIND_LAB_PORT": 28000}}
    owner_path = sandbox / "owner.json"
    owner_path.write_bytes(rollback.canonical(owner))
    (sandbox / "environment.env").write_text("DOCMIND_PUBLIC_ORIGIN=http://127.0.0.1:28000\n")
    (sandbox / "compose.owner.json").write_text(json.dumps({"services": {"frontend": {
        "labels": {"docmind.release.owner": "docmind-release-environment-v1"}}}}))
    current = {"owner_sha256": rollback.sha(owner_path), "source_revision": REVISION,
               "source_url": SOURCE, "environment_sha256": "env", "compose_sha256": {},
               "resolved_config_sha256": "config"}
    candidate = {"schema_version": 1, "kind": "docmind-release-rollback-candidate-v1",
                 "binding": current, "reviewed": True, "reviewer": "synthetic fixture",
                 "accept_on_healthy": False, "compatible_schema_heads": [["0027"]],
                 "components": {"frontend": {k: image(NEW)[k] for k in (
                     "reference", "source_revision", "source_url")}}}
    plan = {"schema_version": 1, "kind": "docmind-release-rollback-plan-v1", "run_id": "test",
            "project": owner["project"], "binding": current, "schema_heads": ["0027"],
            "schema_heads_sha256": hashlib.sha256(rollback.canonical(["0027"])).hexdigest(),
            "candidate": candidate,
            "candidate_sha256": hashlib.sha256(rollback.canonical(candidate)).hexdigest(),
            "original_images": {"frontend": image(OLD)}, "target_images": {"frontend": image(NEW)}}
    plan_path = sandbox / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2))
    containers = {"postgres": {"Id": "owned-pg", "State": {"Running": True}},
                  "frontend": {"Image": OLD, "State": {"Running": True}}}
    monkeypatch.setattr(rollback, "load_owner", lambda _: json.loads(owner_path.read_bytes()))
    monkeypatch.setattr(rollback, "binding", lambda *a: {
        **current, "owner_sha256": rollback.sha(owner_path)})
    monkeypatch.setattr(rollback, "inventory", lambda _: containers)
    monkeypatch.setattr(rollback, "actual_schema", lambda _: ["0027"])
    monkeypatch.setattr(rollback, "inspect_image", lambda ref, *a: image(ref))
    calls = []

    def deploy(_owner, images, path):
        calls.append({"images": copy.deepcopy(images), "overlay": str(path)})
        containers["frontend"]["Image"] = images["frontend"]["image_id"]

    monkeypatch.setattr(rollback, "deploy_images", deploy)
    return owner_path, plan_path, plan, calls, containers


@pytest.mark.parametrize("actual,compatible", [(["0028"], [["0027"]]),
                                               (["0027", "branch"], [["0027"], ["branch"]]),
                                               (["0027"], [])])
def test_schema_incompatibility_is_a_predeployment_rejection(actual, compatible):
    with pytest.raises(rollback.RollbackError):
        rollback.validate_schema(actual, compatible)


@pytest.mark.parametrize("reference", ["docmind-frontend:latest", "1820f02e5133", "--privileged"])
def test_mutable_or_commandlike_image_reference_never_calls_docker(reference, monkeypatch):
    monkeypatch.setattr(rollback, "command", lambda _: pytest.fail("must not call Docker"))
    with pytest.raises(rollback.RollbackError, match="immutable"):
        rollback.inspect_image(reference, "frontend", {}, SOURCE)


def test_inspect_rejects_wrong_oci_source_and_component_title(monkeypatch):
    item = {"Id": NEW, "Config": {"Labels": {
        "org.opencontainers.image.revision": REVISION,
        "org.opencontainers.image.source": "urn:other",
        "org.opencontainers.image.title": "unreviewed image"}}}
    monkeypatch.setattr(rollback, "command", lambda _: rollback.canonical([item]))
    with pytest.raises(rollback.RollbackError, match="oci_provenance_mismatch"):
        rollback.inspect_image(NEW, "frontend", {"source_revision": REVISION,
                                                "source_url": SOURCE}, SOURCE)


@pytest.mark.parametrize("media,body,ready", [("text/html", b"<html>SPA</html>", False),
                                             ("application/json", b'{"status":"ready"}', True),
                                             ("application/json", b'{"status":"ok"}', False)])
def test_exact_json_readiness_rejects_200_spa(sandbox, monkeypatch, media, body, ready):
    class Raw(io.BytesIO):
        def read(self, size, decode_content=False):
            return super().read(size)

    class Response:
        status_code = 200
        headers = {"Content-Type": media}
        raw = Raw(body)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, url, **kw):
            assert url == "http://127.0.0.1:28000/health/ready"
            assert kw["allow_redirects"] is False
            return Response()

    env = sandbox / "environment.env"
    env.write_text("DOCMIND_PUBLIC_ORIGIN=http://127.0.0.1:28000\n")
    monkeypatch.setattr(rollback.requests, "Session", Session)
    result = rollback.health_once({"env_file": str(env), "ports": {"DOCMIND_LAB_PORT": 28000}})
    assert result["ready"] is ready
    if media == "text/html":
        assert result["reason"] == "ready_contract_requires_json_not_spa"


def test_failed_candidate_restores_original_image_and_rechecks_health(rollout, monkeypatch):
    owner_path, plan_path, _plan, calls, containers = rollout
    original_owner = owner_path.read_bytes()
    probes = iter([{"ready": True}, {"ready": False, "reason": "spa"}, {"ready": True}])
    monkeypatch.setattr(rollback, "wait_health", lambda _: next(probes))
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "candidate_rejected_original_restored"
    assert result["accepted"] is False and result["restored_health"]["ready"] is True
    assert [item["images"]["frontend"]["image_id"] for item in calls] == [NEW, OLD]
    assert containers["frontend"]["Image"] == OLD and owner_path.read_bytes() == original_owner
    assert not (owner_path.parent / "rollback.lock").exists()
    assert list(owner_path.parent.glob("attempt-*/result.json"))


def test_schema_drift_refuses_apply_without_any_rollout(rollout, monkeypatch):
    owner_path, plan_path, _plan, calls, _containers = rollout
    monkeypatch.setattr(rollback, "actual_schema", lambda _: ["0028"])
    with pytest.raises(rollback.RollbackError, match="schema_changed"):
        rollback.apply_rollback(owner_path, plan_path)
    assert calls == []


def test_tampered_plan_cannot_add_an_unreviewed_component(rollout):
    owner_path, plan_path, plan, calls, _containers = rollout
    plan["target_images"]["postgres"] = image(NEW)
    plan_path.write_bytes(rollback.canonical(plan))
    with pytest.raises(rollback.RollbackError, match="component_or_schema_hash"):
        rollback.apply_rollback(owner_path, plan_path)
    assert calls == []


def test_partial_compose_failure_also_restores_original_images(rollout, monkeypatch):
    owner_path, plan_path, _plan, calls, containers = rollout
    monkeypatch.setattr(rollback, "wait_health", lambda _: {"ready": True})

    def partial(_owner, images, overlay):
        identifier = images["frontend"]["image_id"]
        calls.append(identifier)
        containers["frontend"]["Image"] = identifier
        if identifier == NEW:
            raise rollback.RollbackError("simulated_partial_compose_failure")

    monkeypatch.setattr(rollback, "deploy_images", partial)
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "candidate_rejected_original_restored" and calls == [NEW, OLD]


def test_failed_recovery_is_retained_as_required_manual_attention(rollout, monkeypatch):
    owner_path, plan_path, _plan, _calls, _containers = rollout
    probes = iter([{"ready": True}, {"ready": False}, {"ready": False}])
    monkeypatch.setattr(rollback, "wait_health", lambda _: next(probes))
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "original_recovery_failed_manual_attention_required"
    assert result["accepted"] is False


def test_healthy_but_unapproved_candidate_is_restored_without_acceptance(rollout, monkeypatch):
    owner_path, plan_path, _plan, calls, _containers = rollout
    monkeypatch.setattr(rollback, "wait_health", lambda _: {"ready": True})
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "candidate_rejected_original_restored"
    assert result["candidate_error"] == "healthy_candidate_not_authorized_for_acceptance"
    assert len(calls) == 2 and result["accepted"] is False


def test_accepted_image_records_persistent_owner_lineage_and_hashes(rollout, monkeypatch):
    owner_path, plan_path, plan, calls, _containers = rollout
    plan["candidate"]["accept_on_healthy"] = True
    plan["candidate_sha256"] = hashlib.sha256(rollback.canonical(plan["candidate"])).hexdigest()
    plan_path.write_bytes(rollback.canonical(plan))
    monkeypatch.setattr(rollback, "wait_health", lambda _: {"ready": True})
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "accepted" and result["accepted"] is True and len(calls) == 1
    owner = json.loads(owner_path.read_bytes())
    overlay = owner_path.parent / "compose.owner.json"
    assert json.loads(overlay.read_bytes())["services"]["frontend"]["image"] == NEW
    assert owner["files_sha256"]["compose.owner.json"] == rollback.sha(overlay)
    assert owner["release_lineage"][-1]["accepted_images"]["frontend"]["image_id"] == NEW


def test_acceptance_record_write_failure_restores_owner_hash_and_images(rollout, monkeypatch):
    owner_path, plan_path, plan, calls, _containers = rollout
    original_owner = owner_path.read_bytes()
    original_overlay = (owner_path.parent / "compose.owner.json").read_bytes()
    plan["candidate"]["accept_on_healthy"] = True
    plan["candidate_sha256"] = hashlib.sha256(rollback.canonical(plan["candidate"])).hexdigest()
    plan_path.write_bytes(rollback.canonical(plan))
    monkeypatch.setattr(rollback, "wait_health", lambda _: {"ready": True})
    write = rollback.write_json
    failed = []

    def fail_once(path, value):
        if value.get("status") == "accepted" and not failed:
            failed.append(True)
            raise OSError("simulated evidence disk failure")
        return write(path, value)

    monkeypatch.setattr(rollback, "write_json", fail_once)
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "candidate_rejected_original_restored"
    assert result["accepted"] is False
    assert owner_path.read_bytes() == original_owner
    assert (owner_path.parent / "compose.owner.json").read_bytes() == original_overlay
    assert [c["images"]["frontend"]["image_id"] for c in calls] == [NEW, OLD]


def test_persistent_journal_disk_failure_does_not_prevent_image_recovery(rollout, monkeypatch):
    owner_path, plan_path, _plan, calls, containers = rollout
    probes = iter([{"ready": True}, {"ready": False}, {"ready": True}])
    monkeypatch.setattr(rollback, "wait_health", lambda _: next(probes))
    write = rollback.write_json
    result_writes = []

    def disk_full_after_initial_journal(path, value):
        if path.name == "result.json":
            result_writes.append(True)
            if len(result_writes) > 1:
                raise OSError("persistent simulated journal disk failure")
        return write(path, value)

    monkeypatch.setattr(rollback, "write_json", disk_full_after_initial_journal)
    result = rollback.apply_rollback(owner_path, plan_path)
    assert result["status"] == "candidate_rejected_original_restored"
    assert result["accepted"] is False and result["journal_write_failed"] is True
    assert containers["frontend"]["Image"] == OLD
    assert [c["images"]["frontend"]["image_id"] for c in calls] == [NEW, OLD]
    assert list(owner_path.parent.glob("attempt-*/original.override.json"))


def test_overlay_only_changes_image_without_build_migration_or_pull(sandbox, monkeypatch):
    before = {"services": {"frontend": {"image": OLD, "environment": {"MODE": "lab"}},
                           "postgres": {"image": "pinned-postgres"}}, "networks": {"default": {}}}
    after = copy.deepcopy(before)
    after["services"]["frontend"]["image"] = NEW
    monkeypatch.setattr(rollback, "compose", lambda *a: rollback.canonical(before))
    calls = []

    def command(argv):
        calls.append(argv)
        return rollback.canonical(after) if "config" in argv else b""

    monkeypatch.setattr(rollback, "command", command)
    owner = {"env_file": "owned.env", "project": "docmind-release-lab-test", "compose_files": []}
    overlay = sandbox / "candidate.override.json"
    rollback.deploy_images(owner, {"frontend": image(NEW)}, overlay)
    assert json.loads(overlay.read_bytes()) == {"services": {"frontend": {"image": NEW}}}
    mutation = calls[-1]
    assert "--no-build" in mutation and "--no-deps" in mutation
    assert mutation[mutation.index("--pull") + 1] == "never"
    assert mutation[-1] == "frontend" and "migrate" not in mutation and "down" not in mutation
