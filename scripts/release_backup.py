"""Authenticated, offline backups for explicitly owned lesson-28 release labs only.

Never accepts a database URL or arbitrary container name. PostgreSQL/S3 export is logical;
all other captured bind directories are read only after every owned writer has stopped.
Restore only accepts a newly prepared, unused owner and keeps applications stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))
LAB_ROOT = ROOT / "data" / "lesson28"
OWNER = "docmind-release-environment-v1"
MAGIC = b"DMBK01\x00"
CHUNK = 1024 * 1024
MAX_FILE = 16 * 1024**3
MAX_TOTAL = 64 * 1024**3
MAX_FILES = 100000
STATE_PATHS = {
    "vector": ("qdrant",),
    "keyword": ("opensearch/data",),
    "task_queue": ("redis",),
    "resource_control": ("resource-control", "answer-cache"),
    "observability": (
        "observability/logs", "observability/tempo", "observability/prometheus",
        "observability/grafana", "runtime",
    ),
}
STATE_CLASSES = ["postgres", "identity", "originals", *STATE_PATHS]
DATABASES = {
    "postgres": ("docmind_admin", "docmind", "docmind"),
    "keycloak-postgres": ("keycloak_admin", "keycloak", "keycloak"),
}
CONTINUITY_KEYS = ("DOCMIND_RESOURCE_KEY_SECRET", "DOCMIND_ANSWER_CACHE_SECRET",
                   "DOCMIND_KEYCLOAK_ADMIN_PASSWORD", "DOCMIND_OBSERVABILITY_PSEUDONYM_KEY",
                   "DOCMIND_GRAFANA_ADMIN_PASSWORD", "DOCMIND_OPENSEARCH_PASSWORD")
ORIGIN_KEYS = ("DOCMIND_PUBLIC_ORIGIN", "DOCMIND_KEYCLOAK_ORIGIN", "DOCMIND_OIDC_ISSUER")


class BackupError(RuntimeError):
    """Credential-free failure code."""


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc() -> str:
    return datetime.now(UTC).isoformat()


def contained(path: Path, parent: Path) -> Path:
    absolute = path.absolute()
    # Resolve every ancestor as well: Windows junctions are as unsafe as symlinks.
    if absolute.resolve() != absolute or not absolute.is_relative_to(parent.resolve()):
        raise BackupError("path_outside_owned_root_or_link")
    for part in (absolute, *absolute.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise BackupError("linked_path_forbidden")
        if (part.exists() and getattr(part.lstat(), "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
            raise BackupError("reparse_path_forbidden")
        if part == parent:
            break
    return absolute


def relative_name(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value or "\\" in value or ":" in value or path.is_absolute()
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(part.endswith((".", " ")) for part in path.parts)
        or any(re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", p)
               for p in path.parts)
    ):
        raise BackupError("unsafe_artifact_path")
    return value


def load_owner(path: Path, *, fresh: bool = False) -> dict:
    path = contained(path, LAB_ROOT)
    value = json.loads(path.read_text(encoding="utf-8"))
    # Reuse the environment controller's ports, env, files and exact compose boundary.
    from scripts.release_environment import load_owned

    try:
        _validated, environment = load_owned(path)
    except RuntimeError as exc:
        raise BackupError("release_environment_owner_validation_failed") from exc
    project = value.get("project_name", value.get("project", ""))
    data_root = contained(Path(value["data_root"]), LAB_ROOT)
    if (
        value.get("owner") != OWNER or value.get("schema_version") != 1
        or value.get("mode") != "lab"
        or not re.fullmatch(r"docmind-release-lab-[a-z0-9][a-z0-9-]{0,63}", project)
        or value.get("project", project) != project or path.parent != data_root
        or data_root == LAB_ROOT or value.get("run_id") != project.removeprefix(
            "docmind-release-lab-"
        )
    ):
        raise BackupError("invalid_release_lab_owner")
    env = contained(Path(value["env_file"]), data_root)
    if value.get("env_sha256") != sha(env):
        raise BackupError("owner_environment_hash_mismatch")
    for filename, digest in value.get("files_sha256", {}).items():
        candidate = Path(filename)
        if not candidate.is_absolute():
            candidate = data_root / candidate
        if sha(contained(candidate, data_root)) != digest:
            raise BackupError("owner_file_hash_mismatch")
    for filename in value["compose_files"]:
        candidate = Path(filename).resolve()
        if not candidate.is_relative_to(ROOT) or not candidate.is_file():
            raise BackupError("invalid_compose_path")
    if fresh and (
        value.get("state") != "prepared" or value.get("restore_completed")
        or value.get("restore_pending")
    ):
        raise BackupError("restore_requires_fresh_prepared_owner")
    value["project_name"] = project
    value["source_revision"] = environment.get("DOCMIND_SOURCE_REVISION", "unknown")
    return value


def command(argv: list[str], *, stdin=None, stdout=None) -> bytes:
    result = subprocess.run(
        argv, shell=False, stdin=stdin, stdout=stdout or subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=300, check=False,
        env={k: v for k, v in os.environ.items()
             if not k.startswith(("DOCMIND_", "COMPOSE_", "CI_"))},
    )
    if result.returncode:
        # Docker stderr may contain expanded environment values; never relay it.
        raise BackupError("owned_docker_command_failed")
    return result.stdout or b""


def compose(owner: dict, *args: str) -> bytes:
    argv = ["docker", "compose", "--project-name", owner["project_name"],
            "--env-file", owner["env_file"]]
    for file in owner["compose_files"]:
        argv.extend(["--file", file])
    return command([*argv, *args])


def inventory(owner: dict) -> dict[str, dict]:
    config = json.loads(compose(owner, "config", "--format", "json"))
    root = Path(owner["data_root"])
    services = config["services"]
    for service in services.values():
        for mount in service.get("volumes", []):
            if not mount.get("read_only", False):
                if mount["type"] != "bind":
                    raise BackupError("persistent_named_volume_forbidden")
                contained(Path(mount["source"]), root)
    ids = command([
        "docker", "ps", "--all", "--quiet", "--filter",
        f"label=com.docker.compose.project={owner['project_name']}",
    ]).decode().split()
    if not ids:
        return {}
    result = {}
    for container in json.loads(command(["docker", "inspect", *ids])):
        labels = container["Config"]["Labels"]
        service = labels.get("com.docker.compose.service")
        if (
            labels.get("com.docker.compose.project") != owner["project_name"]
            or labels.get("docmind.release.owner") != OWNER
            or labels.get("docmind.release.run") != owner["run_id"]
            or service not in services or service in result
            or labels.get("com.docker.compose.oneoff", "False").lower() == "true"
        ):
            raise BackupError("container_owner_mismatch")
        for mount in container.get("Mounts", []):
            if mount.get("RW") and mount["Type"] != "tmpfs":
                if mount["Type"] != "bind":
                    raise BackupError("container_volume_forbidden")
                contained(Path(mount["Source"]), root)
        result[service] = container
    return result


def read_key(path: Path, *, create: bool = False) -> bytes:
    path = contained(path, LAB_ROOT / "secrets")
    if create and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(os.urandom(32))
        private_directory(path)
    key = path.read_bytes()
    if len(key) != 32:
        raise BackupError("key_must_be_32_bytes")
    return key


def private_directory(path: Path) -> None:
    """Limit plaintext temporary material to the current operator and Windows SYSTEM."""
    if os.name == "nt":
        restrict_windows_owned_dacl(path)
    else:
        path.chmod(0o700 if path.is_dir() else 0o600)


def restrict_windows_owned_dacl(path: Path) -> None:
    """Set only DACL (not owner/SACL), so no SeSecurityPrivilege is requested."""
    import ctypes
    from ctypes import wintypes

    identity = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"],
                              capture_output=True, text=True, check=True).stdout
    match = re.search(r"S-1-5-[0-9-]+", identity)
    if not match:
        raise BackupError("private_dacl_operator_sid_unavailable")
    flags = "OICI" if path.is_dir() else ""
    sddl = f"D:P(A;{flags};FA;;;{match[0]})(A;{flags};FA;;;SY)"
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    api.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(pointer), ctypes.POINTER(wintypes.ULONG)]
    api.GetSecurityDescriptorDacl.argtypes = [pointer, ctypes.POINTER(wintypes.BOOL),
                                            ctypes.POINTER(pointer), ctypes.POINTER(wintypes.BOOL)]
    api.SetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                                        pointer, pointer, pointer, pointer]
    api.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    descriptor, acl = pointer(), pointer()
    present, defaulted = wintypes.BOOL(), wintypes.BOOL()
    if not api.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1,
                                                                   ctypes.byref(descriptor), None):
        raise BackupError("private_owned_dacl_descriptor_failed")
    try:
        if not api.GetSecurityDescriptorDacl(descriptor, ctypes.byref(present), ctypes.byref(acl),
                                            ctypes.byref(defaulted)) or not present.value:
            raise BackupError("private_owned_dacl_missing")
        # SE_FILE_OBJECT=1, DACL_SECURITY_INFORMATION|PROTECTED_DACL_SECURITY_INFORMATION.
        if api.SetNamedSecurityInfoW(str(path), 1, 0x80000004, None, None, acl, None):
            raise BackupError("private_owned_dacl_apply_failed")
    finally:
        kernel.LocalFree(descriptor)


def compatible_storage_images(owner: dict, manifest: dict) -> None:
    config = json.loads(compose(owner, "config", "--format", "json"))
    for service in ("objects", "qdrant", "opensearch", "redis", "resource-control",
                    "answer-cache", "tempo", "prometheus", "grafana"):
        source = manifest.get("images", {}).get(service)
        if source and config["services"][service]["image"] != source["reference"]:
            raise BackupError("offline_storage_image_version_mismatch")


def secret_fingerprints(owner: dict) -> dict[str, str]:
    values = dotenv_values(owner["env_file"], interpolate=False)
    result = {}
    for name in CONTINUITY_KEYS:
        value = values.get(name)
        if not value or not re.fullmatch(r"[A-Za-z0-9_-]{20,}", value):
            raise BackupError("missing_high_entropy_continuity_key")
        result[name] = hashlib.sha256(value.encode()).hexdigest()
    return result


def canonical_origins(owner: dict) -> dict[str, str]:
    values = dotenv_values(owner["env_file"], interpolate=False)
    if any(not values.get(name) for name in ORIGIN_KEYS):
        raise BackupError("missing_identity_canonical_origin")
    return {name: values[name] for name in ORIGIN_KEYS}


def continuity_values(owner: dict, manifest: dict, source_owner: Path | None) -> dict[str, str]:
    """Continuity keys come from an external retained owner/vault, never the archive."""
    expected = manifest["continuity_key_sha256"]
    if set(expected) != set(CONTINUITY_KEYS):
        raise BackupError("invalid_continuity_key_contract")
    if secret_fingerprints(owner) == expected:
        return {}
    if source_owner is None:
        raise BackupError("external_continuity_keys_required")
    source = load_owner(source_owner)
    if source["run_id"] != manifest["source_run"] or secret_fingerprints(source) != expected:
        raise BackupError("external_continuity_owner_mismatch")
    values = dotenv_values(source["env_file"], interpolate=False)
    return {name: values[name] for name in CONTINUITY_KEYS}


def apply_continuity(owner: dict, values: dict[str, str]) -> None:
    if not values:
        return
    path = Path(owner["env_file"])
    lines = path.read_text(encoding="utf-8").splitlines()
    for name, value in values.items():
        matches = [i for i, line in enumerate(lines) if line.startswith(name + "=")]
        if len(matches) != 1:
            raise BackupError("target_continuity_key_line_mismatch")
        lines[matches[0]] = f"{name}={value}"
    updates = {path: ("\n".join(lines) + "\n").encode()}
    root = Path(owner["data_root"])
    if "DOCMIND_GRAFANA_ADMIN_PASSWORD" in values:
        secret = contained(root / "observability/secrets/grafana-admin-password", root)
        if owner["files_sha256"].get(str(secret.relative_to(root))) != sha(secret):
            raise BackupError("target_grafana_secret_ownership_mismatch")
        updates[secret] = values["DOCMIND_GRAFANA_ADMIN_PASSWORD"].encode()
    if "DOCMIND_OPENSEARCH_PASSWORD" in values:
        import bcrypt

        internal = contained(root / "opensearch/security/internal_users.yml", root)
        if owner["files_sha256"].get(str(internal.relative_to(root))) != sha(internal):
            raise BackupError("target_search_config_ownership_mismatch")
        content = internal.read_text(encoding="utf-8")
        pattern = r'(?m)^(  hash: ")\$2[aby]\$[^"\r\n]+("[ \t]*)$'
        if (set(re.findall(r"(?m)^([A-Za-z_][A-Za-z0-9_]*):", content))
                != {"_meta", "docmind_service"} or len(re.findall(pattern, content)) != 1):
            raise BackupError("target_search_single_service_hash_contract_mismatch")
        hashed = bcrypt.hashpw(values["DOCMIND_OPENSEARCH_PASSWORD"].encode(), bcrypt.gensalt())
        content = re.sub(pattern, lambda match: match[1] + hashed.decode() + match[2], content)
        updates[internal] = content.encode()
    from scripts.release_environment import _private

    originals = {target: target.read_bytes() for target in updates}
    prepared = []
    replaced = []
    try:
        for target, content in updates.items():
            temporary = target.with_suffix(target.suffix + ".continuity.tmp")
            with temporary.open("xb") as stream:
                stream.write(content)
            _private(temporary)
            if os.name != "nt":
                metadata = target.stat()
                os.chown(temporary, metadata.st_uid, metadata.st_gid)
                temporary.chmod(metadata.st_mode & 0o777)
            prepared.append((target, temporary))
        for target, temporary in prepared:
            temporary.replace(target)
            replaced.append(target)
    except Exception:
        for target in replaced:
            target.write_bytes(originals[target])
        raise
    finally:
        for _target, temporary in prepared:
            temporary.unlink(missing_ok=True)
    owner["env_sha256"] = sha(path)
    for target in updates:
        owner["files_sha256"][str(target.relative_to(root))] = sha(target)


S3_TRANSPORT = r'''
import hashlib,json,re,shutil,time
from pathlib import Path
from urllib.parse import urlencode
import boto3
from botocore.config import Config
v=json.loads(PAYLOAD_JSON)
assert re.fullmatch(r's3-transport-[0-9a-f]{32}',v['directory'])
base=Path('/opt/docmind/data')
stage=base/v['directory']
assert stage.resolve()==stage and not stage.is_symlink()
assert json.loads((stage/'transport-owner.json').read_text())==v['marker']
c=boto3.client('s3',endpoint_url='http://objects:9000',aws_access_key_id=v['access'],
    aws_secret_access_key=v['secret'],region_name=v['region'],
    config=Config(connect_timeout=5,read_timeout=30,retries={'max_attempts':0},proxies={}))
bucket=v['bucket']
def filename(key): return hashlib.sha256(key.encode()).hexdigest()+'.bin'
def safe(path):
    assert path.parent==stage and path.resolve()==path and not path.is_symlink()
    if path.exists(): assert path.is_file() and path.stat().st_nlink==1
def digest_file(path):
    safe(path)
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
total=0
if v['action']=='export':
    assert c.get_bucket_versioning(Bucket=bucket).get('Status') not in ('Enabled','Suspended')
    objects=[]
    for page in c.get_paginator('list_objects_v2').paginate(Bucket=bucket):
        for entry in page.get('Contents',[]):
            assert len(objects)<v['max_files'] and 0<=entry['Size']<=v['max_file']
            assert shutil.disk_usage(stage).free>entry['Size']+67108864
            key=entry['Key']; path=stage/filename(key); safe(path)
            response=c.get_object(Bucket=bucket,Key=key)
            n=0; digest=hashlib.sha256()
            try:
                with path.open('xb') as f:
                    for block in response['Body'].iter_chunks(chunk_size=1048576):
                        n+=len(block); total+=len(block)
                        assert n<=v['max_file'] and total<=v['max_total']
                        digest.update(block); f.write(block)
            finally: response['Body'].close()
            assert n==entry['Size']
            metadata={k:response[k] for k in ('Metadata','ContentType','ContentEncoding',
                'ContentDisposition','ContentLanguage','CacheControl') if k in response}
            objects.append({'key':key,'file':path.name,'bytes':n,'sha256':digest.hexdigest(),
                'metadata':metadata,'tags':c.get_object_tagging(Bucket=bucket,Key=key)['TagSet']})
    with (stage/'index.json').open('x') as f: json.dump({'objects':objects},f)
elif v['action']=='restore':
    for attempt in range(60):
        try: c.list_buckets(); break
        except Exception:
            if attempt==59: raise
            time.sleep(1)
    assert not c.list_buckets().get('Buckets')
    c.create_bucket(Bucket=bucket)
    objects=json.loads((stage/'index.json').read_text())['objects']
    assert len(objects)<=v['max_files']
    for item in objects:
        assert item['file']==filename(item['key'])
        path=stage/item['file']; safe(path)
        assert path.stat().st_size==item['bytes']<=v['max_file']
        total+=item['bytes']; assert total<=v['max_total']
        assert digest_file(path)==item['sha256']
        metadata=dict(item['metadata'])
        if item['tags']:
            metadata['Tagging']=urlencode([(t['Key'],t['Value']) for t in item['tags']])
        with path.open('rb') as f: c.put_object(Bucket=bucket,Key=item['key'],Body=f,**metadata)
        response=c.get_object(Bucket=bucket,Key=item['key']); digest=hashlib.sha256(); n=0
        try:
            for block in response['Body'].iter_chunks(chunk_size=1048576):
                digest.update(block); n+=len(block); assert n<=v['max_file']
        finally: response['Body'].close()
        assert digest.hexdigest()==item['sha256'] and n==item['bytes']
    with (stage/'receipt.json').open('x') as f: json.dump({'count':len(objects),'verified':True},f)
else: raise RuntimeError('unsupported_transport_action')
'''


def new_s3_stage(owner: dict) -> tuple[Path, dict]:
    root = Path(owner["data_root"])
    config = json.loads(compose(owner, "config", "--format", "json"))
    binds = [m for m in config["services"]["api"].get("volumes", [])
             if m.get("target") == "/opt/docmind/data"]
    if (len(binds) != 1 or binds[0].get("type") != "bind" or binds[0].get("read_only")
            or contained(Path(binds[0]["source"]), root) != root / "runtime/api"):
        raise BackupError("transport_requires_exact_owned_api_runtime_bind")
    stage = contained(root / "runtime/api" / ("s3-transport-" + uuid.uuid4().hex), root)
    stage.mkdir(parents=False, exist_ok=False)
    private_directory(stage)
    marker = {"owner": OWNER, "project": owner["project_name"], "run_id": owner["run_id"],
              "directory": stage.name, "purpose": "original-transport-only"}
    (stage / "transport-owner.json").write_bytes(canonical(marker))
    if os.name != "nt":
        os.chown(stage, 10001, 10001)
        stage.chmod(0o700)
    return stage, marker


def run_s3_transport(owner: dict, stage: Path, marker: dict, action: str) -> None:
    from scripts.release_environment import _run, compose_command

    values = dict(dotenv_values(owner["env_file"], interpolate=False))
    payload = {"action": action, "directory": stage.name, "marker": marker,
               "access": values["DOCMIND_S3_ROOT_ACCESS_KEY"],
               "secret": values["DOCMIND_S3_ROOT_SECRET_KEY"],
               "region": values.get("DOCMIND_S3_REGION", "us-east-1"),
               "bucket": values["DOCMIND_S3_BUCKET"], "max_file": MAX_FILE,
               "max_total": MAX_TOTAL, "max_files": MAX_FILES}
    # stdin contains a quoted data literal plus the fixed program. No credential argv/file.
    program = "PAYLOAD_JSON=" + repr(json.dumps(payload)) + "\n" + S3_TRANSPORT
    _run(compose_command(owner, "run", "--rm", "--no-deps", "--pull", "never", "-T",
                         "api", "python", "-I", "-"), owner, values,
         input_text=program, timeout=600)


def stage_index(stage: Path, marker: dict) -> list[dict]:
    if json.loads(contained(stage / "transport-owner.json", stage).read_bytes()) != marker:
        raise BackupError("transport_owner_marker_mismatch")
    index = contained(stage / "index.json", stage)
    if index.stat().st_size > 64 * 1024**2:
        raise BackupError("transport_index_size_limit")
    objects = json.loads(index.read_bytes())["objects"]
    if len(objects) > MAX_FILES or sum(item["bytes"] for item in objects) > MAX_TOTAL:
        raise BackupError("transport_size_limit")
    names = {"index.json", "transport-owner.json", "receipt.json"}
    seen = set()
    for item in objects:
        expected = hashlib.sha256(item["key"].encode()).hexdigest() + ".bin"
        if item["file"] != expected or expected in seen or not 0 <= item["bytes"] <= MAX_FILE:
            raise BackupError("transport_filename_hash_or_size_mismatch")
        seen.add(expected)
        path = contained(stage / expected, stage)
        if (not path.is_file() or path.stat().st_nlink != 1
                or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]):
            raise BackupError("transport_original_hash_mismatch")
    names |= seen
    if any(path.name not in names for path in stage.iterdir()):
        raise BackupError("unexpected_transport_staging_file")
    return objects


def clean_s3_stage(stage: Path, marker: dict) -> None:
    """Only this UUID directory and regular, hash-named transfer files may be removed."""
    if (not re.fullmatch(r"s3-transport-[0-9a-f]{32}", stage.name)
            or json.loads(contained(stage / "transport-owner.json", stage).read_bytes()) != marker):
        raise BackupError("transport_cleanup_owner_mismatch")
    files = list(stage.iterdir())
    for file in files:
        contained(file, stage)
        if (not file.is_file() or file.stat().st_nlink != 1
                or not (file.name in {"index.json", "transport-owner.json", "receipt.json"}
                        or re.fullmatch(r"[0-9a-f]{64}\.bin", file.name))):
            raise BackupError("transport_cleanup_unexpected_file")
    for file in files:
        file.unlink()
    stage.rmdir()


def export_objects(owner: dict, scratch: Path, output: Path, manifest: dict, key: bytes) -> None:
    del scratch  # Transport uses the API's already owned D-drive bind, never a host S3 port.
    stage, marker = new_s3_stage(owner)
    try:
        run_s3_transport(owner, stage, marker, "export")
        objects = stage_index(stage, marker)
        manifest["objects"] = []
        values = dotenv_values(owner["env_file"], interpolate=False)
        manifest["object_bucket"] = {"name": values["DOCMIND_S3_BUCKET"],
                                     "versioning": "unversioned",
                                     "application_versions": "distinct original object keys"}
        for item in objects:
            name = f"s3/{len(manifest['objects']):08d}.bin"
            _artifact(stage / item["file"], name, output, manifest, key)
            manifest["objects"].append({"key": item["key"], "artifact_path": name,
                                        "metadata": item["metadata"], "tags": item["tags"]})
        manifest["checkpoints"]["originals"] = {
            "captured_at": utc(), "count": len(objects), "transport": "owned-api-one-shot-stdin",
            "strategy": "S3 logical bytes+metadata+tags over internal network; no IAM secrets",
        }
    finally:
        clean_s3_stage(stage, marker)


def restore_objects(owner: dict, manifest: dict, staging: Path) -> None:
    values = dotenv_values(owner["env_file"], interpolate=False)
    if values["DOCMIND_S3_BUCKET"] != manifest["object_bucket"]["name"]:
        raise BackupError("target_s3_bucket_contract_mismatch")
    stage, marker = new_s3_stage(owner)
    try:
        objects = []
        details = {a["path"]: a for a in manifest["artifacts"]}
        for item in manifest["objects"]:
            source = contained(staging / relative_name(item["artifact_path"]), staging)
            filename = hashlib.sha256(item["key"].encode()).hexdigest() + ".bin"
            target = stage / filename
            if shutil.disk_usage(stage).free <= source.stat().st_size + 64 * 1024**2:
                raise BackupError("transport_insufficient_disk_space")
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            detail = details[item["artifact_path"]]
            objects.append({"key": item["key"], "file": filename, "bytes": detail["bytes"],
                            "sha256": detail["sha256"], "metadata": item["metadata"],
                            "tags": item["tags"]})
        (stage / "index.json").write_bytes(canonical({"objects": objects}))
        stage_index(stage, marker)
        run_s3_transport(owner, stage, marker, "restore")
        stage_index(stage, marker)
        receipt = json.loads(contained(stage / "receipt.json", stage).read_bytes())
        if receipt != {"count": len(objects), "verified": True}:
            raise BackupError("transport_restore_receipt_invalid")
    finally:
        clean_s3_stage(stage, marker)


def encrypt_stream(source: BinaryIO, destination: BinaryIO, key: bytes, context: bytes) -> dict:
    salt, prefix = os.urandom(32), os.urandom(8)
    destination.write(MAGIC + salt + prefix)
    file_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt,
                    info=b"docmind-release-file-v1").derive(key)
    aes = AESGCM(file_key)
    digest, total, index = hashlib.sha256(), 0, 0
    while True:
        block = source.read(CHUNK)
        total += len(block)
        if total > MAX_FILE or index >= 2**32:
            raise BackupError("artifact_size_limit")
        final = not block
        nonce = prefix + struct.pack(">I", index)
        ciphertext = aes.encrypt(nonce, block, context + struct.pack(">I?", index, final))
        destination.write(struct.pack(">I", len(ciphertext)) + ciphertext)
        digest.update(block)
        if final:
            break
        index += 1
    return {"bytes": total, "sha256": digest.hexdigest(), "chunks": index + 1}


def decrypt_stream(source: BinaryIO, destination: BinaryIO, key: bytes, context: bytes) -> dict:
    header = source.read(len(MAGIC) + 40)
    if len(header) != len(MAGIC) + 40 or not header.startswith(MAGIC):
        raise BackupError("invalid_encryption_header")
    file_key = HKDF(algorithm=hashes.SHA256(), length=32,
                    salt=header[len(MAGIC):-8], info=b"docmind-release-file-v1").derive(key)
    aes, prefix = AESGCM(file_key), header[-8:]
    digest, total, index = hashlib.sha256(), 0, 0
    while True:
        size_raw = source.read(4)
        if len(size_raw) != 4:
            raise BackupError("truncated_artifact")
        size = struct.unpack(">I", size_raw)[0]
        if size < 16 or size > CHUNK + 16:
            raise BackupError("invalid_chunk_length")
        encrypted = source.read(size)
        if len(encrypted) != size or index >= 2**32:
            raise BackupError("truncated_artifact")
        final = size == 16
        try:
            block = aes.decrypt(
                prefix + struct.pack(">I", index), encrypted,
                context + struct.pack(">I?", index, final),
            )
        except InvalidTag as exc:
            raise BackupError("artifact_authentication_failed") from exc
        total += len(block)
        if total > MAX_FILE:
            raise BackupError("artifact_size_limit")
        digest.update(block)
        destination.write(block)
        if final:
            if source.read(1):
                raise BackupError("trailing_artifact_bytes")
            return {"bytes": total, "sha256": digest.hexdigest(), "chunks": index + 1}
        index += 1


def seal_manifest(manifest: dict, key: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, b"", canonical(manifest))


def authenticate_manifest(manifest: dict, tag: bytes, key: bytes) -> None:
    try:
        AESGCM(key).decrypt(tag[:12], tag[12:], canonical(manifest))
    except (InvalidTag, ValueError) as exc:
        raise BackupError("manifest_authentication_failed") from exc


def _artifact(source: Path, name: str, output: Path, manifest: dict, key: bytes) -> None:
    if len(manifest["artifacts"]) >= MAX_FILES:
        raise BackupError("too_many_artifacts")
    relative_name(name)
    encrypted_name = f"artifacts/{len(manifest['artifacts']):08d}.aesgcm"
    destination = output / encrypted_name
    with source.open("rb") as plain, destination.open("xb") as encrypted:
        detail = encrypt_stream(plain, encrypted, key, name.encode())
    detail.update({"path": name, "encrypted_path": encrypted_name,
                   "encrypted_bytes": destination.stat().st_size,
                   "encrypted_sha256": sha(destination), "captured_at": utc()})
    metadata = source.stat()
    detail["filesystem"] = {"mode": metadata.st_mode & 0o777,
                            "uid": metadata.st_uid, "gid": metadata.st_gid}
    manifest["artifacts"].append(detail)
    manifest["total_bytes"] = manifest.get("total_bytes", 0) + detail["bytes"]
    if manifest["total_bytes"] > MAX_TOTAL:
        raise BackupError("backup_total_size_limit")


def _stop(containers: list[dict]) -> None:
    if containers:
        command(["docker", "stop", "--time", "90", *[c["Id"] for c in containers]])


def wait_owned_condition(container: dict, condition: str, *, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while True:
        current = json.loads(command(["docker", "inspect", container["Id"]]))[0]
        if current["Id"] != container["Id"]:
            raise BackupError("dependency_container_identity_changed")
        state = current["State"]
        if condition == "service_completed_successfully":
            passed = state["Status"] == "exited" and state.get("ExitCode") == 0
        elif condition == "service_healthy":
            if "Health" not in state:
                raise BackupError("dependency_requires_missing_healthcheck")
            passed = state.get("Running") and state["Health"]["Status"] == "healthy"
        elif condition == "service_started":
            passed = state.get("Running", False)
        else:
            raise BackupError("unsupported_owned_dependency_condition")
        if passed:
            return
        if time.monotonic() >= deadline:
            raise BackupError("owned_dependency_condition_timeout")
        time.sleep(1)


def wait_owned_api_ready(container: dict, *, timeout: float = 180) -> None:
    """Probe real internal API JSON before starting an edge that resolves its DNS name."""
    program = (
        "import json,urllib.request;"
        "r=urllib.request.urlopen('http://127.0.0.1:8000/health/ready',timeout=7);"
        "assert r.status==200 and r.headers.get_content_type()=='application/json';"
        "assert json.loads(r.read(65536))['status']=='ready'"
    )
    deadline = time.monotonic() + timeout
    while True:
        try:
            command(["docker", "exec", container["Id"], "python", "-I", "-c", program])
            return
        except BackupError:
            if time.monotonic() >= deadline:
                raise BackupError("owned_api_json_readiness_timeout") from None
            time.sleep(1)


def resume_owned_services(owner: dict, running: dict[str, dict],
                          configuration: dict | None = None) -> dict:
    """Start only the original IDs, honoring Compose dependency conditions and edge order."""
    configuration = configuration or json.loads(compose(owner, "config", "--format", "json"))
    current = inventory(owner)
    if any(name not in current or current[name]["Id"] != saved["Id"]
           for name, saved in running.items()):
        raise BackupError("resume_original_owned_container_id_changed")
    dependencies = {name: configuration["services"][name].get("depends_on", {})
                    for name in running}
    pending = set(running)
    order, actions = [], []
    while pending:
        eligible = [name for name in sorted(pending)
                    if not (set(dependencies[name]) & pending)]
        if "frontend" in eligible and len(pending) > 1:
            eligible.remove("frontend")
        if not eligible:
            raise BackupError("resume_dependency_cycle_or_edge_order_conflict")
        name = eligible[0]
        for dependency, settings in dependencies[name].items():
            if dependency not in current:
                if settings.get("required", True):
                    raise BackupError("resume_owned_dependency_missing")
                continue
            condition = settings.get("condition", "service_started")
            if dependency not in running and condition != "service_completed_successfully":
                if not current[dependency]["State"].get("Running"):
                    raise BackupError("resume_will_not_start_previously_stopped_dependency")
            wait_owned_condition(current[dependency], condition)
        if name == "frontend":
            if "api" not in running:
                raise BackupError("resume_frontend_requires_originally_running_api")
            wait_owned_condition(current["api"], "service_healthy")
            wait_owned_api_ready(current["api"])
        live = json.loads(command(["docker", "inspect", running[name]["Id"]]))[0]
        if not live["State"].get("Running"):
            command(["docker", "start", running[name]["Id"]])
            action = "started_original_id"
        else:
            action = "original_id_already_running"
        wait_owned_condition(running[name], "service_started")
        actions.append({"service": name, "container_id": running[name]["Id"], "action": action})
        order.append(name)
        pending.remove(name)
    return {"status": "original_running_services_resumed_in_dependency_order", "at": utc(),
            "order": order, "actions": actions, "previously_stopped_services_started": False}


def wait_postgres_final_tcp(cid: str, admin: str, database: str) -> None:
    """The entrypoint's temporary Unix-socket server is never an import readiness gate."""
    for attempt in range(60):
        try:
            command(["docker", "exec", cid, "pg_isready", "-h", "127.0.0.1",
                     "-U", admin, "-d", database])
            return
        except BackupError:
            if attempt == 59:
                raise BackupError("restored_postgres_final_tcp_readiness_timeout") from None
            time.sleep(1)


def create_backup(owner_path: Path, output: Path, key_file: Path) -> dict:
    owner = load_owner(owner_path)
    output = contained(output, LAB_ROOT)
    root = Path(owner["data_root"])
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise BackupError("backup_must_be_outside_source_run")
    require_ephemeral_cache_directory(root)
    key = read_key(key_file, create=True)
    containers = inventory(owner)
    configuration = json.loads(compose(owner, "config", "--format", "json"))
    if not all(service in containers and containers[service]["State"]["Running"]
               for service in (*DATABASES, "objects")):
        raise BackupError("owned_postgres_and_objects_must_be_running")
    output.mkdir(parents=True, exist_ok=False)
    private_directory(output)
    (output / "artifacts").mkdir()
    scratch = output / "scratch"
    scratch.mkdir()
    private_directory(scratch)
    running = {name: c for name, c in containers.items() if c["State"]["Running"]}
    manifest = {
        "schema_version": 1, "format": "docmind-release-backup-v1",
        "epoch": str(uuid.uuid4()), "started_at": utc(), "status": "in_progress",
        "source_project": owner["project_name"], "source_run": owner["run_id"],
        "owner_sha256": sha(owner_path), "environment_sha256": owner["env_sha256"],
        "compose_sha256": {str(Path(p).relative_to(ROOT)): sha(Path(p))
                           for p in owner["compose_files"]},
        "source_revision": owner.get("source_revision", "unknown"),
        "continuity_key_sha256": secret_fingerprints(owner),
        "canonical_origins": canonical_origins(owner),
        "lab_identity": owner.get("lab_identity"),
        "images": {name: {"reference": c["Config"]["Image"], "image_id": c["Image"]}
                   for name, c in containers.items()},
        "consistency": "stop-owned-writers/logical-pg-and-s3/offline-other-bind-files",
        "answer_cache_policy": {"kind": "ephemeral_safe_cold_start", "body_payload": False,
                                "durable_authority": "postgres_and_control_redis"},
        "running_services": sorted(running), "checkpoints": {}, "artifacts": [],
        "directories": [], "directory_metadata": {},
        "state_classes": STATE_CLASSES,
        "limitations": ["Local lab only; offsite/KMS require separately provisioned resources.",
                        "Application/image rollback requires schema compatibility approval.",
                        "A restore receipt does not establish business recovery acceptance."],
    }
    stopped = False
    try:
        stopped = True
        _stop([c for name, c in running.items() if name not in (*DATABASES, "objects")])
        manifest["writers_frozen_at"] = utc()
        for service, (admin, database, _role) in DATABASES.items():
            cid = containers[service]["Id"]
            checkpoint = command([
                "docker", "exec", cid, "psql", "-X", "-v", "ON_ERROR_STOP=1",
                "-U", admin, "-d", database, "-At", "-c",
                "CHECKPOINT; SELECT pg_current_wal_lsn(), current_timestamp, "
                "current_setting('server_version');",
            ]).decode().strip()
            manifest["checkpoints"][service] = checkpoint
            if service == "postgres":
                manifest["alembic_revision"] = command([
                    "docker", "exec", cid, "psql", "-X", "-U", admin, "-d", database,
                    "-At", "-c", "SELECT version_num FROM alembic_version ORDER BY version_num;",
                ]).decode().strip()
            dump = scratch / f"{service}.dump"
            with dump.open("xb") as stream:
                command(["docker", "exec", cid, "pg_dump", "-U", admin, "-d", database,
                         "--format=custom", "--no-owner", "--no-acl"], stdout=stream)
            _artifact(dump, f"database/{service}.dump", output, manifest, key)
            dump.unlink()
        export_objects(owner, scratch, output, manifest, key)
        _stop([c for name, c in running.items() if name in (*DATABASES, "objects")])
        if any(c["State"]["Running"] for c in inventory(owner).values()):
            raise BackupError("owned_writer_still_running")
        manifest["all_services_stopped_at"] = utc()
        require_ephemeral_cache_directory(root)
        for paths in STATE_PATHS.values():
            for directory in paths:
                base = contained(root / directory, root)
                if not base.is_dir():
                    raise BackupError("required_state_directory_missing")
                manifest["directories"].append(directory)
                metadata = base.stat()
                manifest["directory_metadata"][directory] = {
                    "mode": metadata.st_mode & 0o777, "uid": metadata.st_uid,
                    "gid": metadata.st_gid,
                }
                for source in sorted(base.rglob("*")):
                    contained(source, root)
                    if source.is_dir():
                        name = source.relative_to(root).as_posix()
                        manifest["directories"].append(name)
                        metadata = source.stat()
                        manifest["directory_metadata"][name] = {
                            "mode": metadata.st_mode & 0o777, "uid": metadata.st_uid,
                            "gid": metadata.st_gid,
                        }
                    elif source.is_file() and source.stat().st_nlink == 1:
                        _artifact(source, f"state/{source.relative_to(root).as_posix()}",
                                  output, manifest, key)
                    else:
                        raise BackupError("state_link_or_special_file_forbidden")
        manifest.update({"completed_at": utc(), "status": "complete"})
        (output / "manifest.json").write_bytes(canonical(manifest))
        (output / "manifest.auth").write_bytes(seal_manifest(manifest, key))
        return manifest
    except Exception as exc:
        (output / "failure.json").write_bytes(canonical({
            "epoch": manifest["epoch"], "failed_at": utc(), "status": "failed",
            "error": str(exc) if isinstance(exc, BackupError) else type(exc).__name__,
        }))
        raise
    finally:
        # Exact original IDs and running set; dependency conditions precede API/edge startup.
        if stopped:
            try:
                resume = resume_owned_services(owner, running, configuration)
            except BackupError:
                (output / "resume-status.json").write_bytes(canonical({
                    "status": "resume_failed", "epoch": manifest["epoch"], "at": utc(),
                }))
                raise
            else:
                (output / "resume-status.json").write_bytes(canonical({
                    **resume, "epoch": manifest["epoch"],
                }))
        if scratch.exists():
            # Only these exact temporary files beneath this newly created backup directory.
            for service in DATABASES:
                dump = contained(scratch / f"{service}.dump", output)
                dump.unlink(missing_ok=True)
            contained(scratch / "original.bin", output).unlink(missing_ok=True)
            if not any(scratch.iterdir()):
                scratch.rmdir()


def verify_backup(backup: Path, key: bytes, staging: Path) -> dict:
    backup = contained(backup, LAB_ROOT)
    manifest_path = contained(backup / "manifest.json", backup)
    if manifest_path.stat().st_size > 64 * 1024**2:
        raise BackupError("manifest_size_limit")
    manifest = json.loads(manifest_path.read_bytes())
    auth_path = contained(backup / "manifest.auth", backup)
    if auth_path.stat().st_size != 28:
        raise BackupError("invalid_manifest_auth_length")
    authenticate_manifest(manifest, auth_path.read_bytes(), key)
    if (manifest.get("format") != "docmind-release-backup-v1"
            or manifest.get("schema_version") != 1 or manifest.get("status") != "complete"
            or manifest.get("state_classes") != STATE_CLASSES):
        raise BackupError("unsupported_or_incomplete_backup")
    artifacts = manifest["artifacts"]
    policy = manifest.get("answer_cache_policy", {}).get("kind", "ephemeral_safe_cold_start")
    if policy != "ephemeral_safe_cold_start":
        raise BackupError("different_answer_cache_backup_policy_requires_explicit_authorization")
    if any(a["path"].casefold().startswith("state/answer-cache/") for a in artifacts):
        raise BackupError("ephemeral_answer_cache_archive_payload_forbidden")
    if len(artifacts) > MAX_FILES or sum(a["bytes"] for a in artifacts) > MAX_TOTAL:
        raise BackupError("backup_size_limit")
    seen = set()
    allowed = [p for paths in STATE_PATHS.values() for p in paths]
    if not set(allowed).issubset(manifest["directories"]):
        raise BackupError("missing_state_directory")
    for name in manifest["directories"]:
        relative_name(name)
        if not any(name == p or name.startswith(p + "/") for p in allowed):
            raise BackupError("unexpected_state_directory")
    staging.mkdir(parents=False, exist_ok=False)
    private_directory(staging)
    for detail in artifacts:
        name = relative_name(detail["path"])
        if name.casefold() in seen or detail["bytes"] < 0 or detail["bytes"] > MAX_FILE:
            raise BackupError("duplicate_or_oversized_artifact")
        if not 0 < detail["encrypted_bytes"] <= MAX_FILE + (MAX_FILE // CHUNK + 2) * 32:
            raise BackupError("encrypted_artifact_size_limit")
        seen.add(name.casefold())
        if (name not in {f"database/{s}.dump" for s in DATABASES}
                and not re.fullmatch(r"s3/[0-9]{8}\.bin", name) and not any(
            name.startswith("state/" + p + "/") for p in allowed
        )):
            raise BackupError("unexpected_artifact")
        encrypted_name = relative_name(detail["encrypted_path"])
        if not re.fullmatch(r"artifacts/[0-9]{8}\.aesgcm", encrypted_name):
            raise BackupError("unexpected_encrypted_path")
        source = contained(backup / encrypted_name, backup)
        if source.stat().st_size != detail["encrypted_bytes"] or sha(source) != detail[
            "encrypted_sha256"
        ]:
            raise BackupError("encrypted_artifact_hash_mismatch")
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as encrypted, target.open("xb") as plain:
            actual = decrypt_stream(encrypted, plain, key, name.encode())
        if any(actual[k] != detail[k] for k in ("bytes", "sha256", "chunks")):
            raise BackupError("plaintext_artifact_hash_mismatch")
    if not all(f"database/{s}.dump".casefold() in seen for s in DATABASES):
        raise BackupError("missing_database_dump")
    if manifest.get("object_bucket", {}).get("versioning") != "unversioned":
        raise BackupError("unsupported_s3_versioning_contract")
    object_keys = set()
    object_artifacts = set()
    for item in manifest["objects"]:
        if (not isinstance(item["key"], str) or not item["key"] or item["key"] in object_keys
                or item["artifact_path"] not in seen or item["artifact_path"] in object_artifacts
                or not re.fullmatch(r"s3/[0-9]{8}\.bin", item["artifact_path"])):
            raise BackupError("invalid_s3_object_manifest")
        object_keys.add(item["key"])
        object_artifacts.add(item["artifact_path"])
    if object_artifacts != {name for name in seen if name.startswith("s3/")}:
        raise BackupError("unreferenced_s3_artifact")
    return manifest


def require_empty_state_tree(path: Path, root: Path) -> None:
    path = contained(path, root)
    if not path.exists():
        return
    if not path.is_dir():
        raise BackupError("restore_target_state_not_empty")
    # prepare creates the runtime/API/worker hierarchy; empty owned directories are safe.
    for entry in path.rglob("*"):
        contained(entry, root)
        if not entry.is_dir():
            raise BackupError("restore_target_state_not_empty")


def require_ephemeral_cache_directory(root: Path) -> None:
    """No cached answer body may enter this backup policy through leftover RDB/AOF files."""
    try:
        require_empty_state_tree(root / "answer-cache", root)
    except BackupError as exc:
        raise BackupError("ephemeral_answer_cache_persistent_payload_forbidden") from exc


def restore_backup(owner_path: Path, backup: Path, key_file: Path,
                   continuity_owner: Path | None = None) -> dict:
    owner = load_owner(owner_path, fresh=True)
    if inventory(owner):
        raise BackupError("restore_target_already_has_containers")
    root = Path(owner["data_root"])
    for directory in ("postgres", "keycloak-postgres", "objects",
                      *(p for paths in STATE_PATHS.values() for p in paths)):
        candidate = contained(root / directory, root)
        require_empty_state_tree(candidate, root)
    staging = root / "restore-stage"
    manifest = verify_backup(backup, read_key(key_file), staging)
    if manifest["source_run"] == owner["run_id"]:
        raise BackupError("restore_source_and_target_must_differ")
    compatible_storage_images(owner, manifest)
    if canonical_origins(owner) != manifest["canonical_origins"]:
        raise BackupError("restore_must_preserve_canonical_origins_and_issuer")
    continuity = continuity_values(owner, manifest, continuity_owner)
    # Block generic startup before the first write; failure preserves this gate and evidence.
    owner["restore_pending"] = True
    from scripts.release_environment import _save

    _save(owner)
    try:
        apply_continuity(owner, continuity)
        owner["lab_identity"] = manifest.get("lab_identity")
        _save(owner)
        for directory in manifest["directories"]:
            target = contained(root / directory, root)
            target.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                metadata = manifest["directory_metadata"][directory]
                os.chown(target, metadata["uid"], metadata["gid"])
                target.chmod(metadata["mode"])
        state = staging / "state"
        if state.exists():
            for source in state.rglob("*"):
                if source.is_file():
                    target = contained(root / source.relative_to(state), root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open("rb") as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst, CHUNK)
                    if os.name != "nt":
                        name = "state/" + source.relative_to(state).as_posix()
                        detail = next(a for a in manifest["artifacts"] if a["path"] == name)
                        metadata = detail["filesystem"]
                        os.chown(target, metadata["uid"], metadata["gid"])
                        target.chmod(metadata["mode"])
        compose(owner, "up", "--detach", "--no-deps", "postgres", "keycloak-postgres", "objects")
        containers = inventory(owner)
        restore_objects(owner, manifest, staging)
        for service, (admin, database, role) in DATABASES.items():
            cid = containers[service]["Id"]
            wait_postgres_final_tcp(cid, admin, database)
            # Only a newly initialized target may be imported. No DROP/CLEAN/DOWNGRADE.
            count = command([
                "docker", "exec", cid, "psql", "-X", "-U", admin, "-d", database,
                "-At", "-c", "SELECT count(*) FROM pg_class c JOIN pg_namespace n "
                "ON n.oid=c.relnamespace WHERE n.nspname NOT IN ('pg_catalog', "
                "'information_schema') AND n.nspname NOT LIKE 'pg_toast%';",
            ]).decode().strip()
            if count != "0":
                raise BackupError("restore_database_is_not_empty")
            with (staging / "database" / f"{service}.dump").open("rb") as stream:
                command([
                    "docker", "exec", "--interactive", cid, "pg_restore", "-U", admin,
                    "-d", database, "--role", role, "--no-owner", "--no-acl",
                    "--exit-on-error", "--single-transaction",
                ], stdin=stream)
        _stop(list(containers.values()))
        receipt = {"epoch": manifest["epoch"], "target_run": owner["run_id"],
                   "restored_at": utc(), "status": "restored_pending_acceptance",
                   "application_started": False, "source_manifest_sha256": sha(
                       backup / "manifest.json"
                   ), "canonical_origins": manifest["canonical_origins"],
                   "remaining": ["8-state-class business readback and application health",
                                 "target S3 application IAM bootstrap",
                                 "target OpenSearch security credential reconciliation",
                                 "existing Keycloak demo/user credentials from external vault",
                                 "ephemeral cache cold miss/health/authorization isolation"],
                   "answer_cache_policy": {
                       "persistence": "intentionally_ephemeral", "body_restore_required": False,
                       "physical_directory_may_be_empty": True,
                       "acceptance": "cold_miss_health_scope_isolation_and_zero_provider_calls",
                       "durable_authority": "PostgreSQL versions/uncertain fees and control Redis",
                       "external_hmac_continuity_preserved": True,
                   }}
        (root / "restore-receipt.json").write_bytes(canonical(receipt))
        owner.update({"restore_pending": True, "restore_completed": manifest["epoch"]})
        _save(owner)
        # Files are authenticated before any target writes. Keep D-drive staging as evidence.
        return receipt
    except Exception as exc:
        (root / "restore-failure.json").write_bytes(canonical({
            "failed_at": utc(), "error": str(exc) if isinstance(exc, BackupError)
            else type(exc).__name__, "epoch": manifest["epoch"],
        }))
        _stop(list(inventory(owner).values()))
        raise


def restore_reconcile_programs() -> dict[str, str]:
    import inspect

    from scripts.provision_observability_ledger import OWNERSHIP_MARKER, provision
    from scripts.release_environment import S3_BOOTSTRAP

    observer = (
        "import json,sys,time,psycopg\nfrom psycopg import sql\n"
        "ROLE='docmind_observer'\nOWNERSHIP_MARKER=" + repr(OWNERSHIP_MARKER) + "\n"
        + inspect.getsource(provision) + "\n"
        "v=json.load(sys.stdin)\n"
        "for attempt in range(60):\n"
        "    try:\n"
        "        c=psycopg.connect(host='postgres',dbname='docmind',user='docmind_admin',"
        "password=v['DOCMIND_POSTGRES_ADMIN_PASSWORD'],connect_timeout=3); break\n"
        "    except psycopg.OperationalError:\n"
        "        if attempt==59: raise\n"
        "        time.sleep(1)\n"
        "with c: provision(c,v['DOCMIND_OBSERVABILITY_LEDGER_PASSWORD'])\n"
        "with psycopg.connect(host='postgres',dbname='docmind',user='docmind_observer',"
        "password=v['DOCMIND_OBSERVABILITY_LEDGER_PASSWORD'],connect_timeout=3) as c:\n"
        "    c.execute('SELECT * FROM observability_model_usage LIMIT 0')\n"
        "    assert c.execute('SHOW default_transaction_read_only').fetchone()==('on',)\n"
        "    assert c.execute(\"SELECT rolsuper,rolcreatedb,rolcreaterole,rolbypassrls "
        "FROM pg_roles WHERE rolname=current_user\").fetchone()==(False,False,False,False)\n"
        "    assert c.execute(\"SELECT count(*) FROM pg_class c JOIN pg_namespace n "
        "ON c.relnamespace=n.oid WHERE n.nspname='public' AND c.relkind IN ('r','p') "
        "AND has_table_privilege(current_user,c.oid,'INSERT,UPDATE,DELETE')\").fetchone()==(0,)\n"
    )
    search = r'''
import json,sys,ssl,time
import httpx2
v=json.load(sys.stdin)
ctx=ssl.create_default_context(cafile='/run/docmind/opensearch-ca.pem')
for attempt in range(90):
    try:
        with httpx2.Client(verify=ctx,trust_env=False,timeout=5) as c:
            r=c.get('https://opensearch:9200/_cluster/health',
                    auth=('docmind_service',v['DOCMIND_OPENSEARCH_PASSWORD']))
            r.raise_for_status()
            assert isinstance(r.json(),dict)
        break
    except Exception:
        if attempt==89:
            raise RuntimeError('restored_search_service_credential_unavailable') from None
        time.sleep(1)
'''
    return {"s3_application_iam": S3_BOOTSTRAP, "postgres_observer": observer,
            "search_service_authentication": search}


def reconcile_restore(owner_path: Path) -> dict:
    """Target-only infrastructure credential reconciliation; never change domain identities."""
    from scripts.release_environment import _run, compose_command

    owner = load_owner(owner_path)
    root = Path(owner["data_root"])
    restore = json.loads(contained(root / "restore-receipt.json", root).read_bytes())
    if (not owner.get("restore_pending") or owner.get("restore_completed") != restore["epoch"]
            or restore["target_run"] != owner["run_id"]
            or canonical_origins(owner) != restore["canonical_origins"]):
        raise BackupError("reconcile_requires_owned_pending_restored_target")
    containers = inventory(owner)
    writers = {"api", "ingestion-worker", "ingestion-dispatcher", "maintenance-worker",
               "ledger-exporter"}
    if any(c["State"]["Running"] for name, c in containers.items() if name in writers):
        raise BackupError("reconcile_refuses_running_application_writers")
    values = dict(dotenv_values(owner["env_file"], interpolate=False))
    grafana = contained(root / "observability/secrets/grafana-admin-password", root)
    if grafana.read_text(encoding="utf-8").strip() != values["DOCMIND_GRAFANA_ADMIN_PASSWORD"]:
        raise BackupError("reconcile_grafana_external_secret_file_mismatch")
    programs = restore_reconcile_programs()
    intent = {
        "schema_version": 1, "kind": "docmind-restored-infrastructure-reconcile-v1",
        "epoch": restore["epoch"], "target_run": owner["run_id"],
        "source_manifest_sha256": restore["source_manifest_sha256"],
        "owner_sha256": sha(owner_path), "environment_sha256": owner["env_sha256"],
        "canonical_origins": canonical_origins(owner),
        "continuity_key_sha256": secret_fingerprints(owner),
        "program_sha256": {name: hashlib.sha256(source.encode()).hexdigest()
                           for name, source in programs.items()},
        "prohibited": ["domain principal/sub/issuer/password/permission updates",
                       "OpenSearch security-index overwrite", "database migration or downgrade"],
    }
    intent_path = root / "restore-reconcile-intent.json"
    receipt_path = root / "restore-reconcile-receipt.json"
    if intent_path.exists():
        if json.loads(contained(intent_path, root).read_bytes()) != intent:
            raise BackupError("reconcile_intent_binding_changed")
    else:
        with intent_path.open("xb") as stream:
            stream.write(canonical(intent))
    receipt = (json.loads(contained(receipt_path, root).read_bytes()) if receipt_path.exists()
               else {"epoch": restore["epoch"], "target_run": owner["run_id"],
                     "intent_sha256": sha(intent_path), "steps": {}, "status": "in_progress"})
    if receipt.get("intent_sha256") != sha(intent_path):
        raise BackupError("reconcile_receipt_intent_mismatch")
    if receipt.get("status") == "infrastructure_reconciled_pending_acceptance":
        return receipt
    try:
        compose(owner, "up", "--detach", "--no-deps", "--no-build", "--pull", "never",
                "postgres", "objects", "opensearch")
        inventory(owner)
        for name, source in programs.items():
            if receipt["steps"].get(name, {}).get("status") == "passed":
                continue  # Completed step receipts prevent blind infrastructure write replay.
            _run(compose_command(owner, "run", "--rm", "--no-deps", "--pull", "never", "-T",
                                 "api", "python", "-I", "-c", source), owner, values,
                 input_text=json.dumps(values), timeout=360)
            receipt["steps"][name] = {"status": "passed", "verified_at": utc(),
                                      "program_sha256": intent["program_sha256"][name]}
            receipt_path.write_bytes(canonical(receipt))
        receipt.update({"status": "infrastructure_reconciled_pending_acceptance",
                        "completed_at": utc(), "restore_pending": True,
                        "grafana_admin_secret": "external_password_and_private_file_preserved",
                        "actor_pseudonym": "external_key_preserved",
                        "domain_identity_writes": False, "application_started": False})
        receipt_path.write_bytes(canonical(receipt))
        return receipt
    except Exception as exc:
        receipt.update({"status": "failed_pending_resume", "failed_at": utc(),
                        "error": str(exc) if isinstance(exc, BackupError) else type(exc).__name__})
        receipt_path.write_bytes(canonical(receipt))
        raise BackupError("restore_infrastructure_reconcile_failed_receipt_retained") from None


def accept_restore(owner_path: Path, report_path: Path) -> dict:
    """Clear the writer gate only after an explicit, hash-bound full acceptance report."""
    owner = load_owner(owner_path)
    root = Path(owner["data_root"])
    receipt = json.loads(contained(root / "restore-receipt.json", root).read_bytes())
    report_path = contained(report_path, LAB_ROOT)
    report = json.loads(report_path.read_bytes())
    if (not owner.get("restore_pending") or not owner.get("restore_completed")
            or report.get("epoch") != receipt["epoch"]
            or report.get("target_run") != owner["run_id"]
            or report.get("source_manifest_sha256") != receipt["source_manifest_sha256"]
            or canonical_origins(owner) != receipt["canonical_origins"]):
        raise BackupError("restore_acceptance_binding_mismatch")
    checks = report.get("checks", {})
    if set(checks) != {*STATE_CLASSES, "application_health"}:
        raise BackupError("restore_requires_all_state_classes_and_application_health")
    for check in checks.values():
        evidence = check.get("evidence_files", [])
        if check.get("status") != "passed" or not evidence:
            raise BackupError("restore_acceptance_incomplete")
        for item in evidence:
            path = contained(Path(item["path"]), LAB_ROOT)
            if sha(path) != item["sha256"]:
                raise BackupError("restore_acceptance_evidence_hash_mismatch")
    from scripts.release_environment import _save

    owner.update({"restore_pending": False, "restore_accepted_at": utc(),
                  "restore_acceptance_sha256": sha(report_path)})
    _save(owner)
    return {"status": "restore_accepted", "epoch": receipt["epoch"],
            "target_run": owner["run_id"], "acceptance_sha256": sha(report_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "restore", "reconcile", "accept"))
    parser.add_argument("--owner", type=Path, required=True)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--acceptance-report", type=Path)
    parser.add_argument("--continuity-owner", type=Path,
                        help="External retained source owner for Redis/cache continuity keys")
    args = parser.parse_args()
    try:
        if args.action == "create" and args.output and args.key_file:
            result = create_backup(args.owner, args.output, args.key_file)
            print(json.dumps({"status": result["status"], "epoch": result["epoch"]}))
        elif args.action == "restore" and args.backup and args.key_file:
            print(json.dumps(restore_backup(args.owner, args.backup, args.key_file,
                                            args.continuity_owner)))
        elif args.action == "accept" and args.acceptance_report:
            print(json.dumps(accept_restore(args.owner, args.acceptance_report)))
        elif args.action == "reconcile":
            result = reconcile_restore(args.owner)
            print(json.dumps({"status": result["status"], "target_run": result["target_run"],
                              "restore_pending": True}))
        else:
            parser.error("create/restore require --key-file and --output/--backup; "
                         "accept requires --acceptance-report")
    except (BackupError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)
                          if isinstance(exc, BackupError) else type(exc).__name__}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
