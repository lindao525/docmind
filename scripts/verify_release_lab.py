"""Real, model-free fixture and read-only recovery proofs for owned lesson-28 labs.

The 1024-dimensional numeric vector and uncertain fee row are synthetic storage
fixtures, never evidence of embedding quality, a provider call, or a cloud bill.
Only seed writes application/service fixtures. Verify never repairs restored state.
Credentials stay in memory and container stdin; CLI output contains paths and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import requests

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import release_environment as release
from scripts.keycloak_demo import KeycloakDemoError, authorization_code_login

LAB_ROOT = release.ROOT / "data/lesson28"
STATE_CLASSES = (
    "postgres",
    "identity",
    "originals",
    "vector",
    "keyword",
    "task_queue",
    "resource_control",
    "observability",
    "application_health",
)
SCHEMA = "docmind-release-lab-proof-v1"
SYNTHETIC = "SYNTHETIC lesson28 storage recovery only; no provider call or cloud bill"
CACHE_RECOVERY_POLICY = "ephemeral_empty_safe_cold_start"


def cache_recovery_decision(path: Path, approved_sha256: str) -> dict:
    path = contained(path)
    raw = path.read_bytes()
    require(
        bool(re.fullmatch(r"[0-9a-f]{64}", approved_sha256)) and digest(raw) == approved_sha256,
        "cache_recovery_decision_hash_mismatch",
    )
    value = json.loads(raw)
    require(
        value.get("schema") == "docmind-lesson28-answer-cache-recovery-decision-v1"
        and value.get("policy") == CACHE_RECOVERY_POLICY
        and value.get("source") == "Explicit human reply in this task"
        and isinstance(value.get("user_answer"), str)
        and bool(value["user_answer"].strip())
        and value.get("original_failed_attempt_retained") is True
        and value.get("new_cache_body_persistence_authorized") is False
        and value.get("backup_manifest_modified") is False
        and set(value.get("required_checks", []))
        == {
            "Original cache fixture absent after fresh restore",
            "Redis healthy with configured scoped identity",
            "Wrong authentication rejected",
            "Trusted cache cold miss without a model call",
            "Tenant and source authorization boundaries preserved",
        },
        "cache_recovery_decision_policy_mismatch",
    )
    return {
        "policy": CACHE_RECOVERY_POLICY,
        "evidence_file": {"path": str(path), "sha256": digest(raw)},
    }


def cache_runtime_configuration(manifest: dict, values: dict) -> dict:
    # Read the actual mounted file inside the owned running cache container.
    # CONFIG is intentionally forbidden to the application ACL; do not expand it.
    raw = release._run(
        release.compose_command(
            manifest, "exec", "-T", "answer-cache", "cat", "/usr/local/etc/redis/redis.conf"
        ),
        manifest,
        values,
    )
    pairs = [shlex.split(line, comments=True) for line in raw.splitlines()]
    require(
        not any(pair and pair[0].lower() == "include" for pair in pairs),
        "cache_configuration_include_not_supported",
    )
    append = [pair[1:] for pair in pairs if pair and pair[0].lower() == "appendonly"]
    save_values = [pair[1:] for pair in pairs if pair and pair[0].lower() == "save"]
    require(append == [["no"]] and save_values == [[""]], "cache_ephemeral_configuration_mismatch")
    return {
        "appendonly": "no",
        "save": "",
        "runtime_config_sha256": digest(raw.encode()),
        "read_from_owned_container": True,
        "application_acl_expanded": False,
    }


def legacy_cache_isolation_evidence() -> dict:
    runtime_path = release.ROOT / "data/lesson22/runtime-redis-verification.json"
    http_path = release.ROOT / "data/lesson22/http-verification.json"
    runtime, http = (json.loads(path.read_bytes()) for path in (runtime_path, http_path))
    cache = runtime["new_redis_instances"]["answer-cache"]
    private = http["phases"]["private"]
    require(
        cache["default_user_disabled"] is True
        and "GET" in cache["denied_commands_verified"]
        and cache["denied_key_access_verified"] == [{"command": "GETRANGE", "key": "outside:proof"}]
        and cache["payload_persistence_files_absent"] is True
        and http["status"] == private["status"] == "verified"
        and private["admin_same_exact_question"]["cache"]["state"] == "miss",
        "legacy_cache_isolation_evidence_invalid",
    )
    return {
        "historical_only": True,
        "executed_again": False,
        "source_files": [
            {"path": str(path), "sha256": digest(path.read_bytes())}
            for path in (runtime_path, http_path)
        ],
        "acl_outside_namespace_denied": True,
        "private_principal_same_question_miss": True,
        "new_model_requests": 0,
    }


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise release.ReleaseError(reason)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def contained(path: Path, parent: Path = LAB_ROOT) -> Path:
    absolute = path.absolute()
    require(
        absolute.resolve() == absolute and absolute.is_relative_to(parent.resolve()),
        "lab_evidence_outside_owned_lesson28_or_link",
    )
    if os.name == "nt":
        require(absolute.drive.upper() == "D:", "lab_data_requires_d_drive")
    for part in (absolute, *absolute.parents):
        require(
            not part.is_symlink() and not (hasattr(part, "is_junction") and part.is_junction()),
            "lab_linked_path_refused",
        )
        if part == parent:
            break
    return absolute


def save(path: Path, value: object) -> dict:
    path = contained(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=True, indent=2) + "\n")
    return {"path": str(path), "sha256": digest(path.read_bytes())}


def load_lab(owner: Path, *, running: bool = True) -> tuple[dict, dict]:
    contained(owner)
    manifest, values = release.load_owned(owner)
    require(
        manifest.get("mode") == "lab" and manifest.get("topology") == release.LAB_TOPOLOGY,
        "owned_frontend_edge_lab_required",
    )
    require(
        manifest.get("ports") == {"DOCMIND_LAB_PORT": 28000},
        "lab_requires_canonical_loopback_28000",
    )
    if running:
        # A restored target may retain the writer gate while independently started
        # by the recovery operator. Do not clear it or call up/down here.
        require(
            manifest.get("state") == "running" or manifest.get("restore_completed"),
            "lab_not_running",
        )
    identity = manifest.get("lab_identity")
    require(isinstance(identity, dict), "lab_identity_missing")
    for key in ("organization", "knowledge_base", "principal", "subject"):
        UUID(identity[key])
    return manifest, values


def scope_headers(identity: dict, token: str) -> dict:
    return {
        "Authorization": "Bearer " + token,
        "X-DocMind-Organization-ID": identity["organization"],
        "X-DocMind-Knowledge-Base-ID": identity["knowledge_base"],
    }


def credentials(manifest: dict) -> tuple[str, str]:
    relative = "keycloak/realm/docmind-realm.json"
    path = contained(Path(manifest["data_root"]) / relative)
    native_relative = str(path.relative_to(Path(manifest["data_root"])))
    expected_sha = manifest["files_sha256"].get(native_relative)
    if expected_sha is None:
        expected_sha = manifest["files_sha256"].get(relative)
    require(
        digest(path.read_bytes()) == expected_sha,
        "lab_realm_import_hash_mismatch",
    )
    realm = json.loads(path.read_bytes())
    matching = [
        user for user in realm["users"] if user.get("id") == manifest["lab_identity"]["subject"]
    ]
    require(len(matching) == 1, "lab_identity_not_in_owned_realm")
    user = matching[0]
    passwords = [
        item["value"]
        for item in user.get("credentials", [])
        if item.get("type") == "password" and not item.get("temporary")
    ]
    require(len(passwords) == 1, "lab_owned_realm_password_missing")
    return user["username"], passwords[0]


class PublicAPI:
    def __init__(self, values: dict, identity: dict, credential_owner: dict):
        self.origin = values["DOCMIND_PUBLIC_ORIGIN"]
        self.identity = identity
        self.client = requests.Session()
        self.client.trust_env = False
        ready = self.client.get(self.origin + "/health/ready", timeout=30, allow_redirects=False)
        require(
            ready.status_code == 200 and ready.json().get("status") == "ready",
            "lab_application_not_ready",
        )
        discovery = self.client.get(
            values["DOCMIND_OIDC_ISSUER"] + "/.well-known/openid-configuration",
            timeout=30,
            allow_redirects=False,
        )
        require(
            discovery.status_code == 200
            and discovery.json().get("issuer") == values["DOCMIND_OIDC_ISSUER"],
            "lab_public_oidc_issuer_mismatch",
        )
        username, password = credentials(credential_owner)
        # Mature code/PKCE flow refuses redirects outside this canonical issuer.
        tokens = authorization_code_login(
            username,
            password,
            issuer=values["DOCMIND_OIDC_ISSUER"],
            client_id=values["DOCMIND_OIDC_CLIENT_ID"],
            redirect_uri=self.origin + "/auth/callback",
        )
        self.headers = scope_headers(identity, tokens["access_token"])

    def close(self) -> None:
        self.headers.clear()
        self.client.close()

    def request(self, method: str, path: str, *, expected=(200,), headers=None, **kwargs):
        require(path.startswith(("/api/v1/", "/health/", "/realms/")), "lab_public_path_refused")
        require(
            not re.search(r"/(answers|ingestion|embeddings|indexes)(/|$)", path),
            "lab_model_or_ingestion_path_refused",
        )
        require(
            method == "GET"
            or (
                method == "POST"
                and (
                    path == "/api/v1/documents"
                    or re.fullmatch(r"/api/v1/documents/[0-9a-f-]+/chunk-sets", path)
                )
            ),
            "lab_mutation_path_refused",
        )
        response = self.client.request(
            method,
            self.origin + path,
            headers=self.headers if headers is None else headers,
            timeout=45,
            allow_redirects=False,
            **kwargs,
        )
        require(
            response.status_code in expected, "lab_public_http_status_" + str(response.status_code)
        )
        return response


def topology(manifest: dict, values: dict) -> dict:
    # check validates ownership labels, full 21-service config, mounts and network
    # isolation. ps checks the actual running instances, never another project.
    release.check(Path(manifest["data_root"]) / "owner.json")
    raw = release._run(
        release.compose_command(manifest, "ps", "--all", "--format", "json"), manifest, values
    )
    rows = (
        json.loads(raw)
        if raw.strip().startswith("[")
        else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )
    actual = {row["Service"]: row for row in rows}
    # up executes migrate with run --rm, so its successful container is normally
    # absent. Its execution is proven again by the exact PostgreSQL revision.
    expected_runtime = set(release.SERVICES) - {"migrate"}
    require(
        set(actual) in (expected_runtime, set(release.SERVICES)),
        "lab_actual_service_inventory_mismatch",
    )
    safe = {}
    for service, row in actual.items():
        if service == "migrate":
            require(
                row.get("State") == "exited" and int(row.get("ExitCode", -1)) == 0,
                "lab_migration_not_successful",
            )
        else:
            require(
                row.get("State") == "running" and row.get("Health") in ("healthy", ""),
                "lab_service_not_running_or_healthy_" + service,
            )
        safe[service] = {key: row.get(key) for key in ("State", "Health", "ExitCode")}
    return {
        "project": manifest["project"],
        "configured_component_count": len(release.SERVICES),
        "running_service_count": len(expected_runtime),
        "migration_execution": "owned one-shot; exact alembic0014 checked in PostgreSQL proof",
        "services": safe,
        "public_origin": values["DOCMIND_PUBLIC_ORIGIN"],
        "backend_network": "internal",
    }


# Fixed trusted program: no caller-provided code, endpoints, SQL or command strings.
# It runs only on the exact owned Compose api image and writes a credential-free
# result into its already verified D-drive runtime bind. All secrets use stdin.
SERVICE_PROGRAM = r"""
import hashlib,hmac,json,sys,ssl,time
from pathlib import Path
from types import SimpleNamespace
import psycopg
from psycopg.types.json import Jsonb
from redis import Redis
from redis.exceptions import AuthenticationError
import httpx2
v=json.load(sys.stdin)
f=v['_fixture']; seed=v['_seed']; expected=v.get('_expected')
def need(value,reason):
    if not value: raise RuntimeError(reason)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def canon(value): return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def trace_rows(node):
    rows=[]
    if isinstance(node,list):
        for item in node: rows.extend(trace_rows(item))
    elif isinstance(node,dict):
        if 'spanId' in node:
            attrs={item['key']:next(iter(item.get('value',{}).values()),None) for item in node.get('attributes',[])}
            rows.append({'span_id':node['spanId'],'operation':attrs.get('operation'),'route':attrs.get('route'),'status_code':attrs.get('status_code')})
        else:
            for item in node.values(): rows.extend(trace_rows(item))
    return rows
out={}
with psycopg.connect(host='postgres',dbname='docmind',user='docmind_admin',password=v['DOCMIND_POSTGRES_ADMIN_PASSWORD'],connect_timeout=10) as c:
    if not seed: c.execute('SET TRANSACTION READ ONLY')
    if seed:
        c.execute('CREATE TABLE IF NOT EXISTS lesson28_recovery_fixture (id uuid PRIMARY KEY, marker text NOT NULL, marker_sha256 varchar(64) NOT NULL)')
        c.execute('INSERT INTO lesson28_recovery_fixture(id,marker,marker_sha256) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING',(f['id'],f['marker'],sha(f['marker'].encode())))
        c.execute('INSERT INTO model_calls(id,job_id,budget_month,model,operation,profile_sha256,status,amount_micro_cny,reserved_tokens,reported_tokens,details) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s) ON CONFLICT DO NOTHING',(f['fee_id'],f['id'],f['month'],'synthetic-storage-fixture-not-provider','recovery_fixture',sha(f['marker'].encode()),'uncertain',123,7,Jsonb({'synthetic':True,'purpose':'lesson28 recovery only; no provider call or cloud bill','fixture_id':f['id']})))
    row=c.execute('SELECT id,marker,marker_sha256 FROM lesson28_recovery_fixture WHERE id=%s',(f['id'],)).fetchone()
    need(row is not None and row[1:]==(f['marker'],sha(f['marker'].encode())),'pg_fixture_missing_or_changed')
    fee=c.execute('SELECT id,job_id,budget_month,model,operation,profile_sha256,status,amount_micro_cny,reserved_tokens,reported_tokens,details FROM model_calls WHERE id=%s',(f['fee_id'],)).fetchone()
    need(fee is not None and str(fee[1])==f['id'] and fee[2]==f['month'] and fee[3]=='synthetic-storage-fixture-not-provider' and fee[4]=='recovery_fixture' and fee[5]==sha(f['marker'].encode()) and fee[6]=='uncertain' and fee[7]==123 and fee[8]==7 and fee[9] is None and fee[10].get('synthetic') is True and fee[10].get('fixture_id')==f['id'],'synthetic_reservation_changed')
    identity=v['_identity']
    binding=c.execute('SELECT external_issuer,external_subject,active FROM principals WHERE id=%s',(identity['principal'],)).fetchone()
    need(binding==(v['DOCMIND_OIDC_ISSUER'],identity['subject'],True),'restored_identity_binding_mismatch')
    membership=c.execute('SELECT role,active FROM organization_memberships WHERE organization_id=%s AND principal_id=%s',(identity['organization'],identity['principal'])).fetchone()
    need(membership==('admin',True),'owned_membership_changed')
    migration=c.execute('SELECT version_num FROM alembic_version').fetchall()
    need(migration==[('0014_observability_context',)],'migration_not_0014')
    out['postgres']={'fixture':[str(row[0]),row[1],row[2]],'reservation':json.loads(json.dumps(fee,default=str)),'migration':migration[0][0],'model_calls_count':c.execute('SELECT count(*) FROM model_calls').fetchone()[0]}
    out['identity']={'issuer':binding[0],'subject':binding[1],'principal':identity['principal'],'organization':identity['organization'],'knowledge_base':identity['knowledge_base'],'organization_role':membership[0]}
vector=[(i+1)/1024 for i in range(1024)]
payload={'synthetic':True,'fixture_id':f['id'],'marker_sha256':sha(f['marker'].encode()),'purpose':'deterministic numeric fixture; not an embedding'}
with httpx2.Client(timeout=30,trust_env=False) as h:
    base='http://qdrant:6333/collections/'+f['collection']
    headers={'api-key':v['DOCMIND_QDRANT_API_KEY']}
    if seed:
        r=h.get(base,headers=headers)
        if r.status_code==404:
            r=h.put(base,headers=headers,json={'vectors':{'size':1024,'distance':'Cosine'}});r.raise_for_status()
        else:r.raise_for_status()
        r=h.post(base+'/points',headers=headers,json={'ids':[f['id']],'with_vector':True,'with_payload':True});r.raise_for_status()
        if not r.json()['result']:
            r=h.put(base+'/points?wait=true',headers=headers,json={'points':[{'id':f['id'],'vector':vector,'payload':payload}]});r.raise_for_status()
    r=h.get(base,headers=headers);r.raise_for_status();info=r.json()['result']
    r=h.post(base+'/points',headers=headers,json={'ids':[f['id']],'with_vector':True,'with_payload':True});r.raise_for_status()
    points=r.json()['result'];need(len(points)==1 and points[0]['payload']==payload,'qdrant_fixture_mismatch')
    p=points[0];need(info['points_count']==1 and info['config']['params']['vectors']['size']==1024,'qdrant_shape_mismatch')
    # Qdrant Cosine normalizes on write. Hash the actual readback, not assumed floats.
    out['vector']={'collection':f['collection'],'point_id':p['id'],'point_count':info['points_count'],'dimension':1024,'payload_sha256':sha(canon(p['payload'])),'stored_vector_sha256':sha(canon(p['vector'])),'not_a_real_embedding':True}
mapping={'properties':{'marker':{'type':'keyword'},'text':{'type':'text'},'synthetic':{'type':'boolean'}}}
doc={'marker':f['id'],'text':f['marker'],'synthetic':True}
with httpx2.Client(timeout=30,trust_env=False,verify=ssl.create_default_context(cafile='/run/docmind/opensearch-ca.pem'),auth=('docmind_service',v['DOCMIND_OPENSEARCH_PASSWORD'])) as h:
    base='https://opensearch:9200/'+f['index']
    if seed:
        r=h.get(base+'/_mapping')
        if r.status_code==404:
            r=h.put(base,json={'mappings':mapping});r.raise_for_status()
        else:r.raise_for_status()
        r=h.get(base+'/_doc/'+f['id'])
        if r.status_code==404:
            r=h.put(base+'/_create/'+f['id']+'?refresh=true',json=doc);r.raise_for_status()
        else:r.raise_for_status()
    r=h.get(base+'/_doc/'+f['id']);r.raise_for_status();stored=r.json()['_source']
    r=h.get(base+'/_mapping');r.raise_for_status();actual=r.json()[f['index']]['mappings']
    r=h.get(base+'/_count');r.raise_for_status();count=r.json()['count']
    need(stored==doc and actual==mapping and count==1,'opensearch_fixture_mismatch')
    out['keyword']={'index':f['index'],'document_id':f['id'],'document_count':count,'text_sha256':sha(stored['text'].encode()),'mapping_sha256':sha(canon(actual))}
for host,user,password,key,prefix in [('redis','docmind_broker','DOCMIND_REDIS_PASSWORD','task_queue','l28fixture:'),('resource-control','docmind_control','DOCMIND_CONTROL_REDIS_PASSWORD','resource_control','dmcontrol:l28fixture:'),('answer-cache','docmind_cache','DOCMIND_ANSWER_CACHE_REDIS_PASSWORD','answer_cache','dmc:l28fixture:')]:
    # STRING values in isolated names cannot be consumed as Celery queue messages.
    name=prefix+f['id'];body=canon({'synthetic':True,'marker':f['marker'],'fixture_id':f['id']})
    with Redis(host=host,port=6379,username=user,password=v[password],socket_timeout=10) as r:
        if seed: r.set(name,body,nx=True)
        stored=r.getrange(name,0,-1) if host=='answer-cache' else r.get(name)
        policy=v.get('_answer_cache_policy')
        if host=='answer-cache' and not seed and policy:
            need(policy['policy']=='ephemeral_empty_safe_cold_start','cache_recovery_policy_not_authorized')
            need(policy['runtime_config']['appendonly']=='no' and policy['runtime_config']['save']=='','cache_recovery_configuration_not_ephemeral')
            need(stored==b'' and not r.exists(name) and r.pttl(name)==-2,'restored_ephemeral_cache_fixture_not_absent')
            sys.path.insert(0,'/opt/docmind')
            from app.answer_cache.storage import RedisAnswerStorage
            settings=SimpleNamespace(answer_cache_namespace='docmind_answer_v1',answer_cache_max_value_bytes=1048576)
            storage=RedisAnswerStorage(settings,client=r)
            storage.check()
            scope={k:v['_identity'][k] for k in ('organization','principal','knowledge_base')}
            material={'purpose':'lesson28-read-only-cold-start','source_raw_storage_fixture':name,'verified_source_scope':scope}
            logical=hmac.new(v['DOCMIND_ANSWER_CACHE_SECRET'].encode(),canon(material),hashlib.sha256).hexdigest()
            owner=f['id'].replace('-','')
            production_key=storage.key(logical,owner)
            need(storage.get(logical,owner) is None and not r.exists(production_key) and r.pttl(production_key)==-2,'production_cache_cold_read_not_miss')
            wrong='invalid-l28-'+sha(v[password].encode())
            rejected=False
            try:
                with Redis(host=host,port=6379,username=user,password=wrong,socket_timeout=10) as invalid:invalid.ping()
            except AuthenticationError:rejected=True
            need(rejected,'cache_wrong_authentication_not_rejected')
            out[key]={'answer_cache_recovery':'ephemeral_empty_safe_cold_start','raw_storage_fixture_key':name,'raw_storage_fixture_absent':True,'raw_storage_fixture_getrange_bytes':0,'raw_storage_fixture_exists':False,'raw_storage_fixture_pttl':-2,'configured_identity_ping':True,'wrong_authentication_rejected':True,'production_storage_class':'RedisAnswerStorage','production_storage_method':'get','production_format_key_sha256':sha(production_key.encode()),'production_storage_cold_miss':True,'trusted_source_scope':scope,'no_publishable_rag_snapshot_claimed':True,'cache_write_operations':0,'model_requests':0,'runtime_config':policy['runtime_config']}
        else:
            need(stored==body and r.pttl(name)==-1,'redis_'+host+'_fixture_missing_changed_or_expiring')
            out[key]={'key':name,'value_sha256':sha(stored),'bytes':len(stored),'pttl':-1,'synthetic':True,'not_a_celery_task':True}
trace=v['_trace'];observ={}
with httpx2.Client(timeout=15,trust_env=False) as h:
    deadline=time.monotonic()+100
    while True:
        try:
            r=h.get('http://tempo:3200/api/traces/'+trace,headers={'Accept':'application/json'});r.raise_for_status();body=r.json()
            need(bool(body.get('batches') or body.get('resourceSpans')),'tempo_trace_empty')
            spans=trace_rows(body)
            need(any(row['operation']=='http.request' and row['route']=='/api/v1/documents/{document_id}' and str(row['status_code'])=='200' for row in spans),'tempo_real_document_get_missing')
            # Never persist arbitrary span attributes; save only the complete response hash.
            observ['tempo']={'trace_id':trace,'response_sha256':sha(canon(body)),'trace_found':True,'span_ids':sorted(row['span_id'] for row in spans),'real_document_get':True}
            metric_time=v.get('_metric_time') or time.time()-10
            params={'query':'sum(docmind_http_requests_total{route="/api/v1/documents/{document_id}",method="GET",status_class="2xx"})','time':str(metric_time)}
            r=h.get('http://prometheus:9090/api/v1/query',params=params);r.raise_for_status();metric=r.json()
            need(metric.get('status')=='success' and bool(metric['data']['result']),'prometheus_api_metric_missing')
            need(float(metric['data']['result'][0]['value'][1])>0,'prometheus_successful_document_get_missing')
            observ['prometheus']={'query':params['query'],'historical_time':metric_time,'result':metric['data']['result']}
            break
        except Exception:
            if time.monotonic()>=deadline:raise
            time.sleep(3)
    auth=(v.get('DOCMIND_GRAFANA_ADMIN_USERNAME','docmind_admin'),v['DOCMIND_GRAFANA_ADMIN_PASSWORD'])
    r=h.get('http://grafana:3000/api/health');r.raise_for_status();need(r.json().get('database')=='ok','grafana_database_not_ok')
    r=h.get('http://grafana:3000/api/datasources',auth=auth);r.raise_for_status()
    sources=sorted(item['uid'] for item in r.json());need({'docmind-prometheus','docmind-tempo'}<=set(sources),'grafana_datasources_missing')
    r=h.get('http://grafana:3000/api/dashboards/uid/docmind-overview',auth=auth);r.raise_for_status()
    observ['grafana']={'database':'ok','datasource_uids':sources,'dashboard_uid':r.json()['dashboard']['uid'],'dashboard_sha256':sha(canon(r.json()['dashboard']))}
out['observability']=observ
if expected:
    strict_keys=('postgres','identity','vector','keyword','task_queue','resource_control')
    if not v.get('_answer_cache_policy'):strict_keys+=('answer_cache',)
    for key in strict_keys:
        need(out[key]==expected[key],'restored_'+key+'_comparison_failed')
    need(out['observability']['tempo']['trace_id']==expected['observability']['tempo']['trace_id'],'restored_historical_trace_mismatch')
    need(set(expected['observability']['tempo']['span_ids'])<=set(out['observability']['tempo']['span_ids']),'restored_historical_trace_spans_missing')
    need(out['observability']['prometheus']==expected['observability']['prometheus'],'restored_prometheus_history_mismatch')
    need(out['observability']['grafana']==expected['observability']['grafana'],'restored_grafana_state_mismatch')
result=Path('/opt/docmind/data')/v['_result_name']
need(result.name==v['_result_name'] and result.name.startswith('l28-proof-') and result.suffix=='.json','unsafe_result_name')
with result.open('x',encoding='utf-8') as stream:json.dump(out,stream,sort_keys=True)
"""  # noqa: E501 - fixed one-shot program compiled separately in safety tests.


def service_proof(
    manifest: dict,
    values: dict,
    fixture: dict,
    identity: dict,
    trace_id: str,
    *,
    seed: bool,
    expected: dict | None = None,
    metric_time: float | None = None,
    answer_cache_policy: dict | None = None,
) -> dict:
    require(bool(re.fullmatch(r"[0-9a-f]{32}", trace_id)), "lab_trace_id_invalid")
    name = "l28-proof-" + uuid4().hex + ".json"
    payload = {
        **values,
        "_fixture": fixture,
        "_identity": identity,
        "_seed": seed,
        "_trace": trace_id,
        "_result_name": name,
        "_expected": expected,
        "_metric_time": metric_time,
        "_answer_cache_policy": answer_cache_policy,
    }
    release._container_python(manifest, values, SERVICE_PROGRAM, payload)
    result = contained(Path(manifest["data_root"]) / "runtime/api" / name)
    require(result.is_file(), "lab_private_service_proof_missing")
    return json.loads(result.read_bytes())


def api_proof(api: PublicAPI, document: dict, chunk_set: dict) -> dict:
    identity = api.identity
    session = api.request("GET", "/api/v1/access/session").json()
    require(
        session["principal_id"] == identity["principal"]
        and any(
            item["id"] == identity["organization"] and item["role"] == "admin"
            for item in session["organizations"]
        ),
        "lab_session_identity_mismatch",
    )
    context = api.request("GET", "/api/v1/access/context").json()
    require(
        context["organization_id"] == identity["organization"]
        and context["knowledge_base_id"] == identity["knowledge_base"],
        "lab_scope_mismatch",
    )
    base = "/api/v1/documents/" + document["id"]
    metadata = api.request("GET", base)
    require(
        metadata.json() == document and document["status"] == "parsed",
        "lab_immutable_metadata_mismatch",
    )
    original = api.request("GET", base + "/original").content
    require(digest(original) == document["sha256"], "lab_original_sha_mismatch")
    version = base + "/chunk-sets/" + chunk_set["id"]
    actual = api.request("GET", version).json()
    require(actual == chunk_set, "lab_immutable_chunk_set_changed")
    source = api.request("GET", version + "/source").json()
    require(source["original_sha256"] == document["sha256"], "lab_source_original_mismatch")
    chunks = api.request("GET", version + "/chunks?limit=100").json()
    require(
        chunks["chunk_count"] == chunk_set["chunk_count"]
        and len(chunks["items"]) == chunk_set["chunk_count"]
        and chunks["next_after_ordinal"] is None,
        "lab_chunk_count_mismatch",
    )
    for chunk in chunks["items"]:
        require(digest(chunk["text"].encode()) == chunk["sha256"], "lab_chunk_text_sha_mismatch")
    # Random selection is used exclusively for an explicit negative test. Never
    # grant membership or silently seed data into this unowned tenant.
    denied_headers = {**api.headers, "X-DocMind-Organization-ID": str(uuid4())}
    denied = api.request("GET", base, headers=denied_headers, expected=(403, 404))
    unauth = api.request("GET", base + "/original", headers={}, expected=(401,))
    ready = api.request("GET", "/health/ready", headers={}).json()
    require(ready.get("status") == "ready", "lab_application_not_ready")
    trace = metadata.headers.get("x-trace-id", "")
    require(bool(re.fullmatch(r"[0-9a-f]{32}", trace)), "lab_real_api_trace_missing")
    return {
        "document": document,
        "chunk_set": chunk_set,
        "original_sha256": digest(original),
        "source_sha256": digest(canonical(source)),
        "chunks_sha256": digest(canonical(chunks)),
        "chunk_count": len(chunks["items"]),
        "identity": {key: identity[key] for key in identity},
        "session_principal": session["principal_id"],
        "organization_count": len(session["organizations"]),
        "tenant_negative_http": denied.status_code,
        "unauthenticated_original_http": unauth.status_code,
        "ready": ready,
        "trace_id": trace,
        "capability_boundary": (
            "parsed document and immutable chunks only; no searchable index or RAG proof"
        ),
    }


def observability_files(manifest: dict, trace: str, *, expected: list | None = None) -> list:
    root = Path(manifest["data_root"])
    if expected is not None:
        for item in expected:
            path = contained(root / item["relative_path"], root)
            require(path.is_file(), "restored_observability_history_file_missing")
            if item["kind"] == "trace_log_line":
                lines = path.read_bytes().splitlines()
                require(
                    any(digest(line) == item["sha256"] for line in lines),
                    "restored_historical_log_line_missing",
                )
            else:
                require(
                    digest(path.read_bytes()) == item["sha256"],
                    "restored_observability_marker_changed",
                )
        return expected
    proof = []
    deadline = time.monotonic() + 20
    while True:
        candidates = list((root / "runtime/api/observability/logs").glob("*.ndjson*"))
        candidates += list((root / "observability/logs").glob("*.ndjson*"))
        for path in candidates:
            for line in path.read_bytes().splitlines():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if row.get("trace_id") == trace:
                    proof.append(
                        {
                            "relative_path": path.relative_to(root).as_posix(),
                            "sha256": digest(line),
                            "kind": "trace_log_line",
                        }
                    )
        if proof:
            break
        require(time.monotonic() < deadline, "lab_real_trace_log_missing")
        time.sleep(1)
    # This marker is supplementary evidence, alongside historical Tempo,
    # Prometheus, Grafana database/config and an actual API request's log line.
    marker = contained(root / "observability/logs" / ("lesson28-history-" + trace + ".json"), root)
    marker_value = {"synthetic": True, "trace_id": trace, "purpose": SYNTHETIC}
    if marker.exists():
        require(json.loads(marker.read_bytes()) == marker_value, "lab_seed_history_marker_changed")
    else:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(marker_value, stream)
    proof.append(
        {
            "relative_path": marker.relative_to(root).as_posix(),
            "sha256": digest(marker.read_bytes()),
            "kind": "supplementary_marker",
        }
    )
    return proof


def seed(owner: Path, evidence_dir: Path) -> dict:
    manifest, values = load_lab(owner)
    require(not manifest.get("restore_pending"), "lab_seed_refused_on_restore_target")
    directory = contained(evidence_dir)
    intent_path = directory / "seed-intent.json"
    existing_seed = directory / "seed.json"
    require(not existing_seed.exists(), "lab_seed_already_completed_use_verify_for_rechecks")
    if directory.exists():
        require(intent_path.is_file(), "lab_evidence_directory_has_no_resume_intent")
        intent = json.loads(intent_path.read_bytes())
        require(
            intent.get("schema") == SCHEMA
            and intent.get("status") == "in_progress"
            and intent.get("source_owner") == str(owner.resolve())
            and intent.get("source_run") == manifest["run_id"],
            "lab_seed_resume_owner_mismatch",
        )
        fixture = intent["fixture"]
        for key in ("id", "fee_id"):
            UUID(fixture[key])
        expected_name = "docmind_l28_" + fixture["id"].replace("-", "")
        require(
            fixture["index"] == fixture["collection"] == expected_name
            and fixture["marker"] == SYNTHETIC + "; fixture=" + fixture["id"],
            "lab_seed_resume_fixture_mismatch",
        )
    else:
        fixture_id = str(uuid4())
        fixture = {
            "id": fixture_id,
            "fee_id": str(uuid4()),
            "month": datetime.now(UTC).strftime("%Y-%m"),
            "collection": "docmind_l28_" + fixture_id.replace("-", ""),
            "index": "docmind_l28_" + fixture_id.replace("-", ""),
            "marker": SYNTHETIC + "; fixture=" + fixture_id,
        }
        save(
            intent_path,
            {
                "schema": SCHEMA,
                "status": "in_progress",
                "source_run": manifest["run_id"],
                "source_owner": str(owner.resolve()),
                "fixture": fixture,
                "model_requests": 0,
                "synthetic_fixture_notice": SYNTHETIC,
            },
        )
    system = topology(manifest, values)
    api = PublicAPI(values, manifest["lab_identity"], manifest)
    try:
        api.request("GET", "/health/ready", headers={})
        identity = manifest["lab_identity"]
        pre_session = api.request("GET", "/api/v1/access/session").json()
        pre_scope = api.request("GET", "/api/v1/access/context").json()
        require(
            pre_session["principal_id"] == identity["principal"]
            and any(
                item["id"] == identity["organization"] and item["role"] == "admin"
                for item in pre_session["organizations"]
            )
            and pre_scope["organization_id"] == identity["organization"]
            and pre_scope["knowledge_base_id"] == identity["knowledge_base"],
            "lab_preupload_identity_scope_mismatch",
        )
        save(
            directory / ("identity-before-upload-" + uuid4().hex + ".json"),
            {
                "status": "passed",
                "principal": identity["principal"],
                "organization": identity["organization"],
                "knowledge_base": identity["knowledge_base"],
                "organization_role": "admin",
                "issuer": values["DOCMIND_OIDC_ISSUER"],
                "audience_validation": "fresh PKCE access token accepted by the API JWT verifier",
            },
        )
        raw = (
            "# Fictional lesson28 recovery procedure\n\n"
            + fixture["marker"]
            + "\n\nSynthetic policy: preserve immutable originals and tenant scope.\n"
        ).encode()
        document_path = directory / "document-created.json"
        if document_path.exists():
            document = json.loads(document_path.read_bytes())
        else:
            # Recover a response-loss boundary without posting another original.
            listing = api.request("GET", "/api/v1/documents?limit=100").json()
            matches = [
                item
                for item in listing["items"]
                if item.get("sha256") == digest(raw)
                and item.get("knowledge_base_id") == manifest["lab_identity"]["knowledge_base"]
            ]
            require(
                len(matches) <= 1 and listing.get("next_cursor") is None,
                "lab_document_resume_listing_ambiguous",
            )
            document = (
                matches[0]
                if matches
                else api.request(
                    "POST",
                    "/api/v1/documents",
                    expected=(201,),
                    params={"knowledge_base_id": manifest["lab_identity"]["knowledge_base"]},
                    files={"file": ("fictional-lesson28-recovery.md", raw, "text/markdown")},
                ).json()
            )
            save(document_path, document)
        require(document["sha256"] == digest(raw), "lab_upload_original_digest_mismatch")
        chunk = api.request(
            "POST",
            "/api/v1/documents/" + document["id"] + "/chunk-sets",
            expected=(200, 201),
            json={"max_chars": 200, "overlap_chars": 20},
        ).json()["chunk_set"]
        application_path = directory / "application.json"
        fresh_application = api_proof(api, document, chunk)
        if application_path.exists():
            application = json.loads(application_path.read_bytes())
            for key in (
                "document",
                "chunk_set",
                "original_sha256",
                "source_sha256",
                "chunks_sha256",
                "chunk_count",
                "identity",
            ):
                require(
                    application[key] == fresh_application[key],
                    "lab_seed_resume_application_changed",
                )
            save(directory / ("application-recheck-" + uuid4().hex + ".json"), fresh_application)
        else:
            application = fresh_application
            save(application_path, application)
    finally:
        api.close()
    services = service_proof(
        manifest, values, fixture, manifest["lab_identity"], application["trace_id"], seed=True
    )
    metric_time = services["observability"]["prometheus"]["historical_time"]
    files = observability_files(manifest, application["trace_id"])
    proof = {
        "schema": SCHEMA,
        "status": "passed",
        "operation": "seed",
        "source_run": manifest["run_id"],
        "source_project": manifest["project"],
        "source_owner": str(owner.resolve()),
        "public_origin": values["DOCMIND_PUBLIC_ORIGIN"],
        "identity": manifest["lab_identity"],
        "fixture": fixture,
        "application": application,
        "services": services,
        "topology": system,
        "observability_files": files,
        "metric_time": metric_time,
        "model_requests": 0,
        "synthetic_fixture_notice": SYNTHETIC,
        "created_at": datetime.now(UTC).isoformat(),
    }
    ref = save(directory / "seed.json", proof)
    return {
        "status": "passed",
        "operation": "seed",
        "evidence": ref,
        "project": manifest["project"],
        "model_requests": 0,
    }


def verify(
    target_owner: Path,
    source_evidence: Path,
    *,
    identity_owner: Path,
    evidence_dir: Path | None = None,
    cache_recovery_decision_path: Path | None = None,
    approved_cache_decision_sha256: str | None = None,
) -> dict:
    require(
        (cache_recovery_decision_path is None) == (approved_cache_decision_sha256 is None),
        "cache_recovery_decision_and_approved_sha_required_together",
    )
    cache_policy = (
        cache_recovery_decision(cache_recovery_decision_path, approved_cache_decision_sha256)
        if cache_recovery_decision_path is not None
        else None
    )
    legacy_isolation = legacy_cache_isolation_evidence() if cache_policy else None
    manifest, values = load_lab(target_owner)
    source_manifest, source_values = load_lab(identity_owner, running=False)
    source_path = contained(source_evidence)
    source = json.loads(source_path.read_bytes())
    require(
        source.get("schema") == SCHEMA
        and source.get("status") == "passed"
        and source.get("operation") == "seed",
        "lab_source_seed_proof_invalid",
    )
    require(
        source["source_run"] == source_manifest["run_id"]
        and source["source_project"] == source_manifest["project"]
        and source["source_owner"] == str(identity_owner.resolve())
        and source["identity"] == source_manifest["lab_identity"],
        "lab_source_identity_owner_mismatch",
    )
    require(manifest["project"] != source["source_project"], "lab_restore_target_must_differ")
    require(
        values["DOCMIND_PUBLIC_ORIGIN"]
        == source["public_origin"]
        == source_values["DOCMIND_PUBLIC_ORIGIN"],
        "lab_restore_canonical_origin_changed",
    )
    # Restore may deliberately retain its fresh bootstrap manifest identity;
    # business authorization and login must use the backed-up source identity.
    directory = contained(evidence_dir or (Path(manifest["data_root"]) / ("verify-" + uuid4().hex)))
    require(not directory.exists(), "lab_evidence_directory_already_exists")
    system = topology(manifest, values)
    if cache_policy:
        cache_policy["runtime_config"] = cache_runtime_configuration(manifest, values)
    api = PublicAPI(values, source["identity"], source_manifest)
    try:
        application = api_proof(
            api, source["application"]["document"], source["application"]["chunk_set"]
        )
    finally:
        api.close()
    for key in (
        "original_sha256",
        "source_sha256",
        "chunks_sha256",
        "chunk_count",
        "session_principal",
        "organization_count",
        "identity",
    ):
        require(application[key] == source["application"][key], "lab_restored_application_" + key)
    services = service_proof(
        manifest,
        values,
        source["fixture"],
        source["identity"],
        source["application"]["trace_id"],
        seed=False,
        expected=source["services"],
        metric_time=source["metric_time"],
        answer_cache_policy=cache_policy,
    )
    historical_files = observability_files(
        manifest, source["application"]["trace_id"], expected=source["observability_files"]
    )
    refs = {
        "application_health": save(
            directory / "application.json", {"application": application, "topology": system}
        ),
        "postgres": save(directory / "postgres.json", services["postgres"]),
        "identity": save(directory / "identity.json", services["identity"]),
        "originals": save(
            directory / "originals.json",
            {
                key: application[key]
                for key in (
                    "document",
                    "chunk_set",
                    "original_sha256",
                    "source_sha256",
                    "chunks_sha256",
                    "chunk_count",
                    "tenant_negative_http",
                    "unauthenticated_original_http",
                )
            },
        ),
        "vector": save(directory / "vector.json", services["vector"]),
        "keyword": save(directory / "keyword.json", services["keyword"]),
        "task_queue": save(directory / "task_queue.json", services["task_queue"]),
        "resource_control": save(
            directory / "resource_control.json",
            {
                "resource_control": services["resource_control"],
                "answer_cache": services["answer_cache"],
                "answer_cache_recovery": cache_policy["policy"]
                if cache_policy
                else "strict_source_value",
                "decision_evidence": cache_policy["evidence_file"] if cache_policy else None,
                "legacy_cache_isolation": legacy_isolation,
            },
        ),
        "observability": save(
            directory / "observability.json",
            {
                "services": services["observability"],
                "historical_files": historical_files,
                "source_evidence_sha256": digest(source_path.read_bytes()),
            },
        ),
    }
    receipt_path = contained(Path(manifest["data_root"]) / "restore-receipt.json")
    receipt = json.loads(receipt_path.read_bytes())
    report = {
        "schema": SCHEMA,
        "status": "passed",
        "operation": "verify",
        "epoch": receipt["epoch"],
        "target_run": manifest["run_id"],
        "source_manifest_sha256": receipt["source_manifest_sha256"],
        "source_evidence": {"path": str(source_path), "sha256": digest(source_path.read_bytes())},
        "source_run": source["source_run"],
        "source_project": source["source_project"],
        "target_project": manifest["project"],
        "model_requests": 0,
        "checks": {
            key: {"status": "passed", "evidence_files": [refs[key]]} for key in STATE_CLASSES
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    if cache_policy:
        policy_ref = save(
            directory / "cache-recovery-policy.json",
            {
                "status": "passed",
                "policy": cache_policy,
                "legacy_isolation": legacy_isolation,
                "current_tenant_negative_http": application["tenant_negative_http"],
                "current_unauthenticated_original_http": application[
                    "unauthenticated_original_http"
                ],
                "source_raw_storage_fixture_preserved_in_original_evidence": True,
                "restored_raw_storage_fixture_recreated": False,
                "new_cache_body_persistence": False,
            },
        )
        report["checks"]["resource_control"]["evidence_files"].extend(
            [cache_policy["evidence_file"], policy_ref]
        )
        report["checks"]["resource_control"]["answer_cache_recovery"] = CACHE_RECOVERY_POLICY
    ref = save(directory / "acceptance.json", report)
    return {
        "status": "passed",
        "operation": "verify",
        "evidence": ref,
        "project": manifest["project"],
        "model_requests": 0,
        "restore_gate": "unchanged; operator must explicitly accept the report",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("seed", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--owner", type=Path, required=True)
        command.add_argument("--evidence-dir", type=Path, required=name == "seed")
        if name == "verify":
            command.add_argument("--source-evidence", type=Path, required=True)
            command.add_argument("--identity-owner", type=Path, required=True)
            command.add_argument("--cache-recovery-decision", type=Path)
            command.add_argument("--cache-recovery-decision-sha256")
    args = parser.parse_args()
    try:
        result = (
            seed(args.owner, args.evidence_dir)
            if args.action == "seed"
            else verify(
                args.owner,
                args.source_evidence,
                identity_owner=args.identity_owner,
                evidence_dir=args.evidence_dir,
                cache_recovery_decision_path=args.cache_recovery_decision,
                approved_cache_decision_sha256=args.cache_recovery_decision_sha256,
            )
        )
        print(json.dumps(result, ensure_ascii=True))
        return 0
    except (release.ReleaseError, KeycloakDemoError) as error:
        print(json.dumps({"status": "blocked", "reason": str(error)}))
    except Exception as error:
        # requests/httpx/login exceptions may contain URLs or credentials; never
        # render their text, response body, traceback, locals, or token objects.
        print(json.dumps({"status": "failed", "reason": type(error).__name__}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
