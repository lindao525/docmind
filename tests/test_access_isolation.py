"""Trusted backend scope isolation against real PostgreSQL/S3; no cloud model calls."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass, replace
from hashlib import sha256
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from test_document_storage import environment as environment

from app.access.context import AccessContext, access_scope, current_scope, legacy_context
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import (
    Database,
    DocumentRow,
    KnowledgeBaseMembershipRow,
    KnowledgeBaseRow,
    OrganizationMembershipRow,
    OrganizationRow,
    PrincipalRow,
)
from app.documents.models import ParsedUpload
from app.documents.storage import DocumentStorage
from app.embeddings.contracts import EmbeddingProfile
from app.errors import APIError
from app.generation.dashscope import GenerationProfile
from app.generation.service import AnswerService
from app.keywords.service import KeywordIndexService
from app.main import create_app
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService
from app.vectors.service import VectorIndexService


@dataclass
class ScopedEnvironment:
    service: DocumentStorage
    settings: Settings
    organization_a: UUID
    organization_b: UUID
    kb_a: UUID
    kb_private: UUID
    kb_b: UUID
    admin: AccessContext
    admin_b: AccessContext
    editor: AccessContext
    reader: AccessContext
    documents: dict[str, UUID]


@pytest.fixture(scope="module")
def scoped(environment):
    database = Database("", engine=environment.service.database.engine)
    service = DocumentStorage(database, environment.service.objects, environment.service.parsers)
    org_a, org_b, kb_a, kb_private, kb_b = (uuid4() for _ in range(5))
    admin_id, admin_b_id, editor_id, reader_id = (uuid4() for _ in range(4))
    with database.sessions.begin() as session:
        session.add_all(
            [
                OrganizationRow(id=org_a, name="虚构企业 A", active=True),
                OrganizationRow(id=org_b, name="虚构企业 B", active=True),
                *[
                    PrincipalRow(id=identifier, display_name=name, active=True)
                    for identifier, name in [
                        (admin_id, "A 管理员"),
                        (admin_b_id, "B 管理员"),
                        (editor_id, "A 编辑者"),
                        (reader_id, "A 只读成员"),
                    ]
                ],
            ]
        )
        session.flush()
        session.add_all(
            [
                OrganizationMembershipRow(
                    organization_id=org, principal_id=principal, role=role, active=True
                )
                for org, principal, role in [
                    (org_a, admin_id, "admin"),
                    (org_b, admin_b_id, "admin"),
                    (org_a, editor_id, "member"),
                    (org_a, reader_id, "member"),
                ]
            ]
            + [
                KnowledgeBaseRow(
                    id=identifier,
                    organization_id=org,
                    name=name,
                    description="隔离验证虚构资料",
                    active=True,
                )
                for identifier, org, name in [
                    (kb_a, org_a, "A 公共库"),
                    (kb_private, org_a, "A 受限库"),
                    (kb_b, org_b, "B 知识库"),
                ]
            ]
        )
        session.flush()
        session.add_all(
            [
                KnowledgeBaseMembershipRow(
                    organization_id=org_a,
                    knowledge_base_id=kb_a,
                    principal_id=principal,
                    role=role,
                    active=True,
                )
                for principal, role in [(editor_id, "editor"), (reader_id, "reader")]
            ]
        )
    admin = AccessContext(admin_id, org_a, default_knowledge_base_id=kb_a)
    admin_b = AccessContext(admin_b_id, org_b, default_knowledge_base_id=kb_b)
    documents = {}
    for key, context, target in [
        ("public", admin, kb_a),
        ("private", admin, kb_private),
        ("foreign", admin_b, kb_b),
    ]:
        raw = f"# {key}\n虚构制度：服务工单必须记录处理过程。".encode()
        parsed = service.parsers.find(".md").parse(raw)
        upload = ParsedUpload(key + ".md", raw, "text/markdown", parsed, sha256(raw).hexdigest())
        with access_scope(context):
            documents[key] = service.create(upload, target).id
    settings = environment.settings.model_copy(
        update={
            "access_mode": "closed",
            "vector_enabled": False,
            "retrieval_enabled": False,
            "generation_enabled": False,
            "keyword_enabled": False,
            "rerank_enabled": False,
            "query_rewrite_enabled": False,
        }
    )
    yield ScopedEnvironment(
        service,
        settings,
        org_a,
        org_b,
        kb_a,
        kb_private,
        kb_b,
        admin,
        admin_b,
        AccessContext(editor_id, org_a, default_knowledge_base_id=kb_a),
        AccessContext(reader_id, org_a, default_knowledge_base_id=kb_a),
        documents,
    )
    # The imported fixture owns this engine and object store, including their cleanup.


@contextmanager
def scoped_client(scoped, context, **services):
    with TestClient(
        create_app(
            scoped.settings,
            document_storage=scoped.service,
            access_provider=lambda request: context,
            **services,
        )
    ) as client:
        yield client


def test_scope_is_immutable_nested_and_reset_after_error():
    with pytest.raises(APIError, match="401"):
        current_scope()
    outer = legacy_context()
    inner = replace(outer, knowledge_base_id=uuid4())
    with pytest.raises(FrozenInstanceError):
        outer.principal_id = uuid4()
    with access_scope(outer):
        with pytest.raises(RuntimeError), access_scope(inner):
            assert current_scope() == inner
            raise RuntimeError("failure")
        assert current_scope() == outer
    with pytest.raises(APIError) as denied:
        current_scope()
    assert denied.value.code == "access_context_required"


def test_unbound_database_and_lost_thread_scope_fail_closed(scoped):
    def read():
        return scoped.service.metadata(scoped.documents["public"])

    with pytest.raises(APIError) as denied:
        read()
    assert denied.value.status_code == 401
    with access_scope(scoped.admin):
        assert read().id == scoped.documents["public"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(APIError) as lost:
                pool.submit(read).result()
        assert lost.value.status_code == 401


def test_explicit_cli_binding_still_checks_membership(scoped):
    settings = scoped.settings.model_copy(
        update={
            "access_mode": "local",
            "local_actor_id": scoped.reader.principal_id,
            "local_organization_id": scoped.organization_a,
            "local_knowledge_base_id": scoped.kb_a,
        }
    )
    database = Database.for_local_cli(settings, engine=scoped.service.database.engine)
    policy = AccessPolicy(database)
    with database.sessions() as session:
        assert policy.require_document(session, scoped.documents["public"]).id
        with pytest.raises(APIError) as denied:
            policy.require_document(session, scoped.documents["private"])
        assert denied.value.status_code == 404
    with pytest.raises((APIError, ValueError)):
        Database.for_local_cli(scoped.settings, engine=scoped.service.database.engine)


@pytest.mark.parametrize("role", ["admin", "editor", "reader"])
def test_same_scope_reads_and_role_write_rules(scoped, role):
    policy = AccessPolicy(scoped.service.database)
    with access_scope(getattr(scoped, role)), scoped.service.database.sessions() as session:
        assert policy.require_document(session, scoped.documents["public"]).id
        if role == "reader":
            with pytest.raises(APIError) as denied:
                policy.require_document(session, scoped.documents["public"], action="write")
            assert (denied.value.status_code, denied.value.code) == (
                403,
                "knowledge_base_write_forbidden",
            )
        else:
            assert policy.require_document(session, scoped.documents["public"], action="write").id


@pytest.mark.parametrize("target", ["private", "foreign", "unknown"])
def test_inaccessible_documents_match_unknown_response(scoped, target):
    did = scoped.documents.get(target, uuid4())
    with scoped_client(scoped, scoped.reader) as client:
        response = client.get(f"/api/v1/documents/{did}")
    assert response.status_code == 404
    assert response.json()["error"] == {
        "code": "document_not_found",
        "message": "文档不存在或当前主体不可访问。",
    }


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "/content",
        "/original",
        "/chunk-sets",
        "/chunk-sets/{sid}",
        "/chunk-sets/{sid}/source",
        "/chunk-sets/{sid}/chunks",
    ],
)
def test_every_document_read_path_refuses_foreign_scope(scoped, suffix, monkeypatch):
    def no_object_read(*args, **kwargs):
        raise AssertionError("foreign document must not reach S3")

    monkeypatch.setattr(scoped.service.objects, "read", no_object_read)
    suffix = suffix.format(sid=uuid4())
    with scoped_client(scoped, scoped.admin) as client:
        response = client.get(f"/api/v1/documents/{scoped.documents['foreign']}{suffix}")
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "document_not_found"


def test_document_list_and_cursor_never_expand_scope(scoped):
    with scoped_client(scoped, scoped.reader) as client:
        page = client.get("/api/v1/documents?limit=1")
        assert page.status_code == 200, page.text
        assert all(UUID(item["knowledge_base_id"]) == scoped.kb_a for item in page.json()["items"])
        forbidden = client.get(
            "/api/v1/documents", params={"before": str(scoped.documents["foreign"])}
        )
        private = client.get(
            "/api/v1/documents", params={"knowledge_base_id": str(scoped.kb_private)}
        )
    assert forbidden.status_code == private.status_code == 404


def test_selected_knowledge_base_narrows_even_admin_scope(scoped):
    with scoped_client(scoped, scoped.admin) as client:
        selected = {"X-DocMind-Knowledge-Base-ID": str(scoped.kb_a)}
        response = client.get(f"/api/v1/documents/{scoped.documents['private']}", headers=selected)
        page = client.get("/api/v1/documents", headers=selected)
        ordinary = client.get(f"/api/v1/documents/{scoped.documents['private']}")
    assert response.status_code == 404
    assert ordinary.status_code == 200
    assert all(UUID(item["knowledge_base_id"]) == scoped.kb_a for item in page.json()["items"])


def test_trusted_single_kb_provider_cannot_be_widened_by_selector(scoped):
    context = replace(scoped.admin, knowledge_base_id=scoped.kb_a)
    with scoped_client(scoped, context) as client:
        forbidden = client.get(
            "/api/v1/access/context",
            headers={"X-DocMind-Knowledge-Base-ID": str(scoped.kb_private)},
        )
        unchanged = client.get("/api/v1/access/context")
    assert forbidden.status_code == 404
    assert unchanged.json()["visible_knowledge_base_ids"] == [str(scoped.kb_a)]


def test_organization_selection_keeps_actor_and_drops_old_default_kb(scoped):
    database = scoped.service.database
    with database.sessions.begin() as session:
        session.add(
            OrganizationMembershipRow(
                organization_id=scoped.organization_b,
                principal_id=scoped.admin.principal_id,
                role="admin",
                active=True,
            )
        )
    try:
        with scoped_client(scoped, scoped.admin) as client:
            headers = {"X-DocMind-Organization-ID": str(scoped.organization_b)}
            selected = client.get("/api/v1/access/context", headers=headers)
            body = selected.json()
            assert selected.status_code == 200, selected.text
            assert UUID(body["principal_id"]) == scoped.admin.principal_id
            assert UUID(body["organization_id"]) == scoped.organization_b
            assert body["default_knowledge_base_id"] is None
            assert (
                client.get(
                    f"/api/v1/documents/{scoped.documents['public']}", headers=headers
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/api/v1/documents/{scoped.documents['foreign']}", headers=headers
                ).status_code
                == 200
            )
            upload = client.post(
                "/api/v1/documents",
                headers=headers,
                files={"file": ("new.md", b"Fictional selected organization")},
            )
            assert upload.status_code == 422, upload.text
            assert upload.json()["error"]["code"] == "knowledge_base_required"
    finally:
        with database.sessions.begin() as session:
            member = session.get(
                OrganizationMembershipRow, (scoped.organization_b, scoped.admin.principal_id)
            )
            session.delete(member)


def test_reader_upload_is_refused_before_parser_or_object_write(scoped, monkeypatch):
    async def no_parse(*args, **kwargs):
        raise AssertionError("read-only upload must be rejected before parsing")

    def no_put(*args, **kwargs):
        raise AssertionError("read-only upload must be rejected before S3")

    monkeypatch.setattr("app.documents.persistence.read_upload", no_parse)
    monkeypatch.setattr(scoped.service.objects, "put", no_put)
    with scoped_client(scoped, scoped.reader) as client:
        response = client.post("/api/v1/documents", files={"file": ("bad.bin", b"unparsed")})
    assert response.status_code == 403, response.text


def test_editor_upload_has_persistent_owner_and_scoped_object_key(scoped):
    with scoped_client(scoped, scoped.editor) as client:
        response = client.post(
            "/api/v1/documents", files={"file": ("editor.md", b"# Fictional\nScoped upload")}
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert UUID(body["organization_id"]) == scoped.organization_a
        assert UUID(body["knowledge_base_id"]) == scoped.kb_a
        assert client.get(f"/api/v1/documents/{body['id']}/content").status_code == 200
    with scoped.service.database.sessions() as session:
        row = session.get(DocumentRow, UUID(body["id"]))
        assert row.object_key == (
            f"organizations/{scoped.organization_a}/knowledge-bases/{scoped.kb_a}/"
            f"documents/{row.id}/original"
        )


@pytest.mark.parametrize("method,path", [("post", "/reconcile"), ("post", "/chunk-sets")])
def test_reader_cannot_mutate_document_or_build_chunks(scoped, method, path):
    with scoped_client(scoped, scoped.reader) as client:
        response = getattr(client, method)(f"/api/v1/documents/{scoped.documents['public']}{path}")
    assert response.status_code == 403, response.text


@pytest.mark.parametrize(
    "field", ["grant", "organization_member", "principal", "organization", "kb"]
)
def test_revocation_is_effective_on_next_request(scoped, field):
    database = scoped.service.database
    keys = {
        "grant": (KnowledgeBaseMembershipRow, (scoped.kb_a, scoped.reader.principal_id)),
        "organization_member": (
            OrganizationMembershipRow,
            (scoped.organization_a, scoped.reader.principal_id),
        ),
        "principal": (PrincipalRow, scoped.reader.principal_id),
        "organization": (OrganizationRow, scoped.organization_a),
        "kb": (KnowledgeBaseRow, scoped.kb_a),
    }
    row_type, key = keys[field]
    with scoped_client(scoped, scoped.reader) as client:
        path = f"/api/v1/documents/{scoped.documents['public']}"
        assert client.get(path).status_code == 200
        try:
            with database.sessions.begin() as session:
                session.get(row_type, key).active = False
            denied = client.get(path)
            assert denied.status_code in (403, 404), denied.text
        finally:
            with database.sessions.begin() as session:
                session.get(row_type, key).active = True
        assert client.get(path).status_code == 200


def test_database_rejects_document_organization_kb_mismatch(scoped):
    with pytest.raises(IntegrityError), scoped.service.database.sessions.begin() as session:
        row = session.get(DocumentRow, scoped.documents["public"])
        row.organization_id = scoped.organization_b
        session.flush()


def test_database_rejects_cross_organization_member_grant(scoped):
    with pytest.raises(IntegrityError), scoped.service.database.sessions.begin() as session:
        session.add(
            KnowledgeBaseMembershipRow(
                organization_id=scoped.organization_b,
                knowledge_base_id=scoped.kb_b,
                principal_id=scoped.reader.principal_id,
                role="reader",
                active=True,
            )
        )
        session.flush()


def test_closed_mode_keeps_health_and_preview_public_but_data_closed(scoped):
    with TestClient(create_app(scoped.settings, document_storage=scoped.service)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/documents").status_code == 401
        assert (
            client.post(
                "/api/v1/documents/preview", files={"file": ("a.txt", b"Fictional public input")}
            ).status_code
            == 200
        )


@pytest.mark.parametrize(
    "header,value,status",
    [
        ("X-DocMind-Principal-ID", "admin", 400),
        ("X-User-ID", "admin", 400),
        ("X-DocMind-Organization-ID", "not-a-uuid", 400),
        ("X-DocMind-Knowledge-Base-ID", "not-a-uuid", 400),
    ],
)
def test_client_identity_and_invalid_selector_headers_fail(scoped, header, value, status):
    with scoped_client(scoped, scoped.reader) as client:
        response = client.get("/api/v1/access/context", headers={header: value})
    assert response.status_code == status


def test_selectors_cannot_grant_foreign_organization_or_kb(scoped):
    with scoped_client(scoped, scoped.reader) as client:
        org = client.get(
            "/api/v1/access/context",
            headers={"X-DocMind-Organization-ID": str(scoped.organization_b)},
        )
        kb = client.get(
            "/api/v1/access/context",
            headers={"X-DocMind-Knowledge-Base-ID": str(scoped.kb_private)},
        )
        repeated = client.get(
            "/api/v1/access/context",
            headers=[("X-DocMind-Knowledge-Base-ID", str(scoped.kb_a))] * 2,
        )
    assert org.status_code == 403
    assert kb.status_code == 404
    assert repeated.status_code == 400


def test_local_actor_is_server_configuration_and_rejects_unverified_bearer(scoped):
    settings = scoped.settings.model_copy(
        update={
            "access_mode": "local",
            "local_actor_id": scoped.reader.principal_id,
            "local_organization_id": scoped.organization_a,
            "local_knowledge_base_id": scoped.kb_a,
        }
    )
    with TestClient(create_app(settings, document_storage=scoped.service)) as client:
        info = client.get("/api/v1/access/context")
        bearer = client.get("/api/v1/access/context", headers={"Authorization": "Bearer invented"})
    assert info.status_code == 200
    assert UUID(info.json()["principal_id"]) == scoped.reader.principal_id
    assert bearer.status_code == 401


def test_only_org_admin_manages_knowledge_bases_and_existing_org_members(scoped):
    with scoped_client(scoped, scoped.editor) as client:
        assert client.post("/api/v1/knowledge-bases", json={"name": "forbidden"}).status_code == 403
        assert (
            client.patch(
                f"/api/v1/knowledge-bases/{scoped.kb_a}", json={"name": "forbidden"}
            ).status_code
            == 403
        )
        assert (
            client.put(
                f"/api/v1/knowledge-bases/{scoped.kb_a}/members/{scoped.reader.principal_id}",
                json={"role": "editor"},
            ).status_code
            == 403
        )
    with scoped_client(scoped, scoped.admin) as client:
        created = client.post("/api/v1/knowledge-bases", json={"name": "虚构新库"})
        assert created.status_code == 201, created.text
        kb = created.json()["id"]
        assert (
            client.put(
                f"/api/v1/knowledge-bases/{kb}/members/{scoped.reader.principal_id}",
                json={"role": "reader"},
            ).status_code
            == 200
        )
        assert (
            client.put(
                f"/api/v1/knowledge-bases/{kb}/members/{scoped.admin_b.principal_id}",
                json={"role": "reader"},
            ).status_code
            == 404
        )
    with scoped_client(scoped, scoped.reader) as client:
        assert client.get(f"/api/v1/knowledge-bases/{kb}").status_code == 200
    with scoped_client(scoped, scoped.admin) as client:
        revoked = client.put(
            f"/api/v1/knowledge-bases/{kb}/members/{scoped.reader.principal_id}",
            json={"role": "reader", "active": False},
        )
        assert revoked.status_code == 200
    with scoped_client(scoped, scoped.reader) as client:
        assert client.get(f"/api/v1/knowledge-bases/{kb}").status_code == 404


class ExternalTripwire:
    def __init__(self):
        self.calls = []
        self.profile = EmbeddingProfile(
            provider="test-only",
            deployment="no-model-call",
            model="not-semantic",
            revision="isolation-v1",
            dimensions=3,
            tokenizer="fixture",
            input_policy="fixture",
        )

    def check(self):
        pass

    def __getattr__(self, name):
        def forbidden(*args, **kwargs):
            self.calls.append(name)
            raise AssertionError(f"unauthorized request reached external operation: {name}")

        return forbidden


@pytest.mark.parametrize("mode", ["dense", "keyword", "hybrid"])
@pytest.mark.parametrize("endpoint", ["/api/v1/retrieval/search", "/api/v1/answers"])
def test_mixed_scope_is_rejected_before_any_external_model_or_search(scoped, mode, endpoint):
    external = ExternalTripwire()
    vectors = VectorIndexService(scoped.service.database, external, scoped.settings)
    retrieval = RetrievalService(
        vectors,
        external,
        scoped.settings,
        keyword_service=external,
        reranker=external,
        query_rewriter=external,
    )
    generator = ExternalTripwire()
    generator.profile = GenerationProfile(deployment="test-only-no-model-call")
    answers = AnswerService(retrieval, generator, scoped.settings)
    sources = [
        {
            "document_id": str(scoped.documents[key]),
            "chunk_set_id": str(uuid4()),
            "index_id": str(uuid4()),
        }
        for key in ["public", "foreign"]
    ]
    with scoped_client(
        scoped,
        scoped.admin,
        vector_storage=vectors,
        retrieval_service=retrieval,
        answer_service=answers,
    ) as client:
        response = client.post(
            endpoint,
            json={
                "question": "虚构制度是什么？",
                "sources": sources,
                "retrieval_mode": mode,
                "rerank": True,
                "rewrite_query": True,
            },
        )
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "document_not_found"
    assert external.calls == generator.calls == []


@pytest.mark.parametrize("operation", ["metadata", "query", "reconcile", "citation", "keyword"])
def test_foreign_vector_and_citation_requests_never_reach_native_store(scoped, operation):
    external = ExternalTripwire()
    vectors = VectorIndexService(scoped.service.database, external, scoped.settings)
    keywords = KeywordIndexService(vectors, external)
    base = f"/api/v1/documents/{scoped.documents['foreign']}/chunk-sets/{uuid4()}/indexes/{uuid4()}"
    with scoped_client(
        scoped, scoped.admin, vector_storage=vectors, keyword_service=keywords
    ) as client:
        if operation == "query":
            response = client.post(
                base + "/query",
                json={
                    "profile_sha256": "a" * 64,
                    "vector": [1.0, 0.0, 0.0],
                    "limit": 1,
                },
            )
        elif operation == "reconcile":
            response = client.post(base + "/reconcile")
        elif operation == "keyword":
            response = client.post(base + "/keyword-index/reconcile")
        elif operation == "citation":
            response = client.get(
                base + f"/citations/{uuid4()}",
                params={
                    "start_char": 0,
                    "end_char": 1,
                    "text_sha256": "a" * 64,
                },
            )
        else:
            response = client.get(base)
    assert response.status_code == 404, response.text
    assert external.calls == []


@pytest.mark.parametrize("operation", ["vector", "keyword"])
def test_reader_cannot_reconcile_native_indexes_before_manifest_read(scoped, operation):
    external = ExternalTripwire()
    vectors = VectorIndexService(scoped.service.database, external, scoped.settings)
    keywords = KeywordIndexService(vectors, external)
    base = f"/api/v1/documents/{scoped.documents['public']}/chunk-sets/{uuid4()}/indexes/{uuid4()}"
    path = base + ("/reconcile" if operation == "vector" else "/keyword-index/reconcile")
    with scoped_client(
        scoped, scoped.reader, vector_storage=vectors, keyword_service=keywords
    ) as client:
        response = client.post(path)
    assert response.status_code == 403, response.text
    assert external.calls == []


def test_preflight_authorizes_all_sources_before_inspecting_first_index(scoped):
    external = ExternalTripwire()
    vectors = VectorIndexService(scoped.service.database, external, scoped.settings)
    service = RetrievalService(vectors, external, scoped.settings)
    request = RetrievalRequest(
        question="虚构制度是什么？",
        sources=[
            {"document_id": scoped.documents[key], "chunk_set_id": uuid4(), "index_id": uuid4()}
            for key in ["public", "private"]
        ],
    )
    with access_scope(scoped.reader), pytest.raises(APIError) as denied:
        service.search(request)
    assert denied.value.code == "document_not_found"
    assert external.calls == []
