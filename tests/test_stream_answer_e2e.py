"""Real isolated PG/S3/Qdrant/OpenSearch, real answer stack and native provider SSE.

Only model HTTP and ingestion/query embeddings are synthetic and non-billable.
No production scope, process, environment file or paid endpoint is modified.
"""

import asyncio
import json
import threading
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from time import monotonic, time
from uuid import UUID, uuid4

import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from test_generation import envelope
from test_ingestion_pipeline import ModelDouble
from test_keyword_integration import keywords as keywords
from test_retrieval_integration import QueryDouble
from test_streaming_transport import events, wire
from test_vector_storage import environment as environment
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.database import (
    KnowledgeBaseMembershipRow,
    ModelCallRow,
    OrganizationMembershipRow,
    PrincipalRow,
)
from app.documents.lifecycle import LifecycleService
from app.documents.models import RawUpload
from app.documents.versions import VersionService
from app.embeddings.scope import current_scope as current_budget_scope
from app.embeddings.scope import model_budget_scope
from app.errors import APIError
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.generation.dashscope import DashScopeGenerator
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from app.generation.streaming import AnswerStreamManager
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.submission import SubmissionService
from app.request_control import current_control
from app.retrieval.service import RetrievalService


@dataclass
class Corpus:
    settings: object
    series_id: UUID
    old: dict
    current: dict
    query: QueryDouble


def make_corpus(environment, vectors, keywords):
    """Both immutable revisions are genuinely published to all four stores."""
    settings = environment.settings.model_copy(
        update={
            "model_api_host": "https://fixture.cn-beijing.maas.aliyuncs.com",
            "model_api_key": SecretStr("nonbillable-stream-fixture"),
            "embedding_dimensions": 1024,
            "chunk_max_chars": 32,
            "chunk_overlap_chars": 0,
            "generation_max_parallel": 1,
            "model_monthly_budget_cny": Decimal(50),
            "model_job_budget_cny": Decimal(5),
            # Explicit synthetic-data opt-in; the developer's .env stays untouched.
            "stream_draft_enabled": True,
            "stream_total_timeout_seconds": 45,
            "stream_first_content_timeout_seconds": 30,
            "stream_heartbeat_seconds": 0.1,
            "stream_shutdown_timeout_seconds": 5,
        }
    )
    providers = []

    def factory(budget):
        provider = ModelDouble(budget, settings)
        providers.append(provider)
        return provider

    pipeline = IngestionPipeline(
        vectors.database,
        settings,
        documents=environment.service,
        vectors=vectors,
        keywords=keywords,
        embedding_factory=factory,
    )
    submit = SubmissionService(vectors.database, environment.service.objects, settings)
    published = []
    initial = None
    with access_scope(legacy_context()):
        for amount in (300, 350):
            content = f"虚构企业甲方差旅上限为 {amount} 元。".encode()
            raw = RawUpload(
                "stream-fixture.txt", content, "text/plain", sha256(content).hexdigest()
            )
            job = submit.submit(
                raw,
                **(
                    {"series_id": initial.series_id, "expected_base_revision": 1} if initial else {}
                ),
            )
            initial = initial or job
            result = pipeline.run(job.id)
            assert result.status == "succeeded", result
            published.append(
                {
                    "document_id": str(job.target_document_id),
                    "chunk_set_id": str(result.chunk_set_id),
                    "index_id": str(result.vector_index_id),
                }
            )
        head = VersionService(vectors.database).get(initial.series_id)
        assert head.current_ready_revision_no == 2
        query = QueryDouble(
            providers[-1].profile, (float(len(content.decode())), 1.0) + (0.0,) * 1022
        )
        return Corpus(settings, initial.series_id, published[0], published[1], query)


@pytest.fixture(scope="module")
def published_corpus(environment, vectors, keywords):
    return make_corpus(environment, vectors, keywords)


@pytest.fixture
def corpus(published_corpus):
    # Published source/index history is immutable and reusable. Give every test
    # its own query-call observer; destructive tests allocate a different series.
    return replace(
        published_corpus,
        query=QueryDouble(published_corpus.query.profile, published_corpus.query.vector),
    )


class NativeBody(httpx2.SyncByteStream):
    def __init__(self, pieces):
        self.pieces, self.closed = pieces, False

    def __iter__(self):
        yield from self.pieces

    def close(self):
        self.closed = True


def native_frame(content, finish=None, outgoing=10):
    return (
        "event:result\r\n:HTTP_STATUS/200\r\ndata:"
        + json.dumps(envelope(content, finish, 800, outgoing), ensure_ascii=False)
        + "\r\n\r\n"
    ).encode()


class Provider:
    """Bounded native wire increments; auxiliary check uses the real JSON adapter."""

    def __init__(self, mode="success", *, terminal_content=False, block_verifier=False):
        self.mode, self.terminal_content = mode, terminal_content
        self.calls, self.streams, self.raw_answers = [], [], []
        self.verifying, self.release = threading.Event(), threading.Event()
        self.block_verifier = block_verifier

    def handler(self, request):
        payload = json.loads(request.content)
        messages = payload["input"]["messages"]
        verifying = "核对员" in messages[0]["content"]
        self.calls.append("verify" if verifying else "generate")
        if verifying:
            self.verifying.set()
            if self.block_verifier:
                assert self.release.wait(8), "test must release verifier"
            verdict = {
                "evidence_sufficient": True,
                "conflict": False,
                "claims": [{"claim_id": "C1", "supported": self.mode != "auxiliary_reject"}],
            }
            return httpx2.Response(200, json=envelope(json.dumps(verdict)))
        evidence = json.loads(messages[1]["content"])["evidence"][0]
        quote, identifier = evidence["text"], evidence["id"]
        answer = {
            "status": "answered",
            "answer": quote + f"[{identifier}]",
            "citations": [identifier],
            "claims": [
                {
                    "claim_id": "C1",
                    "text": quote,
                    "supports": [{"evidence_id": identifier, "quote": quote}],
                }
            ],
        }
        if self.mode == "refusal":
            answer = {
                "status": "insufficient_evidence",
                "answer": "虚构资料不足。",
                "citations": [],
                "claims": [],
            }
        elif self.mode == "missing_claims":
            answer["claims"] = []
        elif self.mode == "invented_quote":
            answer["claims"][0]["supports"][0]["quote"] = "资料中不存在的虚构句子。"
        elif self.mode == "invalid_citation":
            answer["citations"] = ["E99"]
        raw = json.dumps(answer, ensure_ascii=False)
        if self.mode == "invalid_json":
            raw = raw[:-1]
        self.raw_answers.append(answer["answer"])
        if request.headers.get("x-dashscope-sse") != "enable":
            return httpx2.Response(200, json=envelope(raw))
        assert payload["parameters"]["incremental_output"] is True
        pieces = (
            [native_frame(raw, "stop", 30)]
            if self.terminal_content
            else [
                native_frame(raw[:55]),
                native_frame(raw[55:], outgoing=20),
                native_frame("", "stop", 30),
            ]
        )
        stream = NativeBody(pieces)
        self.streams.append(stream)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)


def stack(corpus, vectors, keywords, provider, **settings):
    configured = corpus.settings.model_copy(update=settings)
    retrieval = RetrievalService(vectors, corpus.query, configured, keyword_service=keywords)
    generator = DashScopeGenerator(
        vectors.database, configured, httpx2.MockTransport(provider.handler)
    )
    return AnswerService(retrieval, generator, configured), AnswerStreamManager(configured)


def request_for(corpus, selection="current"):
    return AnswerRequest(
        question="甲方差旅上限？",
        retrieval_mode="hybrid",
        **(
            {"series_ids": [corpus.series_id]}
            if selection == "current"
            else {"sources": [corpus.old]}
        ),
    )


def ledger(vectors, request_id):
    with vectors.database.sessions() as session:
        rows = session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == request_id)).all()
        session.expunge_all()
        return rows


async def run_stream(manager, service, body, *, context=None, hook=None, prepare_hook=None):
    messages = []
    with access_scope(context or legacy_context()):
        response = await manager.prepare(service, body)
        if prepare_hook:
            prepare_hook(response.session)
        await wire(response, messages, send_hook=hook)
        await asyncio.wait_for(response.session.closed.wait(), 10)
    return response.session, events(messages)


async def wait_for_verifier_entry(provider, wire_task, messages, timeout_seconds):
    """Observe stage readiness or report the actual earlier stream termination."""

    async def entered_or_ended():
        while not provider.verifying.is_set():
            if wire_task.done():
                # Propagate an actual task failure. A normally returned wire may
                # still carry a safe error event; report its code without payloads.
                await wire_task
                terminal_events = [
                    (name, data.get("code"))
                    for name, data in events(messages)
                    if name in {"error", "done", "final"}
                ]
                pytest.fail(f"Stream ended before verifier entry: {terminal_events!r}")
            await asyncio.sleep(0.01)

    # Readiness uses the configured request envelope, not an arbitrary allowance
    # for every preceding real storage/model-adapter stage to fit eight seconds.
    await asyncio.wait_for(entered_or_ended(), timeout_seconds)


@pytest.mark.parametrize("selection,amount", [("current", "350"), ("historical", "300")])
def test_real_stack_exposes_unverified_draft_but_final_waits_for_both_checks(
    corpus,
    vectors,
    keywords,
    selection,
    amount,
):
    async def scenario():
        provider = Provider(block_verifier=True)
        service, manager = stack(corpus, vectors, keywords, provider)
        messages, draft_delivered = [], asyncio.Event()
        run_id, observed = uuid4(), {"guard": [], "delivery": []}
        real_guard = service.retrieval.guard
        real_decision = service.generator.record_support_decision

        def guard(result):
            observed["guard"].append(current_budget_scope.get())
            return real_guard(result)

        def decision(*args, **kwargs):
            observed["delivery"].append(current_budget_scope.get())
            return real_decision(*args, **kwargs)

        service.retrieval.guard = guard
        service.generator.record_support_decision = decision

        async def sent(message):
            messages.append(message)
            if b"event: draft_delta\n" in message.get("body", b""):
                draft_delivered.set()

        with access_scope(legacy_context()), model_budget_scope(run_id, Decimal(5)):
            response = await manager.prepare(service, request_for(corpus, selection))
            task = asyncio.create_task(wire(response, [], send_hook=sent))
            try:
                await wait_for_verifier_entry(
                    provider, task, messages, service.settings.stream_total_timeout_seconds
                )
                await asyncio.wait_for(draft_delivered.wait(), 5)
                before = events(messages)
                assert "final" not in [name for name, _ in before]
                assert all(
                    data["unverified"] is True for name, data in before if name == "draft_delta"
                )
                provider.release.set()
                await task
                await asyncio.wait_for(response.session.closed.wait(), 10)
                emitted = events(messages)
                final = next(data["result"] for name, data in emitted if name == "final")
                assert final["status"] == "answered" and amount in final["answer"]
                assert final["support_check"]["stage"] == "auxiliary_model_checked"
                assert final["claims"][0]["anchors"]
                assert final["retrieval"]["score_kind"] == "rrf"
                assert final["retrieval"]["policy"]["source_selection"]["mode"] == (
                    "current" if selection == "current" else "explicit"
                )
                expected = corpus.current if selection == "current" else corpus.old
                assert final["citations"][0]["sources"][0]["document_id"] == expected["document_id"]
                assert (
                    "".join(data["text"] for name, data in emitted if name == "draft_delta")
                    == final["answer"]
                )
                assert [name for name, _ in emitted][-2:] == ["final", "done"]
                rows = ledger(vectors, response.session.request_id)
                assert len(rows) == 2 and all(row.status == "succeeded" for row in rows)
                assert all(row.amount_micro_cny == generation_cost(800, 30) for row in rows)
                generation = next(
                    row for row in rows if row.details["prompt_version"] == "grounded-answer-v2"
                )
                assert generation.details["delivery_decision"] == "server_handed_off"
                assert generation.details["transport"] == "dashscope-native-sse-v1"
                assert all(row.details["evaluation_run_id"] == str(run_id) for row in rows)
                assert len(observed["delivery"]) == 2
                assert observed["guard"] and all(
                    scope is not None and scope.run_id == run_id
                    for scopes in observed.values()
                    for scope in scopes
                )
            finally:
                provider.release.set()
                await task
                assert await manager.shutdown()
        assert provider.calls == ["generate", "verify"] and all(s.closed for s in provider.streams)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "mode,verifications,reason",
    [
        ("refusal", 0, "model_reported_insufficient"),
        ("missing_claims", 0, "missing_claims"),
        ("invented_quote", 0, "quote_not_exact"),
        ("auxiliary_reject", 1, "claim_not_supported"),
        ("invalid_json", 0, None),
        ("invalid_citation", 0, None),
    ],
)
def test_real_quality_gates_never_promote_bad_provider_drafts(
    corpus,
    vectors,
    keywords,
    mode,
    verifications,
    reason,
):
    async def scenario():
        provider = Provider(mode)
        service, manager = stack(corpus, vectors, keywords, provider)
        try:
            session, emitted = await run_stream(manager, service, request_for(corpus))
            finals = [data["result"] for name, data in emitted if name == "final"]
            if reason:
                assert len(finals) == 1 and finals[0]["status"] == "insufficient_evidence", (
                    emitted,
                    provider.calls,
                    [(row.status, row.details) for row in ledger(vectors, session.request_id)],
                )
                assert finals[0]["reason"] == reason and finals[0]["citations"] == []
                assert finals[0]["answer"] != provider.raw_answers[0]
            else:
                assert finals == []
                error = next(data for name, data in emitted if name == "error")
                assert error["discard_draft"] is True
            assert provider.calls.count("verify") == verifications
            rows = ledger(vectors, session.request_id)
            assert len(rows) == 1 + verifications
            assert all(
                row.status == "succeeded" and row.amount_micro_cny == generation_cost(800, 30)
                for row in rows
            )
            assert all(s.closed for s in provider.streams)
        finally:
            assert await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("boundary", ["retrieval", "generation"])
def test_cancel_between_real_stages_prevents_the_next_model_call(
    corpus,
    vectors,
    keywords,
    monkeypatch,
    boundary,
):
    async def scenario():
        provider = Provider()
        service, manager = stack(corpus, vectors, keywords, provider)
        target = corpus.query if boundary == "retrieval" else service.generator
        method = "embed" if boundary == "retrieval" else "generate_stream"
        original = getattr(target, method)

        def cancel_after(*args, **kwargs):
            result = original(*args, **kwargs)
            current_control().cancel()
            return result

        monkeypatch.setattr(target, method, cancel_after)
        try:
            session, emitted = await run_stream(manager, service, request_for(corpus))
            assert "final" not in [name for name, _ in emitted]
            assert next(data for name, data in emitted if name == "error")["discard_draft"]
            assert provider.calls == ([] if boundary == "retrieval" else ["generate"])
            rows = ledger(vectors, session.request_id)
            assert len(rows) == (0 if boundary == "retrieval" else 1)
            if rows:
                assert rows[0].status == "succeeded"
                assert rows[0].amount_micro_cny == generation_cost(800, 30)
                assert rows[0].details["delivery_decision"] == "cancelled"
            assert session.admission.released
        finally:
            assert await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("known_usage", [False, True])
def test_cancel_during_native_draft_settles_real_fee_once_without_reserved_leak(
    corpus,
    vectors,
    keywords,
    known_usage,
):
    async def scenario():
        provider = Provider(terminal_content=known_usage)
        service, manager = stack(corpus, vectors, keywords, provider)

        def arm(session):
            original = session.enqueue

            def enqueue(name, data):
                original(name, data)
                if name == "draft_delta":
                    session.control.cancel()

            session.enqueue = enqueue

        try:
            session, emitted = await run_stream(
                manager, service, request_for(corpus), prepare_hook=arm
            )
            assert "final" not in [name for name, _ in emitted]
            assert provider.calls == ["generate"]
            rows = ledger(vectors, session.request_id)
            assert len(rows) == 1
            row = rows[0]
            assert row.status == ("succeeded" if known_usage else "uncertain")
            assert row.amount_micro_cny == (
                generation_cost(800, 30)
                if known_usage
                else generation_cost(INPUT_RESERVATION, service.profile.max_output_tokens)
            )
            assert row.reported_tokens == (830 if known_usage else None)
            assert row.details["error_code"] == "stream_cancelled"
            assert row.details["usage_complete"] is known_usage
            assert all(s.closed for s in provider.streams) and session.admission.released
        finally:
            assert await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["delete", "revoke"])
def test_queued_draft_is_reauthorized_after_real_database_change_before_handoff(
    corpus,
    environment,
    vectors,
    keywords,
    change,
):
    if change == "delete":
        corpus = make_corpus(environment, vectors, keywords)

    async def scenario():
        provider = Provider()
        service, manager = stack(corpus, vectors, keywords, provider)
        reader_id = uuid4()
        base = legacy_context()
        reader = replace(base, principal_id=reader_id)
        # A fresh ordinary reader avoids changing shared bootstrap identities.
        with vectors.database.sessions.begin() as session:
            session.add(PrincipalRow(id=reader_id, display_name="流式隔离读者", active=True))
            session.flush()
            session.add(
                OrganizationMembershipRow(
                    organization_id=base.organization_id,
                    principal_id=reader_id,
                    role="member",
                    active=True,
                )
            )
            session.flush()
            session.add(
                KnowledgeBaseMembershipRow(
                    organization_id=base.organization_id,
                    knowledge_base_id=base.default_knowledge_base_id,
                    principal_id=reader_id,
                    role="reader",
                    active=True,
                )
            )
        queued = threading.Event()
        changed = False

        def arm(session):
            original = session.enqueue

            def enqueue(name, data):
                original(name, data)
                if name == "draft_delta":
                    queued.set()

            session.enqueue = enqueue

        async def before_send(message):
            nonlocal changed
            if b"event: progress\n" not in message.get("body", b"") or changed:
                return
            assert await asyncio.to_thread(queued.wait, 8)
            with access_scope(base):
                if change == "delete":
                    await asyncio.to_thread(
                        LifecycleService(vectors.database).delete, corpus.series_id, 0
                    )
                else:

                    def revoke():
                        with vectors.database.sessions.begin() as db:
                            membership = db.scalar(
                                select(KnowledgeBaseMembershipRow).where(
                                    KnowledgeBaseMembershipRow.principal_id == reader_id,
                                )
                            )
                            membership.active = False

                    await asyncio.to_thread(revoke)
            changed = True

        try:
            session, emitted = await run_stream(
                manager,
                service,
                request_for(corpus),
                context=reader,
                hook=before_send,
                prepare_hook=arm,
            )
            assert changed and queued.is_set()
            assert not {"draft_delta", "final"} & {name for name, _ in emitted}
            error = next(data for name, data in emitted if name == "error")
            assert error["code"] == "stream_access_changed" and error["discard_draft"]
            assert all(row.status != "reserved" for row in ledger(vectors, session.request_id))
            assert session.admission.released
        finally:
            assert await manager.shutdown()

    asyncio.run(scenario())


def test_verified_credential_expiry_cancels_real_verifier_without_final(
    corpus, vectors, keywords, monkeypatch
):
    import app.request_control as request_clock

    # Isolate only RequestControl's clock. Real asyncio/provider/DB I/O timeouts
    # and the OIDC verification clocks keep advancing normally. The original
    # eight-second trusted NumericDate interval is unchanged; expiration is
    # triggered at the stage under test rather than racing all preceding work.
    wall_started, monotonic_started = time(), monotonic()
    credential_ttl, expired_offset = 8.0, 8.01
    expired = threading.Event()
    monkeypatch.setattr(
        request_clock, "time", lambda: wall_started + (expired_offset if expired.is_set() else 0)
    )
    monkeypatch.setattr(
        request_clock,
        "monotonic",
        lambda: monotonic_started + (expired_offset if expired.is_set() else 0),
    )

    async def scenario():
        provider = Provider(block_verifier=True)
        service, manager = stack(corpus, vectors, keywords, provider)
        # The trusted context, rather than a body parameter, supplies NumericDate.
        credential = replace(
            legacy_context(), verified_credential_expires_at=wall_started + credential_ttl
        )
        messages = []
        with access_scope(credential):
            response = await manager.prepare(service, request_for(corpus))
            task = asyncio.create_task(wire(response, messages))

            try:
                # Bound stage readiness by the existing overall request envelope,
                # independently of the controlled eight-second credential TTL.
                await wait_for_verifier_entry(
                    provider, task, messages, service.settings.stream_total_timeout_seconds
                )
                control = response.session.control
                assert provider.calls == ["generate", "verify"]
                assert not response.session.worker.done()
                assert control.reason is None
                assert control.credential_deadline - monotonic_started == pytest.approx(
                    credential_ttl, rel=0, abs=1e-6
                )
                assert control.credential_deadline < monotonic_started + expired_offset
                assert monotonic_started + expired_offset < control.deadline
                expired.set()
                await asyncio.wait_for(task, 11)
                emitted = events(messages)
                assert "final" not in [name for name, _ in emitted]
                assert (
                    next(data for name, data in emitted if name == "error")["code"]
                    == "auth_expired"
                )
                assert control.reason == "auth_expired"
                assert not response.session.worker.done()
                assert not response.session.admission.released
            finally:
                expired.set()
                provider.release.set()
                try:
                    await task
                finally:
                    try:
                        await asyncio.wait_for(response.session.closed.wait(), 10)
                    finally:
                        assert await manager.shutdown()
            assert response.session.worker.done()
            assert response.session.admission.released
            assert all(
                row.status != "reserved" for row in ledger(vectors, response.session.request_id)
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("limit_kind", ["parent", "request"])
def test_real_worker_inherits_evaluation_budget_and_preserves_request_budget(
    corpus,
    vectors,
    keywords,
    limit_kind,
):
    async def scenario():
        provider = Provider()
        # Equal 1024-token envelopes: the first reservation fits, the second plus
        # the first call's real 0.0007 CNY settlement exceeds this bound.
        limit = Decimal("0.1048")
        overrides = {"generation_max_output_tokens": 1024}
        if limit_kind == "request":
            overrides["model_job_budget_cny"] = limit
        service, manager = stack(corpus, vectors, keywords, provider, **overrides)
        run_id = uuid4()
        try:
            with model_budget_scope(run_id, limit if limit_kind == "parent" else Decimal(5)):
                session, emitted = await run_stream(manager, service, request_for(corpus))
            rows = ledger(vectors, session.request_id)
            assert len(rows) == 1 and provider.calls == ["generate"]
            assert rows[0].details["evaluation_run_id"] == str(run_id)
            assert rows[0].details["request_id"] == str(session.request_id)
            assert rows[0].status == "succeeded"
            assert "final" not in [name for name, _ in emitted]
            assert next(data for name, data in emitted if name == "error")["discard_draft"]
        finally:
            assert await manager.shutdown()

    asyncio.run(scenario())


def test_real_sync_and_stream_paths_share_admission_until_stream_worker_settles(
    corpus,
    vectors,
    keywords,
):
    async def scenario():
        provider = Provider(block_verifier=True)
        service, manager = stack(corpus, vectors, keywords, provider)
        with access_scope(legacy_context()):
            response = await manager.prepare(service, request_for(corpus))
            task = asyncio.create_task(wire(response, []))
            try:
                assert await asyncio.to_thread(provider.verifying.wait, 8)
                with pytest.raises(APIError) as sync_busy:
                    service.answer(request_for(corpus))
                assert sync_busy.value.code == "generation_busy"
                with pytest.raises(APIError) as stream_busy:
                    await manager.prepare(service, request_for(corpus))
                assert stream_busy.value.code == "generation_busy"
                assert provider.calls == ["generate", "verify"]
            finally:
                provider.release.set()
                await task
                await asyncio.wait_for(response.session.closed.wait(), 10)
                assert await manager.shutdown()
            provider.block_verifier = False
            result = await asyncio.to_thread(service.answer, request_for(corpus))
            assert result.status == "answered"
            assert all(row.status != "reserved" for row in ledger(vectors, result.request_id))

    asyncio.run(scenario())


def test_real_sync_holder_prevents_stream_from_opening_an_extra_capacity_door(
    corpus,
    vectors,
    keywords,
):
    async def scenario():
        provider = Provider(block_verifier=True)
        service, manager = stack(corpus, vectors, keywords, provider)
        with access_scope(legacy_context()):
            task = asyncio.create_task(asyncio.to_thread(service.answer, request_for(corpus)))
            try:
                assert await asyncio.to_thread(provider.verifying.wait, 8)
                assert manager.sessions == set()
                with pytest.raises(APIError) as busy:
                    await manager.prepare(service, request_for(corpus))
                assert busy.value.code == "generation_busy"
                assert manager.sessions == set()
                assert provider.calls == ["generate", "verify"]
            finally:
                provider.release.set()
                result = await task
                assert await manager.shutdown()
            assert result.status == "answered"
            assert all(row.status != "reserved" for row in ledger(vectors, result.request_id))

    asyncio.run(scenario())
