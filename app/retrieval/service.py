"""Preflight explicit sources, embed once, query scoped indexes and preserve evidence."""

import hashlib
import threading
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import ChunkSetRow, DocumentRow, KeywordIndexRow, VectorIndexRow
from app.embeddings.contracts import EmbeddingError, EmbeddingProfile
from app.errors import APIError
from app.generation.prompt import GenerationError
from app.keywords.opensearch import SCHEMA_SHA
from app.observability.core import bind_request_id, current_request_id, operation
from app.query_rewrite.prompt import PROMPT_VERSION as REWRITE_VERSION
from app.query_rewrite.prompt import prepare_rewrite_prompt
from app.request_control import (
    RequestControl,
    checkpoint,
    current_control,
    emit_progress,
    request_control_scope,
)
from app.retrieval.current_resolver import CurrentSourceResolver
from app.retrieval.fusion import fuse, fuse_queries, ranked
from app.retrieval.models import EvidenceSource, RetrievalRequest, RetrievalResponse
from app.retrieval.organizer import Candidate, organize
from app.vectors.models import VectorQuery


class RetrievalService:
    def __init__(
        self, vectors, embedder, settings, keyword_service=None, reranker=None, query_rewriter=None
    ):
        self.vectors, self.embedder, self.settings = vectors, embedder, settings
        self.profile = embedder.profile
        self.keyword_service = keyword_service
        self.reranker = reranker
        self.query_rewriter = query_rewriter
        self.rewrite_profile = query_rewriter.profile if query_rewriter is not None else None
        # Production vectors always carry the authoritative database. Model-only
        # unit doubles can omit it; logical resolution still requires a database.
        database = getattr(vectors, "database", None)
        self.source_resolver = CurrentSourceResolver(database) if database is not None else None
        self.slots = threading.BoundedSemaphore(settings.retrieval_max_parallel)

    def _recheck(self, sources, selection):
        if self.source_resolver is not None:
            self.source_resolver.recheck(sources, selection)

    def guard(self, result):
        """Reauthorize a trusted retrieval result before generation and delivery."""
        self._recheck(result.sources, result.policy["source_selection"])

    def _preflight(self, request, *, native=True):
        contexts, total = {}, 0
        # Authorize the complete requested scope before metadata, native-store audits,
        # query rewriting, or any paid request. A mixed allowed/forbidden scope fails whole.
        with self.vectors.database.sessions() as session:
            checkpoint()
            AccessPolicy(self.vectors.database).require_all_documents(
                session, [ref.document_id for ref in request.sources]
            )
            for ref in request.sources:
                checkpoint()
                found = session.execute(
                    select(VectorIndexRow, ChunkSetRow, DocumentRow)
                    .join(ChunkSetRow, VectorIndexRow.chunk_set_id == ChunkSetRow.id)
                    .join(DocumentRow, ChunkSetRow.document_id == DocumentRow.id)
                    .where(
                        VectorIndexRow.id == ref.index_id,
                        ChunkSetRow.id == ref.chunk_set_id,
                        DocumentRow.id == ref.document_id,
                    )
                ).one_or_none()
                if found is None:
                    raise APIError(
                        404, "retrieval_source_not_found", "选定的文档、版本或索引不存在。"
                    )
                index, version, document = found
                if index.state != "ready":
                    raise APIError(409, "vector_index_not_ready", "选定索引尚未发布，未调用模型。")
                profile = EmbeddingProfile.model_validate(index.profile)
                if index.profile_sha256 != profile.fingerprint or (
                    request.retrieval_mode != "keyword" and profile != self.profile
                ):
                    raise APIError(
                        409, "vector_space_mismatch", "索引与当前问题向量模型配置不相容。"
                    )
                total += index.point_count
                contexts[ref.index_id] = {
                    "filename": document.filename,
                    "parsing_warnings": version.parse_warnings,
                    "chunk_warnings": version.warnings,
                }
                if not native and request.retrieval_mode != "dense":
                    store = getattr(self.keyword_service, "store", None)
                    index_name = getattr(store, "index_name", None)
                    statement = select(KeywordIndexRow.id).where(
                        KeywordIndexRow.vector_index_id == ref.index_id,
                        KeywordIndexRow.state == "ready",
                        KeywordIndexRow.schema_sha256 == SCHEMA_SHA,
                        KeywordIndexRow.point_count == index.point_count,
                    )
                    if index_name is not None:
                        statement = statement.where(KeywordIndexRow.index_name == index_name)
                    if session.execute(statement.limit(1)).scalar_one_or_none() is None:
                        raise APIError(
                            409,
                            "keyword_index_not_ready",
                            "所选版本的关键词索引尚未发布，未调用模型。",
                        )
        if total > self.settings.retrieval_max_index_points:
            raise APIError(422, "retrieval_scope_budget", "选定索引总点数超过当前检索资源预算。")
        checkpoint()
        if not native:
            return contexts
        for ref in request.sources:
            checkpoint()
            if request.retrieval_mode != "keyword":
                self.vectors.validate_ready(ref.document_id, ref.chunk_set_id, ref.index_id)
                checkpoint()
            contexts[ref.index_id]["snapshot"] = self.vectors.chunks.source(
                ref.document_id, ref.chunk_set_id
            )
            checkpoint()
        return contexts

    def _resolve_and_check(self, request):
        checkpoint()
        if self.source_resolver is not None:
            request, selection = self.source_resolver.resolve(request)
        elif request.series_ids:
            raise APIError(503, "storage_not_configured", "逻辑文档检索需要数据库。")
        else:
            selection = {"mode": "explicit", "series": []}
        checkpoint()
        branches = 2 if request.retrieval_mode == "hybrid" else 1
        if (
            branches
            * len(request.sources)
            * request.candidate_k
            * (3 if request.rewrite_query else 1)
            > self.settings.retrieval_max_candidates
        ):
            raise APIError(422, "retrieval_candidate_budget", "候选数量超过当前检索资源预算。")
        if self.embedder.profile != self.profile:
            raise APIError(503, "query_embedding_invalid", "检索模型配置在运行期间发生变化。")
        if request.rewrite_query and self.query_rewriter is None:
            raise APIError(
                503, "query_rewrite_not_configured", "当前请求需要已配置的查询改写服务。"
            )
        if request.rewrite_query and self.query_rewriter.profile != self.rewrite_profile:
            raise APIError(503, "query_rewrite_profile_changed", "查询改写配置在运行期间发生变化。")
        if request.rerank and self.reranker is None:
            raise APIError(503, "rerank_not_configured", "所选请求需要已配置的重排序服务。")
        if request.retrieval_mode != "dense" and self.keyword_service is None:
            raise APIError(503, "keyword_not_configured", "所选检索模式需要已配置的关键词服务。")
        return request, selection

    def preflight(self, request):
        """Authorize the whole scope and check metadata budgets without paid/native I/O.

        Search repeats these checks in its worker: this read cannot lock permissions
        or a logical current revision for the lifetime of a network stream.
        """
        try:
            request, selection = self._resolve_and_check(request)
            self._preflight(request, native=False)
            self._recheck(request.sources, selection)
            checkpoint()
        except SQLAlchemyError as exc:
            raise APIError(503, "retrieval_storage_unavailable", "检索元数据暂不可用。") from exc
        except ValidationError as exc:
            raise APIError(409, "retrieval_source_invalid", "已保存的来源或模型配置无效。") from exc

    @staticmethod
    def _check_citations(chunk, snapshot):
        if not chunk.citations:
            raise APIError(409, "retrieval_source_invalid", "候选缺少来源引用。")
        for citation in chunk.citations:
            if not 1 <= citation.section_index <= len(snapshot.sections):
                raise APIError(409, "retrieval_source_invalid", "候选引用的来源单元不存在。")
            original = snapshot.sections[citation.section_index - 1].text
            if not (
                0 <= citation.start_char < citation.end_char <= len(original)
                and 0 <= citation.chunk_start_char < citation.chunk_end_char <= len(chunk.text)
            ):
                raise APIError(409, "retrieval_source_invalid", "候选引用范围无效。")
            source_text = (
                original[citation.start_char : citation.end_char]
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
            if source_text != chunk.text[citation.chunk_start_char : citation.chunk_end_char]:
                raise APIError(409, "retrieval_source_invalid", "候选引用与历史来源文本不符。")

    def _collect(self, request, request_id, contexts):
        checkpoint()
        self._recheck(request.sources, contexts.get("_source_selection"))
        checkpoint()
        embedding = None
        with (
            operation("retrieval.dense", stage="dense")
            if request.retrieval_mode != "keyword"
            else nullcontext()
        ):
            if request.retrieval_mode != "keyword":
                embedding = self.embedder.embed(request.question, request_id)
                checkpoint()
            if embedding is not None and (
                embedding.profile_fingerprint != self.profile.fingerprint
                or embedding.purpose != "query"
                or len(embedding.items) != 1
                or embedding.items[0].key != "query"
                or embedding.items[0].text_sha256
                != hashlib.sha256(request.question.encode()).hexdigest()
                or embedding.request_count != 1
            ):
                raise APIError(503, "query_embedding_invalid", "问题向量配置或数量不符。")
            candidates = []
            for ref in request.sources if embedding is not None else []:
                checkpoint()
                matches = self.vectors.query(
                    ref.document_id,
                    ref.chunk_set_id,
                    ref.index_id,
                    VectorQuery(
                        profile_sha256=embedding.profile_fingerprint,
                        vector=list(embedding.items[0].vector),
                        limit=request.candidate_k,
                    ),
                )
                checkpoint()
                metadata = contexts[ref.index_id]
                for hit in matches.items:
                    self._check_citations(hit.chunk, metadata["snapshot"])
                    source = EvidenceSource(
                        **ref.model_dump(),
                        filename=metadata["filename"],
                        chunk_id=hit.chunk.id,
                        ordinal=hit.chunk.ordinal,
                        citations=hit.chunk.citations,
                        parsing_warnings=metadata["parsing_warnings"],
                        chunk_warnings=metadata["chunk_warnings"],
                    )
                    candidates.append(Candidate(hit.score, hit.chunk, source))
            candidates = [
                replace(
                    c, score_details={str(c.chunk.id): {"dense": {"rank": i, "score": c.score}}}
                )
                for i, c in enumerate(ranked(candidates), 1)
            ]
        keyword = []
        if request.retrieval_mode != "dense":
            with operation("retrieval.lexical", stage="lexical"):
                checkpoint()
                hits = self.keyword_service.search(
                    request.question, request.sources, request.candidate_k * len(request.sources)
                )
                checkpoint()
                for score, chunk, ref in hits:
                    metadata = contexts[ref.index_id]
                    self._check_citations(chunk, metadata["snapshot"])
                    source = EvidenceSource(
                        **ref.model_dump(),
                        filename=metadata["filename"],
                        chunk_id=chunk.id,
                        ordinal=chunk.ordinal,
                        citations=chunk.citations,
                        parsing_warnings=metadata["parsing_warnings"],
                        chunk_warnings=metadata["chunk_warnings"],
                    )
                    keyword.append(Candidate(score, chunk, source))
                keyword = [
                    replace(
                        c,
                        score_details={str(c.chunk.id): {"keyword": {"rank": i, "score": c.score}}},
                    )
                    for i, c in enumerate(ranked(keyword), 1)
                ]
        dense_count = len(candidates)
        if request.retrieval_mode == "keyword":
            candidates = keyword
        if request.retrieval_mode == "hybrid":
            with operation("retrieval.fuse", stage="fusion"):
                try:
                    candidates = fuse(candidates, keyword, self.settings.hybrid_rrf_constant)
                except ValueError as exc:
                    raise APIError(
                        409, "hybrid_candidates_invalid", "两路候选的来源或清单不一致。"
                    ) from exc
        return candidates, embedding, {"dense": dense_count, "keyword": len(keyword)}

    def search(self, request: RetrievalRequest, *, request_id=None) -> RetrievalResponse:
        # Standalone retrieval (CLI/evaluation as well as HTTP) needs the same
        # pinned source guard while native model admission waits for capacity.
        with ExitStack() as stack:
            if getattr(self.settings, "resource_enabled", False) and current_control() is None:
                scope = current_scope(getattr(self.vectors, "database", None))
                stack.enter_context(
                    request_control_scope(
                        RequestControl(
                            self.settings.resource_model_timeout_seconds,
                            credential_expires_at=scope.verified_credential_expires_at,
                        )
                    )
                )
            return self._search(request, request_id=request_id)

    def _search(self, request: RetrievalRequest, *, request_id=None) -> RetrievalResponse:
        request_id = request_id if request_id is not None else current_request_id() or uuid4()
        with bind_request_id(request_id), operation("retrieval.search", stage="retrieval") as span:
            result = self._search_impl(request, request_id=request_id)
            span.set_attributes(count_items=len(result.evidence))
            return result

    def _search_impl(self, request: RetrievalRequest, *, request_id) -> RetrievalResponse:
        if not self.slots.acquire(blocking=False):
            raise APIError(503, "retrieval_busy", "检索并发达到当前上限，请稍后重试。")
        control, guard_token = current_control(), None
        try:
            emit_progress("source_check")
            request, selection = self._resolve_and_check(request)
            if control is not None:
                guard_token = control.add_guard(lambda: self._recheck(request.sources, selection))
            checkpoint()
            contexts = self._preflight(request)
            contexts["_source_selection"] = selection
            if request.retrieval_mode != "dense":
                checkpoint()
                self.keyword_service.preflight(request.sources)
                checkpoint()
            rewrite = None
            queries = (request.question,)
            if request.rewrite_query:
                with operation("query.rewrite", stage="rewrite", template_version=REWRITE_VERSION):
                    emit_progress("query_rewrite")
                    try:
                        rewrite_prompt = prepare_rewrite_prompt(
                            request.question, self.rewrite_profile.max_input_bytes
                        )
                        self._recheck(request.sources, selection)
                        checkpoint()
                        result = self.query_rewriter.rewrite(request.question, request_id)
                        checkpoint()
                    except (GenerationError, EmbeddingError) as exc:
                        code = (
                            exc.code
                            if exc.code.startswith("query_rewrite_")
                            else "query_rewrite_" + exc.code
                        )
                        status = (
                            429
                            if exc.code == "budget_exceeded"
                            else 422
                            if exc.code
                            in ("query_rewrite_input_budget", "query_rewrite_question_invalid")
                            else 503
                        )
                        raise APIError(
                            status, code, "查询改写失败，未自动替换原问题或回退。"
                        ) from exc
                    queries, rewrite = result.queries, result.receipt
                    if (
                        not isinstance(queries, tuple)
                        or not 1 <= len(queries) <= 3
                        or queries[0] != request.question
                        or any(not isinstance(q, str) or not q.strip() for q in queries)
                        or len(set(queries)) != len(queries)
                        or rewrite is None
                        or rewrite.model_requests != 1
                        or self.query_rewriter.profile != self.rewrite_profile
                        or rewrite.profile_sha256 != self.rewrite_profile.fingerprint
                        or rewrite.model != self.rewrite_profile.model
                        or rewrite.prompt_version != "query-rewrite-v1"
                        or rewrite.prompt_sha256 != rewrite_prompt.sha256
                        or rewrite.input_bytes != rewrite_prompt.input_bytes
                        or rewrite.max_input_bytes != self.rewrite_profile.max_input_bytes
                        or rewrite.max_output_tokens != self.rewrite_profile.max_output_tokens
                        or rewrite.finish_reason != "stop"
                        or rewrite.model_call_id is None
                    ):
                        raise APIError(
                            503,
                            "query_rewrite_result_invalid",
                            "查询改写回执或原问题保留校验失败。",
                        )
            emit_progress("retrieving", query_count=len(queries))
            variants, branch_counts = [], []
            input_tokens, model_requests = 0, 0
            for question in queries:
                checkpoint()
                variant = request.model_copy(update={"question": question, "rewrite_query": False})
                items, embedding, counts = self._collect(variant, request_id, contexts)
                variants.append(items)
                branch_counts.append(counts)
                if embedding is not None:
                    input_tokens += embedding.reported_input_tokens
                    model_requests += embedding.request_count
            with (
                operation("retrieval.fuse", stage="fusion") if len(variants) > 1 else nullcontext()
            ):
                try:
                    candidates = (
                        variants[0]
                        if len(variants) == 1
                        else fuse_queries(variants, self.settings.hybrid_rrf_constant)
                    )
                except ValueError as exc:
                    raise APIError(
                        409, "query_fusion_invalid", "多路查询候选的来源或清单不一致。"
                    ) from exc
            candidate_trace = [
                {
                    "source": c.source.model_dump(mode="json"),
                    "text_sha256": c.chunk.sha256,
                    "score": c.score,
                    "score_details": c.score_details,
                }
                for c in ranked(candidates)
            ]
            reranking = None
            if request.rerank and candidates:
                with operation("rerank.rank", stage="rerank", count_items=len(candidates)):
                    emit_progress("reranking", candidate_count=len(candidates))
                    before = {(c.source.index_id, c.chunk.id): c for c in candidates}
                    self._recheck(request.sources, selection)
                    checkpoint()
                    candidates, reranking = self.reranker.rerank(
                        request.question, candidates, request_id
                    )
                    checkpoint()
                    # A ranking provider may change order/score, never source identity or text.
                    if (
                        len(candidates) != len(before)
                        or {(c.source.index_id, c.chunk.id) for c in candidates} != set(before)
                        or any(
                            c.chunk != before[(c.source.index_id, c.chunk.id)].chunk
                            or c.source != before[(c.source.index_id, c.chunk.id)].source
                            for c in candidates
                        )
                        or reranking is None
                        or reranking.model_requests != 1
                        or reranking.candidate_count != len(before)
                        or reranking.profile_sha256 != self.reranker.profile.fingerprint
                    ):
                        raise APIError(
                            503, "rerank_result_invalid", "重排序改变了来源清单或回执无效。"
                        )
            checkpoint()
            bundle = organize(
                candidates,
                top_k=request.top_k,
                max_chars=request.max_context_chars,
                min_score=request.min_score,
                overlap_ratio=self.settings.retrieval_overlap_ratio,
            )
            self._recheck(request.sources, selection)
            checkpoint()
            return RetrievalResponse(
                **bundle.model_dump(),
                request_id=request_id,
                question=request.question,
                profile_sha256=self.profile.fingerprint
                if request.retrieval_mode != "keyword"
                else SCHEMA_SHA,
                model_input_tokens=input_tokens
                + (rewrite.input_tokens if rewrite else 0)
                + (reranking.input_tokens if reranking else 0),
                model_requests=model_requests
                + (rewrite.model_requests if rewrite else 0)
                + (reranking.model_requests if reranking else 0),
                query_rewrite=rewrite,
                reranking=reranking,
                score_kind="rerank"
                if request.rerank
                else "query_rrf"
                if len(queries) > 1
                else {"dense": "cosine", "keyword": "bm25", "hybrid": "rrf"}[
                    request.retrieval_mode
                ],
                sources=request.sources,
                policy={
                    "source_selection": selection,
                    "candidate_k_per_index": request.candidate_k,
                    "top_k": request.top_k,
                    "min_score": request.min_score,
                    "max_context_chars": request.max_context_chars,
                    "overlap_ratio": self.settings.retrieval_overlap_ratio,
                    "version": "retrieval-v3",
                    "rewrite_query": request.rewrite_query,
                    "query_variants": list(queries),
                    "query_strategy": "multi-query-rrf-v1" if len(queries) > 1 else "original-v1",
                    "query_rrf_constant": self.settings.hybrid_rrf_constant
                    if len(queries) > 1
                    else None,
                    "variant_branch_candidates": branch_counts,
                    "first_stage_candidates": candidate_trace,
                    "rerank": request.rerank,
                    "rerank_stage": "before-context-selection" if request.rerank else None,
                    "retrieval_mode": request.retrieval_mode,
                    "keyword_schema_sha256": SCHEMA_SHA
                    if request.retrieval_mode != "dense"
                    else None,
                    "rrf_constant": self.settings.hybrid_rrf_constant
                    if request.retrieval_mode == "hybrid"
                    else None,
                    "branch_candidates": {
                        name: sum(c[name] for c in branch_counts) for name in ("dense", "keyword")
                    },
                },
            )
        except EmbeddingError as exc:
            if exc.code == "input_too_long":
                raise APIError(
                    422,
                    "query_too_long",
                    "问题超过模型输入长度限制，请缩短问题。",
                    {"request_id": str(request_id)},
                ) from exc
            status = 429 if exc.code == "budget_exceeded" else 503
            raise APIError(
                status,
                exc.code,
                "问题向量化失败，未返回部分检索结果。",
                {"request_id": str(request_id)},
            ) from exc
        except SQLAlchemyError as exc:
            raise APIError(
                503,
                "retrieval_storage_unavailable",
                "检索元数据暂不可用。",
                {"request_id": str(request_id)},
            ) from exc
        except APIError as exc:
            raise APIError(
                exc.status_code,
                exc.code,
                exc.message,
                {**(exc.context or {}), "request_id": str(request_id)},
                headers=exc.headers,
            ) from exc
        except ValidationError as exc:
            raise APIError(409, "retrieval_source_invalid", "已保存的来源或模型配置无效。") from exc
        finally:
            try:
                if guard_token is not None:
                    control.unregister_guard(guard_token)
            finally:
                self.slots.release()
