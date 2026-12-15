"""Private exact-answer identity and authoritative, model-free replay checks.

Redis never authorizes a source. Preparation authorizes the whole original scope
and resolves logical heads before a key is computed. Replay additionally audits
the native indexes and reconstructs every evidence and quote from PG history.
"""

import hashlib
import hmac
import json
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from pydantic import SecretStr, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import ChunkSetRow, DocumentRow, KeywordIndexRow, VectorIndexRow
from app.errors import APIError
from app.generation.models import AnswerCitation, ClaimEvidence, GeneratedAnswer, GeneratedClaim
from app.generation.prompt import GenerationError, prepare_prompt
from app.generation.support import (
    SupportRejected,
    SupportVerdict,
    check_claims,
    prepare_verification,
)
from app.keywords.opensearch import SCHEMA_SHA
from app.request_control import checkpoint
from app.retrieval.models import EvidenceSource


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


@lru_cache(maxsize=1)
def application_code_sha256():
    """Fingerprint this process's deployed sources once, including all quality gates.

    A code deployment starts a new process. Repeated source-tree edits by development
    tooling do not redefine already imported code halfway through an active answer.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _safe(value):
    if isinstance(value, SecretStr):
        raise TypeError("Secrets cannot be fingerprinted")
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, UUID | Decimal):
        return str(value)
    return value


def _processing(service):
    settings = service.settings
    # Fingerprint the real deployed limits and model selection. Connection secrets,
    # access tokens, cache transport/TTLs and request IDs never enter this object.
    raw = settings.model_dump() if hasattr(settings, "model_dump") else vars(settings)
    prefixes = (
        "model_",
        "embedding_",
        "generation_",
        "retrieval_",
        "rerank_",
        "query_rewrite_",
        "hybrid_",
        "stream_",
    )
    policy = {
        name: _safe(value)
        for name, value in raw.items()
        if name.startswith(prefixes)
        and not isinstance(value, SecretStr)
        and not any(word in name for word in ("password", "secret", "api_key", "token_key"))
    }
    retrieval = service.retrieval
    profiles = {}
    for name, component in (
        ("generation", service.generator),
        ("embedding", retrieval.embedder),
        ("rerank", retrieval.reranker),
        ("rewrite", retrieval.query_rewriter),
    ):
        if component is None:
            profiles[name] = None
            continue
        profiles[name] = {
            attribute: _safe(getattr(component, attribute))
            for attribute in ("profile", "verification_profile", "limits")
            if getattr(component, attribute, None) is not None
        }
    # Profiles include provider/deployment/revision/price version. Actual price
    # calculations, prompt text and deterministic support policy enter code SHA.
    return {
        "settings": policy,
        "profiles": profiles,
        "application_code_sha256": application_code_sha256(),
    }


def _changed():
    return APIError(409, "answer_cache_source_changed", "回答缓存的来源或处理策略已变化，请重试。")


@dataclass(frozen=True)
class CacheSnapshot:
    service: object
    original_request: object
    request: object
    selection: dict
    key_material: dict

    @classmethod
    def prepare(cls, service, request):
        """Resolve + authorize before any cache access; no model/native-store I/O."""
        checkpoint()
        retrieval = service.retrieval
        try:
            if service.generator.profile != service.profile:
                raise APIError(503, "generation_profile_changed", "回答模型配置发生变化。")
            resolved, selection = retrieval._resolve_and_check(request)
            retrieval._preflight(resolved, native=False)
            database = retrieval.vectors.database
            scope = current_scope(database)
            rows = []
            with database.sessions() as session:
                AccessPolicy(database).require_all_documents(
                    session, [ref.document_id for ref in resolved.sources]
                )
                for ref in resolved.sources:
                    found = session.execute(
                        select(DocumentRow, ChunkSetRow, VectorIndexRow)
                        .join(ChunkSetRow, ChunkSetRow.document_id == DocumentRow.id)
                        .join(VectorIndexRow, VectorIndexRow.chunk_set_id == ChunkSetRow.id)
                        .where(
                            DocumentRow.id == ref.document_id,
                            ChunkSetRow.id == ref.chunk_set_id,
                            VectorIndexRow.id == ref.index_id,
                        )
                    ).one_or_none()
                    if found is None:
                        raise APIError(404, "retrieval_source_not_found", "选定来源不存在。")
                    document, chunks, vector = found
                    keywords = []
                    if resolved.retrieval_mode != "dense":
                        namespace = retrieval.keyword_service.store.index_name
                        for row in session.scalars(
                            select(KeywordIndexRow)
                            .where(
                                KeywordIndexRow.vector_index_id == ref.index_id,
                                KeywordIndexRow.index_name == namespace,
                                KeywordIndexRow.schema_sha256 == SCHEMA_SHA,
                            )
                            .order_by(KeywordIndexRow.id)
                        ):
                            keywords.append(
                                {
                                    name: _safe(getattr(row, name))
                                    for name in (
                                        "id",
                                        "index_name",
                                        "schema_sha256",
                                        "manifest_sha256",
                                        "state",
                                        "point_count",
                                        "failure_code",
                                    )
                                }
                            )
                    rows.append(
                        {
                            "source": ref.model_dump(mode="json"),
                            "knowledge_base_id": str(document.knowledge_base_id),
                            "organization_id": str(document.organization_id),
                            "document": {
                                name: _safe(getattr(document, name))
                                for name in (
                                    "sha256",
                                    "parsed_sha256",
                                    "status",
                                    "filename",
                                    "parser",
                                    "format",
                                    "char_count",
                                    "section_count",
                                    "warnings",
                                )
                            },
                            "chunks": {
                                name: _safe(getattr(chunks, name))
                                for name in (
                                    "input_sha256",
                                    "policy_sha256",
                                    "policy",
                                    "chunk_count",
                                    "warnings",
                                    "parse_warnings",
                                )
                            },
                            "source_snapshot_sha256": _sha(chunks.source_snapshot),
                            "vector": {
                                name: _safe(getattr(vector, name))
                                for name in (
                                    "profile",
                                    "profile_sha256",
                                    "manifest_sha256",
                                    "collection",
                                    "point_count",
                                    "state",
                                    "failure_code",
                                )
                            },
                            "keywords": keywords,
                        }
                    )
            retrieval._recheck(resolved.sources, selection)
            material = {
                "schema": "private-exact-answer-v1",
                "organization_id": str(scope.organization_id),
                "principal_id": str(scope.principal_id),
                "knowledge_base_route": str(scope.knowledge_base_id)
                if scope.knowledge_base_id is not None
                else None,
                "knowledge_base_ids": sorted({row["knowledge_base_id"] for row in rows}),
                "request": resolved.model_dump(mode="json", exclude={"cache_mode"}),
                "source_selection": selection,
                "sources": rows,
                "processing": _processing(service),
            }
            checkpoint()
            return cls(
                service,
                request.model_copy(deep=True),
                resolved.model_copy(deep=True),
                selection,
                material,
            )
        except SQLAlchemyError as exc:
            raise APIError(503, "retrieval_storage_unavailable", "检索元数据暂不可用。") from exc
        except ValidationError as exc:
            raise APIError(409, "retrieval_source_invalid", "来源或处理配置无效。") from exc

    @property
    def fingerprint(self):
        return _sha(self.key_material)

    def digest(self, secret):
        key = secret.encode() if isinstance(secret, str) else secret
        return hmac.new(key, _json(self.key_material).encode(), hashlib.sha256).hexdigest()

    def key_digest(self, secret):
        return self.digest(secret)

    def assert_result(self, result):
        result = getattr(result, "retrieval", result)
        if (
            result.question != self.request.question
            or result.sources != self.request.sources
            or result.policy.get("source_selection") != self.selection
        ):
            raise _changed()
        expected_policy = {
            "candidate_k_per_index": self.request.candidate_k,
            "top_k": self.request.top_k,
            "min_score": self.request.min_score,
            "max_context_chars": self.request.max_context_chars,
            "overlap_ratio": self.service.settings.retrieval_overlap_ratio,
            "rewrite_query": self.request.rewrite_query,
            "rerank": self.request.rerank,
            "retrieval_mode": self.request.retrieval_mode,
        }
        expected_profile = (
            SCHEMA_SHA
            if self.request.retrieval_mode == "keyword"
            else self.service.retrieval.profile.fingerprint
        )
        if (
            any(result.policy.get(name) != value for name, value in expected_policy.items())
            or result.profile_sha256 != expected_profile
        ):
            raise _changed()

    def recheck(self, after_result=None):
        if after_result is not None:
            self.assert_result(after_result)
        # Recheck the pinned selection first: a moved current head or delete/restore
        # generation cannot silently become a new valid result under the old key.
        self.service.retrieval._recheck(self.request.sources, self.selection)
        fresh = type(self).prepare(self.service, self.original_request)
        if fresh.key_material != self.key_material:
            raise _changed()

    def guard(self):
        """Fresh authorization/head/lifecycle check for frequent streaming checkpoints.

        This deliberately does not rebuild source manifests at each raw provider
        delta. Full fingerprint checks remain mandatory at lookup, cache publication
        and final response handoff; validate_hit additionally audits native indexes.
        """
        retrieval = self.service.retrieval
        try:
            scope = current_scope(retrieval.vectors.database)
            route = str(scope.knowledge_base_id) if scope.knowledge_base_id is not None else None
            if (
                str(scope.organization_id) != self.key_material["organization_id"]
                or str(scope.principal_id) != self.key_material["principal_id"]
                or route != self.key_material["knowledge_base_route"]
            ):
                raise _changed()
            retrieval._recheck(self.request.sources, self.selection)
        except SQLAlchemyError as exc:
            raise APIError(503, "retrieval_storage_unavailable", "检索元数据暂不可用。") from exc

    def validate_hit(self, answer):
        """Rebuild authoritative evidence/anchors and quality prompts, without LLMs.

        The signed cache envelope and origin ModelCallRow proof belong to the cache
        engine; this method validates the exact source contents and answer structure.
        """
        self.recheck(answer)
        retrieval = self.service.retrieval
        result = answer.retrieval
        if (
            answer.status != "answered"
            or result.status != "evidence"
            or answer.reason
            or answer.generation is None
            or answer.verification is None
            or answer.request_id != result.request_id
            or not 1 <= len(result.evidence) <= self.request.top_k
            or result.stats.selected != len(result.evidence)
            or result.context_chars > self.request.max_context_chars
        ):
            raise _changed()
        contexts = retrieval._preflight(self.request, native=True)
        if self.request.retrieval_mode != "dense":
            retrieval.keyword_service.preflight(self.request.sources)
        chunks = {}
        for ref in self.request.sources:
            chunks[ref.index_id] = {
                chunk.id: chunk
                for chunk in retrieval.vectors.indexed_chunks(
                    ref.document_id, ref.chunk_set_id, ref.index_id
                )
            }
        selected = {ref.index_id: ref for ref in self.request.sources}
        for evidence in result.evidence:
            if not evidence.sources:
                raise _changed()
            for source in evidence.sources:
                ref = selected.get(source.index_id)
                if ref is None or (source.document_id, source.chunk_set_id) != (
                    ref.document_id,
                    ref.chunk_set_id,
                ):
                    raise _changed()
                chunk = chunks[source.index_id].get(source.chunk_id)
                if chunk is None or (chunk.text, chunk.sha256) != (
                    evidence.text,
                    evidence.text_sha256,
                ):
                    raise _changed()
                metadata = contexts[source.index_id]
                expected = EvidenceSource(
                    **ref.model_dump(),
                    filename=metadata["filename"],
                    chunk_id=chunk.id,
                    ordinal=chunk.ordinal,
                    citations=chunk.citations,
                    parsing_warnings=metadata["parsing_warnings"],
                    chunk_warnings=metadata["chunk_warnings"],
                )
                if source != expected:
                    raise _changed()
                retrieval._check_citations(chunk, metadata["snapshot"])
        try:
            # Final anchors retain each original exact quote, which lets the normal
            # deterministic quality gate rebuild and compare every stored anchor.
            generated = GeneratedAnswer(
                status="answered",
                answer=answer.answer,
                citations=[citation.evidence_id for citation in answer.citations],
                claims=[
                    GeneratedClaim(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        supports=[
                            ClaimEvidence(evidence_id=anchor.evidence_id, quote=anchor.text)
                            for anchor in claim.anchors
                        ],
                    )
                    for claim in answer.claims
                ],
            )
            checked = check_claims(
                generated, result, self.service.citations.snapshots(result.evidence)
            )
            if _json(checked) != _json([c.model_dump() for c in answer.claims]):
                raise _changed()
            by_id = {item.evidence_id: item for item in result.evidence}
            expected_citations = [
                AnswerCitation(
                    evidence_id=identity,
                    text_sha256=by_id[identity].text_sha256,
                    sources=by_id[identity].sources,
                )
                for identity in generated.citations
            ]
            if answer.citations != expected_citations:
                raise _changed()
            prompt = prepare_prompt(result, self.service.profile.max_input_bytes)
            self.service._check_receipt(answer.generation, self.service.profile, prompt)
            profile = self.service.generator.verification_profile
            support_prompt = prepare_verification(result, generated, profile.max_input_bytes)
            self.service._check_receipt(answer.verification, profile, support_prompt)
            support = answer.support_check
            verdict = SupportVerdict.model_validate(support.get("verdict"))
            verdict_claims = verdict.claims
            if (
                support.get("policy") != "claim-quotes-v1"
                or support.get("stage") != "auxiliary_model_checked"
                or support.get("exact_quotes") is not True
                or support.get("numeric_gate") is not True
                or support.get("semantic_check_is_auxiliary") is not True
                or verdict.conflict is not False
                or verdict.evidence_sufficient is not True
                or len(verdict_claims) != len(generated.claims)
                or {v.claim_id for v in verdict_claims} != {c.claim_id for c in generated.claims}
                or not all(v.supported is True for v in verdict_claims)
            ):
                raise _changed()
        except (SupportRejected, GenerationError, ValidationError, KeyError, TypeError) as exc:
            raise _changed() from exc
        self.recheck(answer)
