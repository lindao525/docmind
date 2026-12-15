"""Bind portable source keys to verified local documents, chunks and native vectors."""

from contextlib import ExitStack, contextmanager
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import select

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import ChunkRow, ChunkSetRow, DocumentRow, VectorIndexRow
from app.documents.chunk_models import ChunkOptions, ChunkPolicy
from app.documents.chunking import fingerprint as chunk_fingerprint
from app.documents.lifecycle import document_series_id, lifecycle_state
from app.documents.models import ParsedUpload
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddedItem, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding, make_profile
from app.embeddings.service import EmbeddingService
from app.errors import APIError
from app.evaluation.artifacts import read_json, write_json
from app.evaluation.dataset import DatasetError, sha256
from app.request_control import RequestControl, current_control, request_control_scope

CHUNK_OPTIONS = {"max_chars": 64, "overlap_chars": 4, "include_heading": False}


@contextmanager
def _embedding_source_scope(database, settings, sources):
    """Pin the exact document/chunk sources through every paid batch queue wait."""
    if not getattr(settings, "resource_enabled", False):
        yield
        return
    with ExitStack() as stack:
        control = current_control()
        if control is None:
            scope = current_scope(database)
            control = stack.enter_context(
                request_control_scope(
                    RequestControl(
                        settings.resource_model_timeout_seconds,
                        credential_expires_at=scope.verified_credential_expires_at,
                    )
                )
            )
        policy = AccessPolicy(database)

        def read_sources():
            pinned = []
            with database.sessions() as session:
                for document_id, chunk_set_id in sources:
                    document = policy.require_document(session, document_id, action="write")
                    version = session.get(ChunkSetRow, chunk_set_id)
                    if version is None or version.document_id != document_id:
                        raise APIError(
                            409,
                            "evaluation_embedding_source_changed",
                            "评估向量化的来源版本已变化。",
                        )
                    series_id = document_series_id(session, document_id)
                    pinned.append(
                        (
                            document_id,
                            chunk_set_id,
                            document.sha256,
                            document.parsed_sha256,
                            version.input_sha256,
                            version.policy_sha256,
                            series_id,
                            lifecycle_state(session, series_id) if series_id else None,
                        )
                    )
            return tuple(pinned)

        expected = read_sources()

        def guard():
            if read_sources() != expected:
                raise APIError(
                    409, "evaluation_embedding_source_changed", "评估向量化的来源或生命周期已变化。"
                )

        token = control.add_guard(guard)
        stack.callback(control.unregister_guard, token)
        control.checkpoint()
        yield
        control.checkpoint()


def bind_corpus(release, inputs, documents, vectors, settings, path, *, chunk_options=None):
    # Preserve the original default header/cache identity. A trial gets its own local
    # options instead of changing shared module state for the following trials.
    options = dict(CHUNK_OPTIONS)
    if chunk_options is not None:
        try:
            options.update(ChunkOptions.model_validate(chunk_options).model_dump(exclude_none=True))
            ChunkPolicy(**options)
        except ValidationError as exc:
            raise DatasetError("Invalid explicit experiment chunk options") from exc
    access = AccessPolicy(documents.database)
    with documents.database.sessions() as session:
        target = access.require_default_write_kb(session)
        target_organization_id, target_knowledge_base_id = target.organization_id, target.id
    profile = make_profile(settings.model_api_host, settings.embedding_dimensions)
    header = {
        "dataset_release_sha256": release.release_sha256,
        "chunk_options": options,
        "embedding_profile": profile.model_dump(),
    }
    state = (
        read_json(path)
        if path.exists()
        else {**header, "documents": {}, "embedding_state": "not_started"}
    )
    if any(state.get(k) != v for k, v in header.items()):
        raise DatasetError("Existing binding does not match release, chunk policy or model")
    requested = sorted({k for item in inputs for k in item["requested_documents"]})
    corpus = {d.document_key: d for d in release.documents}
    prepared = {}
    for key in requested:
        source = corpus[key]
        # Authorization-negative or heldout content is never implicitly added to this run.
        if source.organization != "aurora" or source.knowledge_base != "general":
            raise DatasetError("This development runtime only supports the declared public scope")
        binding = state["documents"].get(key, {})
        if binding:
            if binding.get("original_sha256") != source.original_sha256:
                raise DatasetError("Stored source binding digest differs from release")
            did = UUID(binding["document_id"])
        else:
            filename = f"eval-{release.release_sha256[:12]}-{key}.md"
            with documents.database.sessions() as session:
                rows = session.scalars(
                    select(DocumentRow).where(
                        DocumentRow.organization_id == target_organization_id,
                        DocumentRow.knowledge_base_id == target_knowledge_base_id,
                        DocumentRow.filename == filename,
                        DocumentRow.sha256 == source.original_sha256,
                    )
                ).all()
            if len(rows) > 1:
                raise DatasetError(
                    "Ambiguous duplicate imports; resolve the binding before new calls"
                )
            if rows:
                did = rows[0].id
                if rows[0].status != "parsed":
                    raise DatasetError(
                        "Previous import is incomplete; inspect recovery before retry"
                    )
            else:
                raw = (release.root / source.source_path).read_bytes()
                parsed = documents.parsers.find(".md").parse(raw)
                upload = ParsedUpload(filename, raw, "text/markdown", parsed, sha256(raw))
                did = documents.create(upload).id
            binding = {"document_id": str(did), "original_sha256": source.original_sha256}
            state["documents"][key] = binding
            write_json(path, state)
        metadata = documents.metadata(did)
        if (
            metadata.organization_id != target_organization_id
            or metadata.knowledge_base_id != target_knowledge_base_id
        ):
            raise DatasetError("Existing binding does not belong to the target knowledge base")
        if metadata.sha256 != source.original_sha256:
            raise DatasetError("Imported original differs from release")
        result = vectors.chunks.build(did, ChunkOptions(**options))
        sid = result.chunk_set.id
        snapshot = vectors.chunks.source(did, sid)
        if [
            sha256(s.text.encode()) for s in snapshot.sections
        ] != source.section_sha256 or snapshot.original_sha256 != source.original_sha256:
            raise DatasetError("Runtime source snapshot differs from gold source")
        binding.update(chunk_set_id=str(sid), policy_sha256=result.chunk_set.policy_sha256)
        with vectors.database.sessions() as session:
            AccessPolicy(vectors.database).require_document(session, did)
            chunk_rows = session.scalars(
                select(ChunkRow).where(ChunkRow.chunk_set_id == sid).order_by(ChunkRow.ordinal)
            ).all()
            indexes = session.scalars(
                select(VectorIndexRow).where(
                    VectorIndexRow.chunk_set_id == sid,
                    VectorIndexRow.profile_sha256 == profile.fingerprint,
                )
            ).all()
        if len(indexes) > 1 and "index_id" not in binding:
            raise DatasetError("Multiple index manifests require an explicit binding")
        selected = next((i for i in indexes if str(i.id) == binding.get("index_id")), None)
        selected = selected or (indexes[0] if len(indexes) == 1 else None)
        prepared[key] = (did, sid, chunk_rows)
        if selected is not None:
            if selected.state != "ready":
                vectors.reconcile(did, sid, selected.id)
            vectors.validate_ready(did, sid, selected.id)
            binding.update(index_id=str(selected.id), point_count=selected.point_count)
        write_json(path, state)
    missing = [key for key in requested if "index_id" not in state["documents"][key]]
    if missing:
        # A later experiment may add source documents; never reuse an unrelated batch cache.
        batch_key = chunk_fingerprint(
            [
                {"key": str(c.id), "text_sha256": c.sha256}
                for key in missing
                for c in prepared[key][2]
            ]
        )[:16]
        cache = path.with_name(path.stem + "-vectors-" + batch_key + ".json")
        if cache.exists():
            saved = read_json(cache)
            if saved["profile"] != profile.model_dump():
                raise DatasetError("Vector cache profile mismatch")
            items = [
                EmbeddedItem(i["key"], i["text_sha256"], tuple(i["vector"])) for i in saved["items"]
            ]
        else:
            if state["embedding_state"] == "in_flight":
                raise DatasetError("Previous embedding result is unknown; no automatic paid replay")
            batch = [EmbeddingInput(str(c.id), c.text) for key in missing for c in prepared[key][2]]
            state["embedding_state"] = "in_flight"
            write_json(path, state)
            budget = ModelBudget(
                documents.database,
                settings.model_monthly_budget_cny,
                settings.model_job_budget_cny,
                uuid4(),
            )
            provider = DashScopeEmbedding(
                settings.model_api_host,
                settings.model_api_key.get_secret_value(),
                budget,
                settings.embedding_dimensions,
                settings=settings,
            )
            try:
                with _embedding_source_scope(
                    documents.database,
                    settings,
                    [(prepared[key][0], prepared[key][1]) for key in missing],
                ):
                    result = EmbeddingService(
                        provider, BatchLimits(max_items=10, max_input_tokens=8192)
                    ).run(batch, "document")
            finally:
                provider.close()
            items = list(result.items)
            write_json(
                cache,
                {
                    "profile": profile.model_dump(),
                    "items": [
                        {"key": i.key, "text_sha256": i.text_sha256, "vector": list(i.vector)}
                        for i in items
                    ],
                },
            )
        by_key = {i.key: i for i in items}
        for key in missing:
            did, sid, chunk_rows = prepared[key]
            built = vectors.build(did, sid, profile, [by_key[str(c.id)] for c in chunk_rows])
            state["documents"][key].update(
                index_id=str(built.index.id), point_count=built.index.point_count
            )
            write_json(path, state)
        state["embedding_state"] = "complete"
        write_json(path, state)
    bindings = {k: state["documents"][k] for k in requested}
    return {
        **header,
        "documents": bindings,
        "embedding_profile_sha256": profile.fingerprint,
        "chunk_options_sha256": chunk_fingerprint(options),
    }


def export_catalog(vectors, binding):
    """Export every immutable chunk with fail-closed count and pagination checks.

    Chunk ordinals are one-based and contiguous. The API page limit is 100;
    pagination is required for larger policies/corpora instead of silently losing
    their later evidence spans in the evaluation catalog.
    """
    catalog = {}
    for key, item in binding["documents"].items():
        expected = item["point_count"]
        if type(expected) is not int or expected < 1:
            raise DatasetError("Runtime chunk catalog has an invalid bound point count")
        document_id, chunk_set_id = UUID(item["document_id"]), UUID(item["chunk_set_id"])
        after, chunks, identifiers = 0, [], set()
        while True:
            page = vectors.chunks.chunks(document_id, chunk_set_id, after, 100)
            if page.chunk_set_id != chunk_set_id or page.chunk_count != expected:
                raise DatasetError("Runtime chunk catalog scope/count differs from binding")
            if len(page.items) > 100:
                raise DatasetError("Runtime chunk catalog returned an oversized page")
            for chunk in page.items:
                if chunk.ordinal != len(chunks) + 1 or chunk.id in identifiers:
                    raise DatasetError(
                        "Runtime chunk catalog has duplicate IDs or invalid ordinals"
                    )
                identifiers.add(chunk.id)
                chunks.append(chunk.model_dump(mode="json"))
            if len(chunks) > expected:
                raise DatasetError("Runtime chunk catalog exceeds the bound point count")
            cursor = page.next_after_ordinal
            if cursor is None:
                break
            if len(chunks) >= expected:
                raise DatasetError(
                    "Runtime chunk catalog claims pages beyond its bound point count"
                )
            if (
                not page.items
                or type(cursor) is not int
                or cursor != len(chunks)
                or cursor <= after
            ):
                raise DatasetError("Runtime chunk catalog pagination did not advance correctly")
            after = cursor
        if len(chunks) != expected:
            raise DatasetError("Runtime chunk catalog was truncated")
        catalog[key] = chunks
    return catalog
