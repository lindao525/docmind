"""Durable, fenced native-copy maintenance. Never constructs a model client.

PostgreSQL source is authoritative; native stores are disposable copies. The
complete source manifest is validated and persisted before the first mutation.
"""

import logging
import math
import signal
import threading
from contextlib import ExitStack
from contextvars import copy_context
from copy import copy
from datetime import timedelta
from uuid import UUID, uuid4, uuid5

from pydantic import ValidationError
from sqlalchemy import func, or_, select

from app.access.context import AccessContext, access_scope
from app.access.policy import AccessPolicy
from app.database import (
    ChunkRow,
    ChunkSetRow,
    Database,
    DocumentLifecycleRow,
    DocumentMaintenanceRow,
    DocumentRevisionRow,
    DocumentRow,
    DocumentSeriesRow,
    IngestionJobRow,
    KeywordIndexRow,
    VectorIndexRow,
    VectorPointRow,
)
from app.documents.chunk_models import ChunkData, ChunkPolicy, ChunkSourceSnapshot
from app.documents.chunking import ChunkEngine, chunk_set_identity, fingerprint
from app.documents.lifecycle import append_lifecycle_event, lifecycle_state, mutation_guard
from app.documents.parse_worker import decode_result
from app.documents.storage import parsed_digest
from app.embeddings.contracts import EmbeddingProfile
from app.errors import APIError
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.observability import (
    bind_verified_actor,
    close_runtime,
    current_runtime,
    emit_event,
    increment,
    operation,
    retain_runtime,
    telemetry_scope,
)
from app.vectors.models import digest, index_identity, manifest_digest
from app.vectors.qdrant import QdrantStore


class ClaimLost(Exception):
    """Another worker/generation owns the right to continue."""


class MaintenanceRepository:
    def __init__(self, database, settings):
        self.database, self.settings = database, settings
        self.lease_seconds = getattr(settings, "maintenance_lease_seconds", 120)
        self.max_attempts = getattr(settings, "maintenance_max_attempts", 3)

    @staticmethod
    def _now(session):
        return session.scalar(select(func.clock_timestamp()))

    def _event(self, session, job, event_type, details=None):
        series = session.get(DocumentSeriesRow, job.series_id)
        append_lifecycle_event(
            session,
            series,
            job.requested_by,
            job.expected_generation,
            event_type,
            maintenance_id=job.id,
            details=details,
        )

    def claim(self):
        with self.database.sessions.begin() as session:
            now = self._now(session)
            job = session.scalar(
                select(DocumentMaintenanceRow)
                .where(
                    or_(
                        (DocumentMaintenanceRow.status == "queued")
                        & (DocumentMaintenanceRow.next_at <= now),
                        (DocumentMaintenanceRow.status == "running")
                        & (DocumentMaintenanceRow.lease_expires_at <= now),
                    )
                )
                .order_by(DocumentMaintenanceRow.next_at, DocumentMaintenanceRow.id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            if job.attempts >= self.max_attempts:
                job.status, job.error_code = "failed", "maintenance_attempts_exhausted"
                job.lease_token = job.lease_expires_at = None
                job.updated_at = job.finished_at = now
                self._event(session, job, "maintenance_failed", {"error_code": job.error_code})
                return None
            job.status, job.lease_token = "running", uuid4()
            job.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
            job.attempts += 1
            job.started_at = job.started_at or now
            job.updated_at, job.error_code = now, None
            self._event(session, job, "maintenance_claimed", {"attempt": job.attempts})
            session.flush()
            return job

    def _claimed(self, session, job_id, token):
        job = session.get(DocumentMaintenanceRow, job_id, with_for_update=True)
        now = self._now(session)
        if (
            job is None
            or job.status != "running"
            or job.lease_token != token
            or job.lease_expires_at <= now
        ):
            raise ClaimLost()
        return job, now

    def heartbeat(self, job_id, token):
        with self.database.sessions.begin() as session:
            job, now = self._claimed(session, job_id, token)
            job.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
            job.updated_at = now

    def record(self, job_id, token, entry, *, manifest=None):
        with self.database.sessions.begin() as session:
            job, now = self._claimed(session, job_id, token)
            result = dict(job.result or {})
            if manifest is not None:
                if "manifest" in result and result["manifest"] != manifest:
                    raise APIError(409, "maintenance_manifest_changed", "维护目标清单已改变。")
                result["manifest"] = manifest
                result["manifest_sha256"] = digest(manifest)
            result["progress"] = [
                *result.get("progress", []),
                {
                    "attempt": job.attempts,
                    "at": now.isoformat(),
                    **entry,
                },
            ]
            job.result, job.updated_at = result, now
            self._event(session, job, "maintenance_progress", entry)

    def finish(self, job_id, token, *, restore=False):
        with self.database.sessions.begin() as session:
            job, now = self._claimed(session, job_id, token)
            series = session.get(DocumentSeriesRow, job.series_id, with_for_update=True)
            generation, deleted = lifecycle_state(session, series.id)
            if generation != job.expected_generation:
                raise ClaimLost()
            if restore:
                if not deleted:
                    raise ClaimLost()
                # Caller still holds the exclusive native mutation fence, and
                # has verified every manifest copy before removing this gate.
                AccessPolicy(self.database).require_organization(session, "admin")
                AccessPolicy(self.database).require_knowledge_base(
                    session, job.knowledge_base_id, "admin"
                )
                row = session.get(DocumentLifecycleRow, series.id, with_for_update=True)
                row.generation += 1
                row.deleted_at = row.deleted_by = None
                row.updated_at = now
                append_lifecycle_event(
                    session,
                    series,
                    job.requested_by,
                    row.generation,
                    "restored",
                    maintenance_id=job.id,
                    details={"verified_manifest_sha256": job.result["manifest_sha256"]},
                )
            job.status, job.updated_at, job.finished_at = "succeeded", now, now
            job.lease_token = job.lease_expires_at = None
            self._event(session, job, "maintenance_succeeded")

    def fail(self, job_id, token, code, *, retry=False, superseded=False):
        with self.database.sessions.begin() as session:
            job, now = self._claimed(session, job_id, token)
            if superseded:
                status = "superseded"
            elif retry and job.attempts < self.max_attempts:
                status = "queued"
                base = getattr(self.settings, "maintenance_retry_base_seconds", 2)
                cap = getattr(self.settings, "maintenance_retry_max_seconds", 60)
                job.next_at = now + timedelta(seconds=min(cap, base * 2 ** (job.attempts - 1)))
            else:
                status = "failed" if retry else "needs_review"
            job.status, job.error_code, job.updated_at = status, code, now
            job.finished_at = None if status == "queued" else now
            job.lease_token = job.lease_expires_at = None
            self._event(session, job, "maintenance_" + status, {"error_code": code})


def _corrupt():
    return APIError(
        409, "maintenance_manifest_corrupt", "维护来源或索引清单不完整，未进行外部写入。"
    )


def load_manifest(database, series_id, max_points=10000):
    """Internal PG-only validator; caller must hold a claim and authorize scope.

    This deliberately does not reuse normal read APIs: cleanup is authorized by
    the original KB writer, while deleted content's HTTP audit requires admin.
    """
    try:
        with database.sessions() as session:
            series = session.get(DocumentSeriesRow, series_id)
            revisions = list(
                session.scalars(
                    select(DocumentRevisionRow)
                    .where(DocumentRevisionRow.series_id == series_id)
                    .order_by(DocumentRevisionRow.revision_no)
                )
            )
            document_ids = {r.target_document_id for r in revisions}
            document_ids.update(r.result_document_id for r in revisions if r.result_document_id)
            targets, sources, document_bindings, revision_bindings = [], [], [], []
            for revision in revisions:
                if (
                    revision.organization_id != series.organization_id
                    or revision.knowledge_base_id != series.knowledge_base_id
                    or revision.id != revision.target_document_id
                    or revision.result_document_id not in {None, revision.target_document_id}
                ):
                    raise _corrupt()
                binding = {
                    "id": str(revision.id),
                    "revision_no": revision.revision_no,
                    "state": revision.state,
                    "target_document_id": str(revision.target_document_id),
                    "result_document_id": str(revision.result_document_id)
                    if revision.result_document_id
                    else None,
                    "source_sha256": revision.source_sha256,
                    "size_bytes": revision.size_bytes,
                    "filename": revision.filename,
                    "job_id": str(revision.job_id) if revision.job_id else None,
                }
                if revision.state == "ready":
                    job = session.get(IngestionJobRow, revision.job_id) if revision.job_id else None
                    if (
                        job is None
                        or job.status != "succeeded"
                        or job.series_id != series_id
                        or job.revision_id != revision.id
                        or job.revision_no != revision.revision_no
                        or job.organization_id != series.organization_id
                        or job.knowledge_base_id != series.knowledge_base_id
                        or job.target_document_id != revision.target_document_id
                        or job.result_document_id != revision.result_document_id
                        or job.source_sha256 != revision.source_sha256
                        or job.source_size_bytes != revision.size_bytes
                        or not all(
                            (
                                job.result_document_id,
                                job.chunk_set_id,
                                job.vector_index_id,
                                job.keyword_index_id,
                            )
                        )
                    ):
                        raise _corrupt()
                    chunk_set = session.get(ChunkSetRow, job.chunk_set_id)
                    vector = session.get(VectorIndexRow, job.vector_index_id)
                    keyword = session.get(KeywordIndexRow, job.keyword_index_id)
                    document = session.get(DocumentRow, job.result_document_id)
                    if (
                        document is None
                        or document.status != "parsed"
                        or document.object_key != job.object_key
                        or chunk_set is None
                        or chunk_set.document_id != job.result_document_id
                        or vector is None
                        or vector.chunk_set_id != chunk_set.id
                        or vector.state != "ready"
                        or keyword is None
                        or keyword.vector_index_id != vector.id
                        or keyword.state != "ready"
                    ):
                        raise _corrupt()
                    binding["artifacts"] = {
                        "chunk_set_id": str(job.chunk_set_id),
                        "vector_index_id": str(job.vector_index_id),
                        "keyword_index_id": str(job.keyword_index_id),
                    }
                revision_bindings.append(binding)
            for document_id in sorted(document_ids, key=str):
                document = session.get(DocumentRow, document_id)
                if document is None:
                    if any(
                        r.target_document_id == document_id and r.state in {"ready", "legacy_ready"}
                        for r in revisions
                    ):
                        raise _corrupt()
                    continue  # Pending/failed revisions may not have materialized.
                if (
                    document.organization_id != series.organization_id
                    or document.knowledge_base_id != series.knowledge_base_id
                ):
                    raise _corrupt()
                revision = next(r for r in revisions if r.target_document_id == document_id)
                if (
                    document.sha256 != revision.source_sha256
                    or document.size_bytes != revision.size_bytes
                    or document.filename != revision.filename
                ):
                    raise _corrupt()
                foreign = session.scalar(
                    select(DocumentRevisionRow.id)
                    .where(
                        DocumentRevisionRow.series_id != series_id,
                        or_(
                            DocumentRevisionRow.target_document_id == document_id,
                            DocumentRevisionRow.result_document_id == document_id,
                        ),
                    )
                    .limit(1)
                )
                if foreign is not None:
                    raise _corrupt()
                document_bindings.append(
                    {
                        "id": str(document.id),
                        "sha256": document.sha256,
                        "size_bytes": document.size_bytes,
                        "filename": document.filename,
                        "object_key": document.object_key,
                        "parsed_sha256": document.parsed_sha256,
                    }
                )
                sets = list(
                    session.scalars(
                        select(ChunkSetRow)
                        .where(ChunkSetRow.document_id == document_id)
                        .order_by(ChunkSetRow.id)
                    )
                )
                for version in sets:
                    snapshot = ChunkSourceSnapshot.model_validate(version.source_snapshot)
                    policy = ChunkPolicy.model_validate(version.policy)
                    parsed = decode_result(snapshot.model_dump(mode="json"))
                    if (
                        snapshot.document_id != document_id
                        or snapshot.input_sha256 != version.input_sha256
                        or parsed_digest(parsed) != version.input_sha256
                        or parsed.text != snapshot.text
                        or snapshot.original_sha256 != document.sha256
                        or fingerprint(policy.model_dump()) != version.policy_sha256
                        or chunk_set_identity(document_id, version.input_sha256, policy)
                        != version.id
                    ):
                        raise _corrupt()
                    chunks = list(
                        session.scalars(
                            select(ChunkRow)
                            .where(ChunkRow.chunk_set_id == version.id)
                            .order_by(ChunkRow.ordinal)
                        )
                    )
                    expected, _ = ChunkEngine(policy, max_points, 20_000_000, 1_000_000).build(
                        version.id, snapshot.sections, snapshot.format
                    )
                    actual = [
                        ChunkData.model_validate(c, from_attributes=True).model_dump(mode="json")
                        for c in chunks
                    ]
                    if version.chunk_count != len(chunks) or actual != [
                        c.model_dump(mode="json") for c in expected
                    ]:
                        raise _corrupt()
                    sources.append(
                        {
                            "document_id": str(document_id),
                            "chunk_set_id": str(version.id),
                            "source_snapshot": version.source_snapshot,
                            "policy": version.policy,
                            "chunks": actual,
                        }
                    )
                    for row in session.scalars(
                        select(VectorIndexRow)
                        .where(VectorIndexRow.chunk_set_id == version.id)
                        .order_by(VectorIndexRow.id)
                    ):
                        profile = EmbeddingProfile.model_validate(row.profile)
                        points = list(
                            session.scalars(
                                select(VectorPointRow)
                                .where(VectorPointRow.index_id == row.id)
                                .order_by(VectorPointRow.ordinal)
                            )
                        )
                        canonical = [
                            {
                                "chunk_id": str(p.chunk_id),
                                "text_sha256": p.text_sha256,
                                "vector": p.vector,
                            }
                            for p in points
                        ]
                        if (
                            row.profile_sha256 != profile.fingerprint
                            or row.point_count != len(points)
                            or len(points) != len(chunks)
                            or not 0 < len(points) <= max_points
                            or row.manifest_sha256
                            != manifest_digest(document_id, version.id, profile, canonical)
                            or row.id
                            != index_identity(version.id, profile.fingerprint, row.manifest_sha256)
                        ):
                            raise _corrupt()
                        scope = {
                            "index_id": str(row.id),
                            "document_id": str(document_id),
                            "chunk_set_id": str(version.id),
                            "profile_sha256": row.profile_sha256,
                        }
                        native = []
                        for ordinal, (point, chunk) in enumerate(
                            zip(points, chunks, strict=True), 1
                        ):
                            if (
                                point.id != uuid5(row.id, str(chunk.id))
                                or point.chunk_id != chunk.id
                                or point.ordinal != ordinal
                                or point.text_sha256 != chunk.sha256
                                or not isinstance(point.vector, list)
                                or len(point.vector) != profile.dimensions
                                or any(
                                    type(v) not in (int, float) or not math.isfinite(v)
                                    for v in point.vector
                                )
                                or not math.isclose(
                                    math.hypot(*point.vector), 1, rel_tol=1e-5, abs_tol=1e-6
                                )
                            ):
                                raise _corrupt()
                            native.append(
                                {
                                    "id": str(point.id),
                                    "vector": point.vector,
                                    "payload": {
                                        **scope,
                                        "chunk_id": str(chunk.id),
                                        "text_sha256": chunk.sha256,
                                        "vector_sha256": digest(point.vector),
                                        "schema": "cosine-f32-v1",
                                    },
                                }
                            )
                        targets.append(
                            {
                                "backend": "vector",
                                "name": row.collection,
                                "scope": scope,
                                "dimensions": profile.dimensions,
                                "items": native,
                            }
                        )
                        documents = [
                            {
                                "index_id": str(row.id),
                                "document_id": str(document_id),
                                "chunk_set_id": str(version.id),
                                "chunk_id": str(c.id),
                                "point_id": str(uuid5(row.id, str(c.id))),
                                "text_sha256": c.sha256,
                                "text": c.text,
                                "identifiers": c.text,
                                "schema_sha256": SCHEMA_SHA,
                            }
                            for c in chunks
                        ]
                        manifest = fingerprint(documents)
                        stable = "keyword:" + SCHEMA_SHA + ":" + manifest
                        for keyword in session.scalars(
                            select(KeywordIndexRow)
                            .where(KeywordIndexRow.vector_index_id == row.id)
                            .order_by(KeywordIndexRow.id)
                        ):
                            if (
                                keyword.schema_sha256 != SCHEMA_SHA
                                or keyword.manifest_sha256 != manifest
                                or keyword.point_count != len(documents)
                                or keyword.id
                                not in {
                                    uuid5(row.id, stable),
                                    uuid5(row.id, stable + ":index:" + keyword.index_name),
                                }
                            ):
                                raise _corrupt()
                            targets.append(
                                {
                                    "backend": "keyword",
                                    "name": keyword.index_name,
                                    "scope": {
                                        **{
                                            k: scope[k]
                                            for k in ("index_id", "document_id", "chunk_set_id")
                                        },
                                        "schema_sha256": SCHEMA_SHA,
                                    },
                                    "items": documents,
                                }
                            )
            return {
                "series_id": str(series_id),
                "revisions": revision_bindings,
                "documents": document_bindings,
                "sources": sources,
                "targets": targets,
            }
    except (ValidationError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise _corrupt() from exc


def compare_target(target, actual, *, deleted=False):
    """Compare identity, complete payload and vector values, not merely counts."""
    vector = target["backend"] == "vector"
    key = "id" if vector else "point_id"
    expected = {} if deleted else {item[key]: item for item in target["items"]}
    found = {}
    for raw in actual:
        identity = str(raw["id"] if vector else raw["_id"])
        if identity in found:
            raise APIError(409, "maintenance_native_duplicate", "原生副本含重复标识。")
        found[identity] = raw if vector else raw["_source"]
    wrong = []
    for identity in expected.keys() & found.keys():
        want, got = expected[identity], found[identity]
        valid = got == want
        if vector:
            values = got.get("vector")
            valid = (
                got.get("payload") == want["payload"]
                and isinstance(values, list)
                and len(values) == len(want["vector"])
                and all(
                    type(v) in (int, float)
                    and math.isfinite(v)
                    and math.isclose(v, w, rel_tol=1e-5, abs_tol=1e-6)
                    for v, w in zip(values, want["vector"], strict=True)
                )
            )
        if not valid:
            wrong.append(identity)
    return {
        "missing": sorted(expected.keys() - found.keys()),
        "extra": sorted(found.keys() - expected.keys()),
        "wrong": sorted(wrong),
        "expected_count": len(expected),
        "actual_count": len(found),
    }


class MaintenanceWorker:
    def __init__(self, database, settings, vector_store=None, keyword_store=None):
        self.database, self.settings = database, settings
        self.repository = MaintenanceRepository(database, settings)
        self.vector_store, self.keyword_store = vector_store, keyword_store
        self.scan_limit = getattr(settings, "maintenance_scan_max_points", 10000)
        self.batch_size = min(getattr(settings, "vector_batch_size", 64), 64)

    def _authorize(self, job):
        with self.database.sessions() as session:
            policy = AccessPolicy(self.database)
            policy.require_organization(session, "read" if job.kind == "cleanup" else "admin")
            policy.require_knowledge_base(
                session, job.knowledge_base_id, "write" if job.kind == "cleanup" else "admin"
            )
            series = session.get(DocumentSeriesRow, job.series_id)
            if (
                series is None
                or series.organization_id != job.organization_id
                or series.knowledge_base_id != job.knowledge_base_id
            ):
                raise ClaimLost()
            generation, deleted = lifecycle_state(session, job.series_id)
            if generation != job.expected_generation:
                raise ClaimLost()
            if (job.kind in {"cleanup", "restore"} and not deleted) or (
                job.kind == "repair" and deleted
            ):
                raise ClaimLost()
            return deleted

    def _guard(self, job, manifest=None):
        self.repository.heartbeat(job.id, job.lease_token)
        self._authorize(job)
        if (
            manifest is not None
            and load_manifest(self.database, job.series_id, self.scan_limit) != manifest
        ):
            raise APIError(409, "maintenance_manifest_changed", "维护期间权威来源清单发生变化。")

    def _store(self, job, target, manifest=None):
        store = self.vector_store if target["backend"] == "vector" else self.keyword_store
        if store is None:
            raise APIError(503, "maintenance_backend_unavailable", "维护所需原生存储尚未配置。")
        store = copy(store if target["backend"] == "vector" else store.for_index(target["name"]))
        method = "_request" if target["backend"] == "vector" else "request"
        request = getattr(store, method)

        def fenced_request(*args, **kwargs):
            # A high-level ensure/scan can issue several requests. Recheck the
            # durable token, generation, actor grants and source before each.
            self._guard(job, manifest)
            return request(*args, **kwargs)

        setattr(store, method, fenced_request)
        return store

    def _scan(self, job, target, manifest=None):
        self._guard(job)
        store = self._store(job, target, manifest)
        return (
            store.scan(target["name"], target["scope"], self.scan_limit)
            if target["backend"] == "vector"
            else store.scan_scope(target["scope"], self.scan_limit)
        )

    def _collisions(self, job, target, manifest=None):
        store = self._store(job, target, manifest)
        vector = target["backend"] == "vector"
        ids = [item["id" if vector else "point_id"] for item in target["items"]]
        for offset in range(0, len(ids), self.batch_size):
            self._guard(job)
            batch = ids[offset : offset + self.batch_size]
            points = store.retrieve(target["name"], batch) if vector else store.retrieve(batch)
            for point in points:
                payload = point.get("payload" if vector else "_source", {})
                if any(payload.get(k) != v for k, v in target["scope"].items()):
                    raise APIError(
                        409, "maintenance_ownership_conflict", "预期标识被范围外副本占用，未覆盖。"
                    )

    def _envelope_count(self, job, target, manifest):
        store = self._store(job, target, manifest)
        scope = {"index_id": target["scope"]["index_id"]}
        return (
            store.count_scope(target["name"], scope)
            if target["backend"] == "vector"
            else store.count_scope(scope)
        )

    def _owned_extras(self, target, report):
        # Unknown native IDs may be removed only if no PG manifest owns them.
        candidates = []
        for identity in report["extra"]:
            try:
                candidates.append(UUID(identity))
            except ValueError:
                pass
        with self.database.sessions() as session:
            known = set(
                map(
                    str,
                    session.scalars(
                        select(VectorPointRow.id).where(VectorPointRow.id.in_(candidates))
                    ),
                )
            )
        vector = target["backend"] == "vector"
        expected_ids = {item["id" if vector else "point_id"] for item in target["items"]}
        if (set(report["extra"]) - expected_ids) & known:
            raise APIError(409, "maintenance_ownership_conflict", "额外副本标识属于其他权威清单。")

    def _apply(self, job, target, report, manifest, deleted):
        store = self._store(job, target, manifest)
        vector = target["backend"] == "vector"
        for offset in range(0, len(report["extra"]), self.batch_size):
            self._guard(job, manifest)
            ids = report["extra"][offset : offset + self.batch_size]
            if vector:
                store.delete_scope(target["name"], target["scope"], ids=ids)
            else:
                store.delete_scope(target["scope"], ids=ids)
            self.repository.record(
                job.id,
                job.lease_token,
                {
                    "phase": "deleted_batch",
                    "backend": target["backend"],
                    "name": target["name"],
                    "scope": target["scope"],
                    "ids": ids,
                },
            )
        if deleted:
            return
        needed = set(report["missing"] + report["wrong"])
        items = [item for item in target["items"] if item["id" if vector else "point_id"] in needed]
        if items:
            self._guard(job, manifest)
            if vector:
                store.ensure_collection(target["name"], target["dimensions"])
            else:
                store.ensure_index(create=True)
        for offset in range(0, len(items), self.batch_size):
            self._guard(job, manifest)
            batch = items[offset : offset + self.batch_size]
            if vector:
                store.upsert(target["name"], batch)
            else:
                store.upsert(batch)
            self.repository.record(
                job.id,
                job.lease_token,
                {
                    "phase": "upserted_batch",
                    "backend": target["backend"],
                    "name": target["name"],
                    "scope": target["scope"],
                    "ids": [item["id" if vector else "point_id"] for item in batch],
                },
            )

    def execute(self, job):
        scope = AccessContext(job.requested_by, job.organization_id, job.knowledge_base_id)
        with (
            access_scope(scope),
            ExitStack() as telemetry,
            mutation_guard(
                self.database, series_id=job.series_id, allow_deleted=True, exclusive=True
            ),
        ):
            deleted = self._authorize(job) and job.kind != "restore"
            # Durable requested_by is pseudonymized only after fresh grant checks.
            telemetry.enter_context(bind_verified_actor(scope))
            manifest = load_manifest(self.database, job.series_id, self.scan_limit)
            self.repository.record(
                job.id, job.lease_token, {"phase": "manifest_validated"}, manifest=manifest
            )
            reports = []
            # Preflight every source and collision before *any* external write.
            for target in manifest["targets"]:
                actual = self._scan(job, target, manifest)
                report = compare_target(target, actual, deleted=deleted)
                report["envelope_count"] = self._envelope_count(job, target, manifest)
                report["ownership_conflict"] = report["envelope_count"] != len(actual)
                emit_event(
                    "maintenance_completed",
                    backend=target["backend"],
                    count_items=report["actual_count"],
                )
                self.repository.record(
                    job.id,
                    job.lease_token,
                    {
                        "phase": "target_checked",
                        "backend": target["backend"],
                        "name": target["name"],
                        "scope": target["scope"],
                        "report": report,
                    },
                )
                if report["ownership_conflict"]:
                    raise APIError(
                        409, "maintenance_ownership_conflict", "索引包含范围外副本，未自动删除。"
                    )
                self._collisions(job, target, manifest)
                self._owned_extras(target, report)
                reports.append(report)
            self.repository.record(
                job.id,
                job.lease_token,
                {"phase": "checked", "reports": reports, "desired_deleted": deleted},
            )
            if job.kind != "check":
                for target, report in zip(manifest["targets"], reports, strict=True):
                    self._apply(job, target, report, manifest, deleted)
                final = []
                for target in manifest["targets"]:
                    report = compare_target(
                        target, self._scan(job, target, manifest), deleted=deleted
                    )
                    report["envelope_count"] = self._envelope_count(job, target, manifest)
                    report["ownership_conflict"] = (
                        report["envelope_count"] != report["actual_count"]
                    )
                    final.append(report)
                self.repository.record(
                    job.id, job.lease_token, {"phase": "verified", "reports": final}
                )
                if any(r["ownership_conflict"] for r in final):
                    raise APIError(
                        409, "maintenance_ownership_conflict", "读回发现范围外副本，未恢复可见性。"
                    )
                if any(r["missing"] or r["extra"] or r["wrong"] for r in final):
                    raise APIError(
                        503, "maintenance_verification_failed", "原生副本读回校验尚未通过。"
                    )
            self._guard(job, manifest)
            self.repository.finish(job.id, job.lease_token, restore=job.kind == "restore")

    def run_once(self):
        job = self.repository.claim()
        if job is None:
            return False
        parent, links = None, ()
        runtime = current_runtime()
        if runtime is not None and runtime.enabled:
            from app.observability.propagation import load_maintenance_context

            try:
                durable = load_maintenance_context(self.database, job.id)
                parent, links = durable.parent, durable.links
            except Exception:
                emit_event("runtime_notice", error_category="database", outcome="unavailable")
        with (
            telemetry_scope(runtime, job.id, parent, links, root=True),
            operation("maintenance.execute", job_id=job.id, maintenance_kind=job.kind) as span,
        ):
            outcome = self._run_claimed(job)
            span.set_outcome(outcome)
            increment("maintenance_runs", outcome=outcome, maintenance_kind=job.kind)
            emit_event("maintenance_completed", job_id=job.id, outcome=outcome)
        return True

    def _run_claimed(self, job):
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(max(1, self.repository.lease_seconds / 3)):
                try:
                    self.repository.heartbeat(job.id, job.lease_token)
                except Exception:
                    emit_event(
                        "runtime_notice", operation="maintenance.execute", outcome="cancelled"
                    )
                    return

        context = copy_context()
        thread = threading.Thread(
            target=lambda: context.run(heartbeat), name="maintenance-lease", daemon=True
        )
        thread.start()
        outcome = "failed"
        try:
            self.execute(job)
            outcome = "succeeded"
        except ClaimLost:
            outcome = "cancelled"
            try:
                self.repository.fail(
                    job.id, job.lease_token, "maintenance_superseded", superseded=True
                )
            except ClaimLost:
                pass
        except APIError as exc:
            outcome = "failed" if exc.status_code >= 500 else "needs_review"
            try:
                self.repository.fail(
                    job.id, job.lease_token, exc.code, retry=exc.status_code >= 500
                )
            except ClaimLost:
                pass
        except Exception:
            # Safe code only; exceptions may contain credentials or document text.
            try:
                self.repository.fail(
                    job.id, job.lease_token, "maintenance_internal_error", retry=True
                )
            except Exception:
                logging.getLogger(__name__).error("maintenance_result_unconfirmed")
        finally:
            stop.set()
            # Do not shut down providers while a copied telemetry context is live.
            thread.join()
        return outcome


def main():
    from app.config import Settings

    settings = Settings()
    if not getattr(settings, "maintenance_enabled", False) or settings.database_url is None:
        raise RuntimeError("maintenance_disabled")
    runtime = retain_runtime(settings, "docmind-maintenance-worker")
    try:
        _run_worker(settings, runtime)
    finally:
        close_runtime(settings, "docmind-maintenance-worker")


def _run_worker(settings, runtime):
    database = vector = keyword = None
    try:
        database = Database(settings.database_url.get_secret_value())
        vector = (
            QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value())
            if settings.qdrant_api_key
            else None
        )
        keyword = OpenSearchStore(settings) if settings.opensearch_password else None
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        worker = MaintenanceWorker(database, settings, vector, keyword)
        while not stop.is_set():
            try:
                with telemetry_scope(runtime, root=True):
                    worked = worker.run_once()
            except Exception:
                logging.getLogger(__name__).error("maintenance_poll_failed")
                worked = False
            if not worked:
                stop.wait(getattr(settings, "maintenance_poll_seconds", 2))
    finally:
        for resource in (vector, keyword, database):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logging.getLogger(__name__).error("maintenance_cleanup_failed")


if __name__ == "__main__":
    main()
