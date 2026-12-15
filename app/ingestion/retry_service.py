"""HTTP recovery orchestration; source proofs are generated only on the server."""

from uuid import UUID

from app.errors import APIError
from app.ingestion.idempotency import request_fingerprint
from app.ingestion.recovery import RecoveryService
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionResult


class RetryService:
    def __init__(self, database, objects, settings):
        self.repository = JobRepository(database, settings)
        self.recovery = RecoveryService(database, settings, objects)

    def assess(self, job_id: UUID):
        return self.recovery.assess(job_id)

    def retry(
        self, job_id: UUID, expected_attempt_no: int, idempotency_key_hash: str
    ) -> SubmissionResult:
        parameters = {
            "idempotency_key_hash": idempotency_key_hash,
            "request_sha256": request_fingerprint(
                {
                    "job_id": str(job_id),
                    "expected_attempt_no": expected_attempt_no,
                }
            ),
        }
        try:
            # The transaction checks idempotency first, so replay succeeds even when
            # the source is temporarily unavailable or the attempt already progressed.
            admission = self.repository.retry_admission(job_id, expected_attempt_no, **parameters)
        except APIError as exc:
            if exc.code != "ingestion_source_verification_required":
                raise
            proof = self.recovery.probe_source(job_id)
            admission = self.repository.retry_admission(
                job_id, expected_attempt_no, source_proof=proof, **parameters
            )
        return SubmissionResult(admission.job, not admission.created, admission.attempt_no)
