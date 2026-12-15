"""S3 adapter. Object names are generated internally; downloads verify original bytes."""

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings


class ObjectStoreError(Exception):
    def __init__(self, missing: bool = False, *, precondition_failed: bool = False) -> None:
        super().__init__("Object storage operation failed")
        self.missing = missing
        self.precondition_failed = precondition_failed


class S3ObjectStore:
    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key.get_secret_value(),
            aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                connect_timeout=3,
                read_timeout=10,
                retries={"mode": "standard", "total_max_attempts": 2},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def _error(self, exc: Exception) -> ObjectStoreError:
        missing = isinstance(exc, ClientError) and str(exc.response["Error"]["Code"]) in {
            "404",
            "NoSuchKey",
            "NoSuchBucket",
            "NotFound",
        }
        precondition_failed = isinstance(exc, ClientError) and (
            str(exc.response["Error"]["Code"]) in {"412", "PreconditionFailed"}
            or exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 412
        )
        return ObjectStoreError(missing=missing, precondition_failed=precondition_failed)

    def check(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except (BotoCoreError, ClientError) as exc:
            raise self._error(exc) from exc

    def put(self, key: str, content: bytes, digest: str) -> None:
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=content,
                ContentType="application/octet-stream",
                Metadata={"sha256": digest},
            )
        except (BotoCoreError, ClientError) as exc:
            raise self._error(exc) from exc

    def put_if_absent(self, key: str, content: bytes, digest: str) -> None:
        """One immutable create. An ambiguous result must be resolved by byte readback."""
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=content,
                ContentType="application/octet-stream",
                Metadata={"sha256": digest},
                IfNoneMatch="*",
            )
        except (BotoCoreError, ClientError) as exc:
            raise self._error(exc) from exc

    def read(self, key: str, size: int) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            try:
                return response["Body"].read(size + 1)
            finally:
                response["Body"].close()
        except (BotoCoreError, ClientError) as exc:
            raise self._error(exc) from exc

    def close(self) -> None:
        self.client.close()
