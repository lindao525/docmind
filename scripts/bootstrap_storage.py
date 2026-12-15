"""Wait for the configured local S3 service and create only the configured bucket."""

import time

from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings
from app.object_store import S3ObjectStore

settings = Settings()
if not settings.storage_enabled:
    raise SystemExit("Storage is disabled; initialize local environment first.")
objects = S3ObjectStore(settings)
try:
    deadline = time.monotonic() + 45
    while True:
        try:
            objects.client.list_buckets()
            break
        except (BotoCoreError, ClientError):
            if time.monotonic() >= deadline:
                raise SystemExit(
                    "Object storage is not ready; check local service health."
                ) from None
            time.sleep(1)
    try:
        objects.client.head_bucket(Bucket=settings.s3_bucket)
    except ClientError as exc:
        if str(exc.response["Error"]["Code"]) not in {"404", "NoSuchBucket", "NotFound"}:
            raise SystemExit(
                "Bucket check failed; verify credentials and service health."
            ) from None
        objects.client.create_bucket(Bucket=settings.s3_bucket)
    print("Configured S3 bucket is ready; credentials not displayed.")
finally:
    objects.close()
