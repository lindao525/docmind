"""HTTP-safe Redis publisher; PostgreSQL outbox owns all publication retries."""

import ssl
from uuid import UUID

from celery import Celery
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.config import Settings
from app.errors import APIError
from app.ingestion.celery_app import INGESTION_QUEUE, INGESTION_TASK, create_celery


def broker_unavailable() -> APIError:
    return APIError(503, "ingestion_broker_unavailable", "入库任务消息服务暂不可用。")


class BrokerPublisher:
    def __init__(self, settings: Settings, celery: Celery | None = None) -> None:
        self.settings = settings
        self._celery = celery
        self._owns_celery = celery is None
        self._redis: Redis | None = None

    def _url(self) -> str:
        if self.settings.redis_url is None:
            raise broker_unavailable()
        return self.settings.redis_url.get_secret_value()

    def publish(self, job_id: UUID, attempt_no: int = 1) -> None:
        if not isinstance(job_id, UUID):
            raise ValueError("Expected an ingestion job UUID")
        if type(attempt_no) is not int or not 1 <= attempt_no <= 2_147_483_647:
            raise ValueError("invalid_ingestion_attempt_no")
        try:
            self._url()
            if self._celery is None:
                self._celery = create_celery(self.settings)
            self._celery.send_task(
                INGESTION_TASK,
                args=[str(job_id), attempt_no],
                kwargs={},
                task_id=f"{job_id}:a{attempt_no}",
                queue=INGESTION_QUEUE,
                serializer="json",
                retry=False,
                ignore_result=True,
            )
        except Exception:
            # Never return a broker exception: Redis/Kombu messages can contain DSNs.
            raise broker_unavailable() from None

    def check(self) -> None:
        try:
            if self._redis is None:
                url = self._url()
                tls = (
                    {"ssl_cert_reqs": ssl.CERT_REQUIRED, "ssl_check_hostname": True}
                    if url.startswith("rediss://")
                    else {}
                )
                self._redis = Redis.from_url(
                    url,
                    socket_connect_timeout=self.settings.ingestion_redis_connect_timeout_seconds,
                    socket_timeout=self.settings.ingestion_redis_socket_timeout_seconds,
                    retry_on_timeout=False,
                    retry=Retry(NoBackoff(), 0),
                    **tls,
                )
            if self._redis.ping() is not True:
                raise broker_unavailable()
        except Exception:
            raise broker_unavailable() from None

    def close(self) -> None:
        try:
            if self._redis is not None:
                self._redis.close()
        finally:
            self._redis = None
            if self._owns_celery and self._celery is not None:
                self._celery.close()
                self._celery = None
