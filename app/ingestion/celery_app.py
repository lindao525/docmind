"""Pure Celery configuration: constructing an app opens no network connections."""

import ssl

from celery import Celery
from celery.exceptions import ImproperlyConfigured
from kombu import Exchange, Queue

from app.config import Settings

INGESTION_QUEUE = "docmind_ingestion"
INGESTION_TASK = "docmind.ingestion.run"


class _ConfiguredCelery(Celery):
    """Allow safe module import while failing closed at the first broker operation."""

    def _connection(self, *args, **kwargs):
        if not self.conf.broker_url or self.conf.broker_url == "disabled://":
            raise ImproperlyConfigured("Ingestion requires a configured Redis broker")
        return super()._connection(*args, **kwargs)


def create_celery(settings: Settings) -> Celery:
    broker = settings.redis_url.get_secret_value() if settings.redis_url else "disabled://"
    app = _ConfiguredCelery("docmind_ingestion", broker=broker, fixups=[])
    app.conf.update(
        task_protocol=2,
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        result_backend=None,
        task_ignore_result=True,
        task_store_errors_even_if_ignored=False,
        task_acks_late=True,
        task_acks_on_failure_or_timeout=True,
        task_reject_on_worker_lost=True,
        task_publish_retry=False,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        broker_connection_timeout=settings.ingestion_redis_connect_timeout_seconds,
        broker_use_ssl=(
            {"ssl_cert_reqs": ssl.CERT_REQUIRED, "ssl_check_hostname": True}
            if broker.startswith("rediss://")
            else None
        ),
        broker_transport_options={
            "global_keyprefix": "docmind18:",
            "visibility_timeout": settings.ingestion_visibility_timeout_seconds,
            "socket_connect_timeout": settings.ingestion_redis_connect_timeout_seconds,
            "socket_timeout": settings.ingestion_redis_socket_timeout_seconds,
            "retry_on_timeout": False,
            # Kombu's lazy default channel must not add publication retries.
            # Worker startup reconnects are configured separately by Celery.
            "max_retries": 0,
        },
        visibility_timeout=settings.ingestion_visibility_timeout_seconds,
        worker_enable_remote_control=False,
        worker_send_task_events=False,
        task_send_sent_event=False,
        task_soft_time_limit=settings.ingestion_task_soft_time_limit_seconds,
        task_time_limit=settings.ingestion_task_time_limit_seconds,
        task_default_queue=INGESTION_QUEUE,
        task_default_exchange=INGESTION_QUEUE,
        task_default_routing_key=INGESTION_QUEUE,
        task_queues=(Queue(INGESTION_QUEUE, Exchange(INGESTION_QUEUE), INGESTION_QUEUE),),
        task_routes={INGESTION_TASK: {"queue": INGESTION_QUEUE}},
        task_create_missing_queues=False,
        enable_utc=True,
        timezone="UTC",
    )
    return app
