"""No model calls: broker, child lifecycle and outbox failure contracts."""

import importlib
import ssl
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from celery.exceptions import ImproperlyConfigured

from app.config import Settings
from app.errors import APIError
from app.ingestion.celery_app import INGESTION_QUEUE, INGESTION_TASK, create_celery
from app.ingestion.dispatcher import DispatchResult, run_once
from app.ingestion.models import OutboxDispatch
from app.ingestion.transport import BrokerPublisher


def broker_settings():
    return Settings(_env_file=None, redis_url="redis://docmind_broker:private@127.0.0.1:16379/0")


def test_factory_is_json_only_late_ack_with_no_result_backend():
    app = create_celery(broker_settings())
    try:
        assert app.conf.task_serializer == "json"
        assert app.conf.task_protocol == 2
        assert app.conf.accept_content == ["json"]
        assert app.conf.result_backend is None
        assert app.conf.task_ignore_result is True
        assert app.conf.task_store_errors_even_if_ignored is False
        assert app.conf.task_acks_late is True
        assert app.conf.task_acks_on_failure_or_timeout is True
        assert app.conf.task_reject_on_worker_lost is True
        assert app.conf.worker_prefetch_multiplier == 1
        assert app.conf.broker_connection_retry_on_startup is True
        assert app.conf.worker_enable_remote_control is False
        assert app.conf.worker_send_task_events is False
        assert app.conf.task_send_sent_event is False
        assert app.conf.task_publish_retry is False
        assert app.conf.task_time_limit == 1800
        assert app.conf.task_soft_time_limit == 1740
        assert app.conf.broker_transport_options["visibility_timeout"] == 3600
        assert app.conf.broker_transport_options["global_keyprefix"] == "docmind18:"
        assert app.conf.broker_transport_options["socket_connect_timeout"] == 3
        assert app.conf.broker_transport_options["socket_timeout"] == 5
        assert app.conf.task_create_missing_queues is False
        assert [queue.name for queue in app.conf.task_queues] == [INGESTION_QUEUE]
        assert app.conf.enable_utc is True
    finally:
        app.close()


def test_missing_broker_imports_safely_but_cannot_fall_back_to_amqp():
    app = create_celery(Settings(_env_file=None, redis_url=None))
    try:
        with pytest.raises(ImproperlyConfigured, match="configured Redis broker"):
            app.connection_for_write()
        with pytest.raises(ImproperlyConfigured, match="configured Redis broker"):
            app.connection_for_read()
    finally:
        app.close()


def test_remote_tls_always_checks_certificate_and_hostname(monkeypatch):
    settings = Settings(_env_file=None, redis_url="rediss://broker:private@example.test:6379/0")
    app = create_celery(settings)
    try:
        assert app.conf.broker_use_ssl == {
            "ssl_cert_reqs": ssl.CERT_REQUIRED,
            "ssl_check_hostname": True,
        }
    finally:
        app.close()
    redis = Mock()
    redis.ping.return_value = True
    factory = Mock(return_value=redis)
    monkeypatch.setattr("app.ingestion.transport.Redis.from_url", factory)
    publisher = BrokerPublisher(settings)
    publisher.check()
    assert factory.call_args.kwargs["ssl_cert_reqs"] == ssl.CERT_REQUIRED
    assert factory.call_args.kwargs["ssl_check_hostname"] is True
    publisher.close()


def test_publish_contains_job_id_and_generation_and_disables_hidden_retries():
    celery = Mock()
    publisher = BrokerPublisher(broker_settings(), celery=celery)
    job_id = uuid4()
    publisher.publish(job_id)
    celery.send_task.assert_called_once_with(
        INGESTION_TASK,
        args=[str(job_id), 1],
        kwargs={},
        task_id=f"{job_id}:a1",
        queue=INGESTION_QUEUE,
        serializer="json",
        retry=False,
        ignore_result=True,
    )
    publisher.close()
    celery.close.assert_not_called()
    with pytest.raises(ValueError, match="UUID"):
        publisher.publish(str(job_id))


def test_publish_redacts_broker_exception_and_missing_url():
    celery = Mock()
    celery.send_task.side_effect = RuntimeError("redis://user:topsecret@example/0")
    for settings in (broker_settings(), Settings(_env_file=None, redis_url=None)):
        with pytest.raises(APIError) as caught:
            BrokerPublisher(settings, celery=celery).publish(uuid4())
        assert caught.value.status_code == 503
        assert caught.value.code == "ingestion_broker_unavailable"
        assert "topsecret" not in str(caught.value)
        assert caught.value.__suppress_context__ is True


@pytest.mark.parametrize("attempt_no", [1, 2, 2_147_483_647])
def test_publish_generation_is_explicit_and_task_id_is_stable(attempt_no):
    celery = Mock()
    publisher = BrokerPublisher(broker_settings(), celery=celery)
    job_id = uuid4()
    publisher.publish(job_id, attempt_no=attempt_no)
    options = celery.send_task.call_args.kwargs
    assert options["args"] == [str(job_id), attempt_no]
    assert options["task_id"] == f"{job_id}:a{attempt_no}"
    assert options["kwargs"] == {}


@pytest.mark.parametrize("attempt_no", [True, False, 0, -1, 2_147_483_648, 1.0, "1", None])
def test_publisher_rejects_invalid_generation_without_broker_io(attempt_no):
    celery = Mock()
    publisher = BrokerPublisher(broker_settings(), celery=celery)
    with pytest.raises(ValueError, match="^invalid_ingestion_attempt_no$"):
        publisher.publish(uuid4(), attempt_no=attempt_no)
    celery.send_task.assert_not_called()


def test_ping_has_bounded_timeouts_no_retries_and_closes_own_client(monkeypatch):
    redis = Mock()
    redis.ping.return_value = True
    factory = Mock(return_value=redis)
    monkeypatch.setattr("app.ingestion.transport.Redis.from_url", factory)
    publisher = BrokerPublisher(broker_settings())
    publisher.check()
    publisher.check()
    factory.assert_called_once()
    options = factory.call_args.kwargs
    assert options["socket_connect_timeout"] == 3
    assert options["socket_timeout"] == 5
    assert options["retry_on_timeout"] is False
    assert options["retry"].get_retries() == 0
    publisher.close()
    redis.close.assert_called_once()


@pytest.mark.parametrize("result", [False, RuntimeError("private-DSN")])
def test_ping_errors_are_safe_503(monkeypatch, result):
    redis = Mock()
    if isinstance(result, Exception):
        redis.ping.side_effect = result
    else:
        redis.ping.return_value = result
    monkeypatch.setattr("app.ingestion.transport.Redis.from_url", Mock(return_value=redis))
    publisher = BrokerPublisher(broker_settings())
    with pytest.raises(APIError) as caught:
        publisher.check()
    assert caught.value.status_code == 503
    assert caught.value.code == "ingestion_broker_unavailable"
    assert "private-DSN" not in str(caught.value)
    publisher.close()


def test_publisher_closes_only_lazily_created_app(monkeypatch):
    celery = Mock()
    factory = Mock(return_value=celery)
    monkeypatch.setattr("app.ingestion.transport.create_celery", factory)
    publisher = BrokerPublisher(broker_settings())
    factory.assert_not_called()
    publisher.publish(uuid4())
    publisher.close()
    publisher.close()
    celery.close.assert_called_once()


def test_dispatch_ack_loss_retains_outbox_retry_and_continues_other_rows():
    first, second, third = [OutboxDispatch(uuid4(), uuid4()) for _ in range(3)]
    repository = Mock()
    repository.reserve_dispatch.return_value = [first, second, third]
    repository.dispatch_succeeded.side_effect = [RuntimeError("private-db-url"), None]
    publisher = Mock()
    publisher.publish.side_effect = [None, RuntimeError("private-broker-url"), None]
    result = run_once(repository, publisher)
    assert result == DispatchResult(reserved=3, published=2, failed=1, acknowledgement_failed=1)
    assert publisher.publish.call_count == 3
    repository.dispatch_failed.assert_called_once_with(
        second.job_id,
        second.lease_token,
        "ingestion_broker_unavailable",
        expected_attempt_no=1,
    )
    assert repository.dispatch_succeeded.call_args_list[0].args == (
        first.job_id,
        first.lease_token,
    )
    assert repository.dispatch_succeeded.call_args_list[1].args == (
        third.job_id,
        third.lease_token,
    )
    assert all(
        call.kwargs == {"expected_attempt_no": 1}
        for call in repository.dispatch_succeeded.call_args_list
    )


def test_dispatch_broker_and_failure_ack_loss_cannot_drop_later_jobs():
    repository, publisher = Mock(), Mock()
    repository.reserve_dispatch.return_value = [OutboxDispatch(uuid4(), uuid4()) for _ in range(2)]
    publisher.publish.side_effect = RuntimeError("private-broker")
    repository.dispatch_failed.side_effect = RuntimeError("private-db")
    assert run_once(repository, publisher) == DispatchResult(2, 0, 2, 2)
    assert publisher.publish.call_count == 2


def test_dispatch_database_down_does_not_publish_unreserved_work():
    repository, publisher = Mock(), Mock()
    repository.reserve_dispatch.side_effect = RuntimeError("database unavailable")
    with pytest.raises(RuntimeError):
        run_once(repository, publisher)
    publisher.publish.assert_not_called()


def test_dispatch_shutdown_finishes_in_flight_and_leaves_other_leases_durable():
    stop = threading.Event()
    repository, publisher = Mock(), Mock()
    repository.reserve_dispatch.return_value = [OutboxDispatch(uuid4(), uuid4()) for _ in range(2)]
    publisher.publish.side_effect = lambda _, **kwargs: stop.set()
    assert run_once(repository, publisher, stop=stop) == DispatchResult(2, 1, 0, 0)
    publisher.publish.assert_called_once()
    repository.dispatch_succeeded.assert_called_once()
    repository.dispatch_failed.assert_not_called()


def task_doubles(monkeypatch):
    # This is the actual registered task, with external services replaced at their
    # child-invocation boundaries. Eager Celery is not used as a Redis substitute.
    tasks = importlib.import_module("app.ingestion.tasks")
    settings = SimpleNamespace(
        ingestion_enabled=True,
        database_url=SimpleNamespace(get_secret_value=lambda: "postgresql+psycopg://private"),
    )
    database = Mock()
    database_factory = Mock(return_value=database)
    pipeline = Mock()
    pipeline_factory = Mock(return_value=pipeline)
    module = ModuleType("app.ingestion.pipeline")
    module.IngestionPipeline = pipeline_factory
    monkeypatch.setitem(sys.modules, "app.ingestion.pipeline", module)
    monkeypatch.setattr(tasks, "Settings", Mock(return_value=settings))
    monkeypatch.setattr(tasks, "Database", database_factory)
    repository = Mock()
    repository_factory = Mock(return_value=repository)
    monkeypatch.setattr("app.ingestion.repository.JobRepository", repository_factory)
    return tasks, settings, database, database_factory, pipeline, pipeline_factory, repository


def test_worker_task_has_no_global_database_and_creates_unbound_child_database(monkeypatch):
    (
        tasks,
        settings,
        database,
        database_factory,
        pipeline,
        pipeline_factory,
        repository,
    ) = task_doubles(monkeypatch)
    job_id = uuid4()
    database_factory.assert_not_called()
    tasks.run_ingestion.run(str(job_id), 2)
    database_factory.assert_called_once_with("postgresql+psycopg://private")
    pipeline_factory.assert_called_once_with(database, settings)
    pipeline.run.assert_called_once_with(job_id, attempt_no=2)
    repository.schedule_safe_retry.assert_called_once_with(job_id, expected_attempt_no=2)
    database.close.assert_called_once()
    assert tasks.run_ingestion.name == INGESTION_TASK
    assert tasks.run_ingestion.max_retries == 0
    assert tasks.run_ingestion.autoretry_for == ()


@pytest.mark.parametrize(
    "payload",
    [
        "invalid private text",
        "{00000000-0000-4000-8000-000000000001}",
        1,
    ],
)
def test_worker_rejects_invalid_id_before_allocating_services(monkeypatch, payload):
    tasks, _, _, database_factory, _, _, _ = task_doubles(monkeypatch)
    with pytest.raises(ValueError, match="^invalid_ingestion_job_id$"):
        tasks.run_ingestion.run(payload, 1)
    database_factory.assert_not_called()
    with pytest.raises(TypeError):
        tasks.run_ingestion.run(str(uuid4()), actor_id=str(uuid4()))


def test_worker_failure_closes_database_and_does_not_retry_or_leak_exception(monkeypatch):
    tasks, _, database, _, pipeline, _, repository = task_doubles(monkeypatch)
    pipeline.run.side_effect = RuntimeError("redis://private:secret@host/0")
    with pytest.raises(RuntimeError, match="^ingestion_worker_failed$") as caught:
        tasks.run_ingestion.run(str(uuid4()), 1)
    assert caught.value.__suppress_context__ is True
    pipeline.run.assert_called_once()
    database.close.assert_called_once()
    repository.schedule_safe_retry.assert_not_called()


@pytest.mark.parametrize("attempt_no", [True, False, 0, -1, 2_147_483_648, 1.0, "private-payload"])
def test_worker_rejects_invalid_generation_before_allocating_services(monkeypatch, attempt_no):
    tasks, _, _, database_factory, _, pipeline_factory, repository = task_doubles(monkeypatch)
    with pytest.raises(ValueError, match="^invalid_ingestion_attempt_no$") as caught:
        tasks.run_ingestion.run(str(uuid4()), attempt_no)
    assert "private-payload" not in str(caught.value)
    database_factory.assert_not_called()
    pipeline_factory.assert_not_called()
    repository.schedule_safe_retry.assert_not_called()


@pytest.mark.parametrize("payload", [str(uuid4()), "private legacy payload"])
def test_worker_acks_legacy_message_without_loading_settings_database_or_model(
    monkeypatch, payload
):
    tasks, _, _, database_factory, _, pipeline_factory, repository = task_doubles(monkeypatch)
    assert tasks.run_ingestion.run(payload) is None
    tasks.Settings.assert_not_called()
    database_factory.assert_not_called()
    pipeline_factory.assert_not_called()
    repository.schedule_safe_retry.assert_not_called()


@pytest.mark.parametrize(
    "pipeline_result", [None, SimpleNamespace(failure_code="model_call_unknown")]
)
def test_worker_leaves_retry_decision_to_postgres_without_celery_retry(
    monkeypatch, pipeline_result
):
    tasks, _, database, _, pipeline, _, repository = task_doubles(monkeypatch)
    pipeline.run.return_value = pipeline_result
    repository.schedule_safe_retry.return_value = False
    retry = Mock(side_effect=AssertionError("Celery must not retry"))
    monkeypatch.setattr(tasks.run_ingestion, "retry", retry)
    job_id = uuid4()
    tasks.run_ingestion.run(str(job_id), 3)
    repository.schedule_safe_retry.assert_called_once_with(job_id, expected_attempt_no=3)
    retry.assert_not_called()
    database.close.assert_called_once()


def test_worker_scheduler_failure_preserves_safe_error_and_closes_client(monkeypatch):
    tasks, _, database, _, _, _, repository = task_doubles(monkeypatch)
    repository.schedule_safe_retry.side_effect = RuntimeError("postgresql://private:secret@host")
    with pytest.raises(RuntimeError, match="^ingestion_worker_failed$") as caught:
        tasks.run_ingestion.run(str(uuid4()), 1)
    assert caught.value.__suppress_context__ is True
    database.close.assert_called_once()


def test_worker_database_initialization_failure_is_redacted(monkeypatch):
    tasks, _, _, database_factory, _, pipeline_factory, repository = task_doubles(monkeypatch)
    database_factory.side_effect = RuntimeError("postgresql://private:secret@host")
    with pytest.raises(RuntimeError, match="^ingestion_worker_failed$") as caught:
        tasks.run_ingestion.run(str(uuid4()), 1)
    assert caught.value.__suppress_context__ is True
    pipeline_factory.assert_not_called()
    repository.schedule_safe_retry.assert_not_called()


def test_worker_trace_redacts_invalid_payload_from_structured_failure_log(monkeypatch, caplog):
    from celery.app.trace import trace_task

    tasks, _, _, database_factory, _, _, _ = task_doubles(monkeypatch)
    secret = "private-message-payload"
    traced = trace_task(
        tasks.run_ingestion,
        str(uuid4()),
        [secret, 1],
        {},
        request={"argsrepr": secret, "kwargsrepr": secret},
        app=tasks.app,
    )
    assert traced.info is not None
    assert str(traced.info.retval) == "invalid_ingestion_job_id"
    failures = [record for record in caplog.records if hasattr(record, "data")]
    assert failures
    for record in failures:
        assert secret not in str(record.data)
        assert secret not in record.getMessage()
    database_factory.assert_not_called()


def test_dispatcher_carries_generation_to_publish_and_both_ack_paths():
    repository, publisher = Mock(), Mock()
    second, third = OutboxDispatch(uuid4(), uuid4(), 2), OutboxDispatch(uuid4(), uuid4(), 3)
    repository.reserve_dispatch.return_value = [second, third]
    publisher.publish.side_effect = [None, RuntimeError("private-broker")]
    assert run_once(repository, publisher) == DispatchResult(2, 1, 1, 0)
    assert publisher.publish.call_args_list[0].kwargs == {"attempt_no": 2}
    assert publisher.publish.call_args_list[1].kwargs == {"attempt_no": 3}
    repository.dispatch_succeeded.assert_called_once_with(
        second.job_id, second.lease_token, expected_attempt_no=2
    )
    repository.dispatch_failed.assert_called_once_with(
        third.job_id,
        third.lease_token,
        "ingestion_broker_unavailable",
        expected_attempt_no=3,
    )


def test_dispatcher_startup_logs_fixed_codes_only(monkeypatch, capsys):
    from app.ingestion import dispatcher

    settings = SimpleNamespace(
        ingestion_enabled=True,
        database_url=SimpleNamespace(get_secret_value=lambda: "private"),
    )
    monkeypatch.setattr(dispatcher, "Settings", Mock(return_value=settings))
    monkeypatch.setattr(dispatcher, "Database", Mock(side_effect=RuntimeError("secret-db-url")))
    monkeypatch.setattr(dispatcher.signal, "signal", Mock())
    assert dispatcher.main() == 1
    assert capsys.readouterr().out == '{"event": "ingestion_dispatcher_startup_failed"}\n'
