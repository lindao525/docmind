"""Evictable body storage: one immutable value per fencing owner, never retries."""

import re
import ssl

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError, ResponseError
from redis.retry import Retry


class CacheUnavailable(Exception):
    pass


class CacheCorrupt(Exception):
    pass


class RedisAnswerStorage:
    def __init__(self, settings, client=None):
        self.namespace = getattr(settings, "answer_cache_namespace", "answers_v1")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.namespace):
            raise ValueError("Invalid cache namespace")
        self.max_bytes = settings.answer_cache_max_value_bytes
        self._owns_client = client is None
        if client is None:
            url = settings.answer_cache_redis_url.get_secret_value()
            tls = (
                {"ssl_cert_reqs": ssl.CERT_REQUIRED, "ssl_check_hostname": True}
                if url.startswith("rediss://")
                else {}
            )
            client = Redis.from_url(
                url,
                decode_responses=False,
                socket_connect_timeout=getattr(
                    settings, "resource_redis_connect_timeout_seconds", 2
                ),
                socket_timeout=getattr(settings, "resource_redis_socket_timeout_seconds", 2),
                retry=Retry(NoBackoff(), 0),
                retry_on_timeout=False,
                health_check_interval=0,
                **tls,
            )
        self.client = client

    def key(self, digest, owner):
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not re.fullmatch(r"[0-9a-f]{32}", owner):
            raise CacheCorrupt("Invalid body identity")
        return f"dmc:{self.namespace}:{digest}:{owner}"

    def get(self, digest, owner):
        try:
            # Redis uses an inclusive end: fetch limit + 1 to detect corruption
            # without transferring an attacker-sized value into the process.
            value = self.client.getrange(self.key(digest, owner), 0, self.max_bytes)
            if value == b"" and self.client.exists(self.key(digest, owner)):
                raise CacheCorrupt("Empty cache body")
        except ResponseError as exc:
            if "WRONGTYPE" in str(exc):
                raise CacheCorrupt("Invalid cache body type") from exc
            raise CacheUnavailable("Answer cache unavailable") from exc
        except RedisError as exc:
            raise CacheUnavailable("Answer cache unavailable") from exc

        if value is not None and (not isinstance(value, bytes) or len(value) > self.max_bytes):
            raise CacheCorrupt("Invalid cache body size or encoding")
        return value or None

    def close(self):
        if self._owns_client:
            self.client.close()

    def check(self):
        try:
            if self.client.ping() is not True:
                raise CacheUnavailable("Answer cache unavailable")
        except RedisError as exc:
            raise CacheUnavailable("Answer cache unavailable") from exc

    def put(self, digest, owner, body, ttl):
        if not isinstance(body, bytes) or len(body) > self.max_bytes:
            raise CacheCorrupt("Cache body exceeds configured limit")
        try:
            return bool(self.client.set(self.key(digest, owner), body, ex=ttl, nx=True))
        except RedisError as exc:
            raise CacheUnavailable("Answer cache unavailable") from exc
