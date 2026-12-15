"""Bounded native Qdrant REST calls; never recreate incompatible collections."""

import json
import math
import re
from urllib.parse import urlsplit
from uuid import UUID

import httpx2

from app.errors import APIError


class QdrantStore:
    def __init__(self, url: str, api_key: str, transport=None):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
            or (
                parsed.scheme == "http"
                and parsed.hostname not in ("127.0.0.1", "localhost", "qdrant")
            )
        ):
            raise ValueError("Qdrant requires HTTPS or the configured local development host")
        if not api_key.strip():
            raise ValueError("Qdrant API key is required")
        self.client = httpx2.Client(
            base_url=url.rstrip("/") + "/",
            headers={"api-key": api_key},
            timeout=httpx2.Timeout(30, connect=5, pool=5),
            follow_redirects=False,
            limits=httpx2.Limits(max_connections=5, max_keepalive_connections=5),
            transport=transport,
        )

    def close(self):
        self.client.close()

    def _request(self, method, path, body=None, *, missing=False):
        try:
            with self.client.stream(method, path, json=body) as response:
                if response.status_code == 404 and missing:
                    return None
                if response.status_code == 409:
                    raise APIError(409, "vector_store_conflict", "向量存储资源发生冲突。")
                if response.status_code != 200:
                    raise APIError(503, "vector_store_unavailable", "向量存储请求失败。")
                raw = bytearray()
                for part in response.iter_bytes():
                    if len(raw) + len(part) > 8 * 1024 * 1024:
                        raise APIError(503, "vector_response_limit", "向量存储响应超出资源上限。")
                    raw.extend(part)
                payload = json.loads(raw)
                if not isinstance(payload, dict) or payload.get("status") != "ok":
                    raise ValueError()
                return payload["result"]
        except (httpx2.HTTPError, ValueError, KeyError) as exc:
            raise APIError(503, "vector_store_unavailable", "向量存储连接失败或响应无效。") from exc

    def check(self):
        result = self._request("GET", "collections")
        if not isinstance(result, dict) or not isinstance(result.get("collections"), list):
            raise APIError(503, "vector_store_unavailable", "向量存储尚未就绪。")

    def ensure_collection(self, name: str, dimensions: int, *, create=True):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,149}", name):
            raise ValueError("Invalid collection name")
        path = f"collections/{name}"
        result = self._request("GET", path, missing=True)
        if result is None:
            if not create:
                raise APIError(409, "vector_index_incomplete", "索引对应的向量集合不存在。")
            try:
                self._request("PUT", path, {"vectors": {"size": dimensions, "distance": "Cosine"}})
            except APIError as exc:
                if exc.code != "vector_store_conflict":
                    raise
            result = self._request("GET", path)
        try:
            parameters = result["config"]["params"]["vectors"]
            if parameters["size"] != dimensions or parameters["distance"] != "Cosine":
                raise ValueError()
        except (KeyError, TypeError, ValueError) as exc:
            raise APIError(
                409, "vector_collection_mismatch", "既有集合的维度或距离不匹配，未覆盖或删除。"
            ) from exc
        if create:
            for field in ("index_id", "document_id", "chunk_set_id", "profile_sha256"):
                self._request(
                    "PUT",
                    path + "/index?wait=true",
                    {"field_name": field, "field_schema": "keyword"},
                )

    def upsert(self, collection, points):
        result = self._request(
            "PUT", f"collections/{collection}/points?wait=true", {"points": points}
        )
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise APIError(503, "vector_write_unconfirmed", "向量写入尚未确认完成。")

    def retrieve(self, collection, ids):
        result = self._request(
            "POST",
            f"collections/{collection}/points",
            {"ids": ids, "with_payload": True, "with_vector": True},
            missing=True,
        )
        if result is None:
            return []
        if not isinstance(result, list):
            raise APIError(503, "vector_response_invalid", "向量存储返回的数据结构无效。")
        return result

    @staticmethod
    def scope(payload):
        return {"must": [{"key": key, "match": {"value": value}} for key, value in payload.items()]}

    def count(self, collection, scope):
        result = self._request(
            "POST",
            f"collections/{collection}/points/count",
            {"filter": self.scope(scope), "exact": True},
        )
        if not isinstance(result, dict) or type(result.get("count")) is not int:
            raise APIError(503, "vector_response_invalid", "向量计数响应无效。")
        return result["count"]

    @staticmethod
    def _maintenance_collection(collection):
        if not isinstance(collection, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,149}", collection
        ):
            raise ValueError("Invalid collection name")

    @staticmethod
    def _maintenance_scope(collection, scope):
        QdrantStore._maintenance_collection(collection)
        keys = {"index_id", "document_id", "chunk_set_id", "profile_sha256"}
        if (
            not isinstance(scope, dict)
            or set(scope) != keys
            or any(not isinstance(value, str) or not value.strip() for value in scope.values())
        ):
            raise ValueError("Maintenance requires a complete exact vector scope")
        return QdrantStore.scope(scope)

    @staticmethod
    def _point_id(value):
        if type(value) is int and 0 <= value < 2**64:
            return str(value)
        if isinstance(value, str):
            try:
                return str(UUID(value))
            except ValueError:
                pass
        raise ValueError("Invalid Qdrant point ID")

    def scan(self, collection, scope, max_points=10000):
        """Read an exact publication with bounded scroll pages, including stored vectors."""
        query_filter = self._maintenance_scope(collection, scope)
        if type(max_points) is not int or not 1 <= max_points <= 1000000:
            raise ValueError("Invalid vector scan limit")
        points, seen_ids, seen_offsets = [], set(), set()
        offset = None
        while True:
            page_size = min(64, max_points - len(points) + 1)
            body = {
                "filter": query_filter,
                "limit": page_size,
                "with_payload": True,
                "with_vector": True,
            }
            if offset is not None:
                body["offset"] = offset
            result = self._request(
                "POST", f"collections/{collection}/points/scroll", body, missing=True
            )
            if result is None:
                if points:
                    raise APIError(503, "vector_scan_changed", "扫描期间向量集合消失。")
                return []
            try:
                page = result["points"]
                next_offset = result["next_page_offset"]
                if not isinstance(page, list) or len(page) > page_size:
                    raise ValueError()
                for point in page:
                    if not isinstance(point, dict) or not isinstance(point.get("payload"), dict):
                        raise ValueError()
                    identifier = self._point_id(point.get("id"))
                    if identifier in seen_ids:
                        raise ValueError()
                    seen_ids.add(identifier)
                if next_offset is not None:
                    token = self._point_id(next_offset)
                    if not page or token in seen_offsets:
                        raise ValueError()
                    seen_offsets.add(token)
            except (KeyError, TypeError, ValueError) as exc:
                raise APIError(503, "vector_response_invalid", "向量扫描分页响应无效。") from exc
            points.extend(page)
            if len(points) > max_points:
                raise APIError(503, "vector_scan_limit", "向量扫描超过资源上限。")
            if next_offset is None:
                return points
            offset = next_offset

    def count_scope(self, collection, scope):
        """Count an exact ownership envelope, treating an absent collection as empty."""
        if isinstance(scope, dict) and set(scope) == {"index_id"}:
            identifier = scope["index_id"]
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("Envelope count requires an exact index ID")
            self._maintenance_collection(collection)
            query_filter = self.scope(scope)
        else:
            query_filter = self._maintenance_scope(collection, scope)
        result = self._request(
            "POST",
            f"collections/{collection}/points/count",
            {"filter": query_filter, "exact": True},
            missing=True,
        )
        if result is None:
            return 0
        if (
            not isinstance(result, dict)
            or type(result.get("count")) is not int
            or result["count"] < 0
        ):
            raise APIError(503, "vector_response_invalid", "向量范围计数响应无效。")
        return result["count"]

    def delete_scope(self, collection, scope, ids=None):
        """Delete only points matching all ownership fields and optional native IDs."""
        query_filter = self._maintenance_scope(collection, scope)
        if ids is not None:
            if not isinstance(ids, (list, tuple)) or not ids or len(ids) > 1000000:
                raise ValueError("Explicit deletion IDs must be a nonempty bounded sequence")
            for identifier in ids:
                self._point_id(identifier)
            query_filter["must"].append({"has_id": list(ids)})
        result = self._request(
            "POST",
            f"collections/{collection}/points/delete?wait=true",
            {"filter": query_filter},
            missing=True,
        )
        if result is None:
            return {"status": "completed", "absent": True}
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise APIError(503, "vector_delete_unconfirmed", "向量删除尚未确认完成。")
        return {**result, "absent": False}

    def query(self, collection, vector, scope, limit):
        result = self._request(
            "POST",
            f"collections/{collection}/points/query",
            {
                "query": vector,
                "filter": self.scope(scope),
                "limit": limit,
                "with_payload": True,
                "with_vector": True,
            },
        )
        if not isinstance(result, dict) or not isinstance(result.get("points"), list):
            raise APIError(503, "vector_response_invalid", "向量查询响应无效。")
        points = result["points"]
        if (
            len(points) > limit
            or any(
                type(point.get("score")) not in (int, float) or not math.isfinite(point["score"])
                for point in points
                if isinstance(point, dict)
            )
            or any(not isinstance(point, dict) for point in points)
        ):
            raise APIError(503, "vector_response_invalid", "向量查询得分或数量无效。")
        return points
