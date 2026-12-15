"""Native bounded HTTPS client; OpenSearch scores never masquerade as cosine scores."""

import copy
import json
import re
import ssl

import httpx2

from app.documents.chunking import fingerprint
from app.errors import APIError

ANALYSIS = {
    "analyzer": {
        "docmind_cjk": {
            "type": "custom",
            "tokenizer": "standard",
            "filter": ["cjk_width", "lowercase", "cjk_bigram"],
        },
        "docmind_identifier": {
            "type": "custom",
            "tokenizer": "docmind_identifier_tokenizer",
            "filter": ["lowercase"],
        },
    },
    "tokenizer": {
        "docmind_identifier_tokenizer": {"type": "pattern", "pattern": "[^A-Za-z0-9_./:@-]+"}
    },
}
PROPERTIES = {
    **{
        key: {"type": "keyword"}
        for key in (
            "index_id",
            "document_id",
            "chunk_set_id",
            "chunk_id",
            "point_id",
            "text_sha256",
            "schema_sha256",
        )
    },
    "text": {"type": "text", "analyzer": "docmind_cjk", "similarity": "docmind_bm25"},
    "identifiers": {"type": "text", "analyzer": "docmind_identifier", "similarity": "docmind_bm25"},
}
SCHEMA = {
    "version": "cjk-identifiers-bm25-v1",
    "analysis": ANALYSIS,
    "properties": PROPERTIES,
    "shards": 1,
    "replicas": 0,
    "k1": "1.2",
    "b": "0.75",
}
SCHEMA_SHA = fingerprint(SCHEMA)


class OpenSearchStore:
    def __init__(self, settings, transport=None):
        url = httpx2.URL(settings.opensearch_url)
        if (
            url.scheme != "https"
            or url.username
            or url.password
            or url.query
            or url.path not in ("", "/")
        ):
            raise ValueError("OpenSearch requires a clean HTTPS origin")
        self.index_name = f"{settings.opensearch_index_prefix}_{SCHEMA_SHA[:20]}"
        self.client = httpx2.Client(
            base_url=str(url).rstrip("/") + "/",
            auth=(settings.opensearch_username, settings.opensearch_password.get_secret_value()),
            verify=ssl.create_default_context(cafile=settings.opensearch_ca_file),
            timeout=httpx2.Timeout(30, connect=5, pool=5),
            follow_redirects=False,
            limits=httpx2.Limits(max_connections=5, max_keepalive_connections=5),
            transport=transport,
        )

    def close(self):
        if getattr(self, "_owns_client", True):
            self.client.close()

    def for_index(self, index_name):
        """Borrow this client's connection for one exact persisted physical namespace.

        The returned view shares the client; its caller must close only the owner.
        No schema suffix is inferred, so historical publications keep their namespace.
        """
        if (
            not isinstance(index_name, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,254}", index_name)
            or index_name in (".", "..")
            or len(index_name.encode()) > 255
        ):
            raise ValueError("Maintenance requires one exact physical index name")
        view = copy.copy(self)
        view.index_name = index_name
        view._owns_client = False
        return view

    @staticmethod
    def _maintenance_query(scope, ids=None):
        keys = ("index_id", "document_id", "chunk_set_id", "schema_sha256")
        if (
            not isinstance(scope, dict)
            or set(scope) != set(keys)
            or any(not isinstance(value, str) or not value.strip() for value in scope.values())
        ):
            raise ValueError("Maintenance requires a complete exact keyword scope")
        filters = [{"term": {key: scope[key]}} for key in keys]
        if ids is not None:
            if (
                not isinstance(ids, (list, tuple))
                or not ids
                or len(ids) > 1000000
                or any(not isinstance(value, str) or not value.strip() for value in ids)
            ):
                raise ValueError("Explicit deletion IDs must be a nonempty bounded sequence")
            filters.append({"ids": {"values": list(ids)}})
        return {"bool": {"filter": filters}}

    @staticmethod
    def _complete_shards(result):
        shards = result.get("_shards")
        return (
            isinstance(shards, dict)
            and type(shards.get("total")) is int
            and shards["total"] > 0
            and type(shards.get("successful")) is int
            and shards["successful"] == shards["total"]
            and type(shards.get("failed")) is int
            and shards["failed"] == 0
            and not shards.get("failures")
        )

    def scan_scope(self, scope, max_documents=10000):
        """Read a bounded snapshot by native document order, independent of source integrity."""
        query = self._maintenance_query(scope)
        self.for_index(self.index_name)  # Reject wildcard/path targets even if manually assigned.
        if type(max_documents) is not int or not 1 <= max_documents <= 1000000:
            raise ValueError("Invalid keyword scan limit")
        documents, seen_ids = [], set()
        scroll_id = None
        failed = True
        page_size = min(128, max_documents + 1)
        try:
            result = self.request(
                "POST",
                self.index_name + "/_search?scroll=1m&allow_partial_search_results=false",
                {
                    "query": query,
                    "size": page_size,
                    "timeout": "5s",
                    "track_total_hits": True,
                    "sort": ["_doc"],
                    "_source": True,
                },
                allow_missing=True,
            )
            if result is None:
                failed = False
                return []
            while True:
                try:
                    token = result.get("_scroll_id")
                    if (
                        not isinstance(token, str)
                        or not token
                        or token.strip() != token
                        or token == "_all"
                        or len(token) > 65536
                    ):
                        raise ValueError()
                    scroll_id = token
                    if result.get("timed_out") is not False or not self._complete_shards(result):
                        raise APIError(503, "keyword_partial_search", "关键词扫描未完整完成。")
                    hits = result["hits"]["hits"]
                    if not isinstance(hits, list) or len(hits) > page_size:
                        raise ValueError()
                    for hit in hits:
                        if (
                            not isinstance(hit, dict)
                            or not isinstance(hit.get("_id"), str)
                            or not hit["_id"]
                            or hit["_id"] in seen_ids
                            or not isinstance(hit.get("_source"), dict)
                            or hit.get("_index") != self.index_name
                        ):
                            raise ValueError()
                        seen_ids.add(hit["_id"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise APIError(
                        503, "keyword_response_invalid", "关键词扫描分页响应无效。"
                    ) from exc
                documents.extend(hits)
                if len(documents) > max_documents:
                    raise APIError(503, "keyword_scan_limit", "关键词扫描超过资源上限。")
                if not hits:
                    failed = False
                    return documents
                result = self.request(
                    "POST",
                    "_search/scroll",
                    {"scroll": "1m", "scroll_id": scroll_id},
                    allow_missing=True,
                )
                if result is None:
                    raise APIError(503, "keyword_scan_changed", "关键词扫描快照已失效。")
        finally:
            if scroll_id is not None:
                try:
                    cleared = self.request("DELETE", "_search/scroll", {"scroll_id": [scroll_id]})
                    if (
                        cleared.get("succeeded") is not True
                        or type(cleared.get("num_freed")) is not int
                        or cleared["num_freed"] < 0
                    ):
                        raise APIError(
                            503, "keyword_scroll_unconfirmed", "关键词扫描快照释放未确认。"
                        )
                except APIError:
                    if not failed:
                        raise

    def count_scope(self, scope):
        """Read the exact publication envelope without authorizing broad deletion."""
        if isinstance(scope, dict) and set(scope) == {"index_id"}:
            identifier = scope["index_id"]
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("Envelope count requires an exact index ID")
            query = {"term": {"index_id": identifier}}
        else:
            query = self._maintenance_query(scope)
        self.for_index(self.index_name)
        result = self.request(
            "POST", self.index_name + "/_count", {"query": query}, allow_missing=True
        )
        if result is None:
            return 0
        if (
            not self._complete_shards(result)
            or type(result.get("count")) is not int
            or result["count"] < 0
        ):
            raise APIError(503, "keyword_response_invalid", "关键词范围计数未完整确认。")
        return result["count"]

    def delete_scope(self, scope, ids=None):
        """Atomically combine ownership terms and optional IDs in delete-by-query."""
        query = self._maintenance_query(scope, ids)
        self.for_index(self.index_name)
        result = self.request(
            "POST",
            self.index_name
            + "/_delete_by_query?refresh=true&wait_for_completion=true&conflicts=abort",
            {"query": query},
            allow_missing=True,
        )
        if result is None:
            return {"deleted": 0, "absent": True}
        if (
            result.get("timed_out") is not False
            or result.get("failures") != []
            or type(result.get("version_conflicts")) is not int
            or result["version_conflicts"] != 0
            or type(result.get("deleted")) is not int
            or result["deleted"] < 0
            or type(result.get("total")) is not int
            or result["total"] != result["deleted"]
        ):
            raise APIError(503, "keyword_delete_unconfirmed", "关键词删除未完整确认完成。")
        return {**result, "absent": False}

    def retrieve(self, ids):
        """Read native IDs outside publication filters to detect ownership collisions."""
        self.for_index(self.index_name)
        if (
            not isinstance(ids, (list, tuple))
            or len(ids) > 1000000
            or any(not isinstance(value, str) or not value.strip() for value in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Retrieval IDs must be a unique bounded sequence")
        documents = []
        for offset in range(0, len(ids), 64):
            batch = list(ids[offset : offset + 64])
            result = self.request(
                "POST", self.index_name + "/_mget", {"ids": batch}, allow_missing=True
            )
            if result is None:
                if documents:
                    raise APIError(503, "keyword_scan_changed", "读取期间关键词索引消失。")
                return []
            docs = result.get("docs")
            if (
                not isinstance(docs, list)
                or len(docs) != len(batch)
                or any(
                    not isinstance(item, dict)
                    or item.get("_id") != identifier
                    or item.get("_index") != self.index_name
                    or type(item.get("found")) is not bool
                    or "error" in item
                    or (item["found"] and not isinstance(item.get("_source"), dict))
                    for identifier, item in zip(batch, docs, strict=True)
                )
            ):
                raise APIError(503, "keyword_response_invalid", "关键词ID读取响应无效。")
            documents.extend(item for item in docs if item["found"])
        return documents

    def request(self, method, path, body=None, *, content=None, allow_missing=False):
        try:
            with self.client.stream(
                method,
                path,
                json=body if content is None else None,
                content=content,
                headers={"Content-Type": "application/x-ndjson"} if content else None,
            ) as response:
                if response.status_code == 404 and allow_missing:
                    return None
                raw = bytearray()
                for part in response.iter_bytes():
                    if len(raw) + len(part) > 8 * 1024 * 1024:
                        raise APIError(503, "keyword_response_size", "关键词存储响应超过大小限制。")
                    raw.extend(part)
                result = json.loads(raw)
                if not isinstance(result, dict):
                    raise ValueError("invalid envelope")
                if response.status_code not in (200, 201):
                    error = result.get("error", {})
                    if (
                        method == "PUT"
                        and path == self.index_name
                        and response.status_code == 400
                        and isinstance(error, dict)
                        and error.get("type") == "resource_already_exists_exception"
                    ):
                        return {"already_exists": True}
                    raise APIError(
                        503,
                        "keyword_store_unavailable",
                        "关键词存储拒绝请求，请检查服务、权限或索引。",
                    )
                return result
        except (httpx2.HTTPError, ValueError) as exc:
            raise APIError(
                503, "keyword_store_unavailable", "关键词存储连接失败或响应无法解析。"
            ) from exc

    def check(self):
        result = self.request("GET", "")
        if result.get("version", {}).get("distribution") != "opensearch":
            raise APIError(503, "keyword_server_invalid", "配置的服务不是OpenSearch。")

    def ensure_index(self, *, create=False):
        result = self.request("GET", self.index_name, allow_missing=True)
        if result is None:
            if not create:
                raise APIError(409, "keyword_index_missing", "关键词物理索引不存在。")
            self.request(
                "PUT",
                self.index_name,
                {
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                        "analysis": ANALYSIS,
                        "similarity": {"docmind_bm25": {"type": "BM25", "k1": 1.2, "b": 0.75}},
                    },
                    "mappings": {
                        "dynamic": "strict",
                        "_meta": {"schema_sha256": SCHEMA_SHA},
                        "properties": PROPERTIES,
                    },
                },
            )
            result = self.request("GET", self.index_name)
        try:
            actual = result[self.index_name]
            mapping = actual["mappings"]
            settings = actual["settings"]["index"]
            valid = (
                mapping["dynamic"] == "strict"
                and mapping["_meta"]["schema_sha256"] == SCHEMA_SHA
                and mapping["properties"] == PROPERTIES
                and settings["analysis"] == ANALYSIS
                and settings["number_of_shards"] == "1"
                and settings["number_of_replicas"] == "0"
                and settings["similarity"]["docmind_bm25"]
                == {"type": "BM25", "k1": "1.2", "b": "0.75"}
            )
        except (KeyError, TypeError):
            valid = False
        if not valid:
            raise APIError(
                409, "keyword_schema_mismatch", "现有关键词索引的分析器或结构与当前版本不符。"
            )

    def upsert(self, documents):
        for offset in range(0, len(documents), 64):
            batch = documents[offset : offset + 64]
            lines = []
            for item in batch:
                lines.extend([{"index": {"_id": item["point_id"]}}, item])
            raw = (
                "\n".join(
                    json.dumps(line, ensure_ascii=False, separators=(",", ":")) for line in lines
                )
                + "\n"
            ).encode()
            result = self.request("POST", self.index_name + "/_bulk?refresh=wait_for", content=raw)
            items = result.get("items", [])
            if (
                result.get("errors") is not False
                or len(items) != len(batch)
                or any(x.get("index", {}).get("status") not in (200, 201) for x in items)
            ):
                raise APIError(
                    503, "keyword_partial_write", "关键词批量写入未完整确认，未发布索引。"
                )

    def verify_documents(self, index_id, documents):
        self.ensure_index()
        count = self.request(
            "POST", self.index_name + "/_count", {"query": {"term": {"index_id": str(index_id)}}}
        )
        if count.get("count") != len(documents) or count.get("_shards", {}).get("failed", 1) != 0:
            raise APIError(409, "keyword_index_incomplete", "关键词索引文档数量不完整。")
        for offset in range(0, len(documents), 64):
            batch = documents[offset : offset + 64]
            result = self.request(
                "POST", self.index_name + "/_mget", {"ids": [d["point_id"] for d in batch]}
            )
            actual = {d.get("_id"): d for d in result.get("docs", [])}
            if (
                len(result.get("docs", [])) != len(batch)
                or len(actual) != len(batch)
                or any(
                    not actual.get(d["point_id"], {}).get("found")
                    or actual[d["point_id"]].get("_source") != d
                    for d in batch
                )
            ):
                raise APIError(
                    409, "keyword_index_corrupt", "关键词内容、来源或摘要与持久清单不一致。"
                )

    def query(self, question, refs, limit):
        should = [
            {
                "bool": {
                    "filter": [
                        {"term": {key: str(getattr(ref, key))}}
                        for key in ("index_id", "document_id", "chunk_set_id")
                    ]
                }
            }
            for ref in refs
        ]
        body = {
            "size": limit,
            "timeout": "5s",
            "track_total_hits": True,
            "query": {
                "bool": {
                    "filter": [{"bool": {"should": should, "minimum_should_match": 1}}],
                    "must": [
                        {
                            "multi_match": {
                                "query": question,
                                "fields": ["text", "identifiers^2"],
                                "type": "best_fields",
                            }
                        }
                    ],
                }
            },
            "sort": [{"_score": "desc"}, {"point_id": "asc"}],
        }
        result = self.request(
            "POST", self.index_name + "/_search?allow_partial_search_results=false", body
        )
        if result.get("timed_out") is not False or result.get("_shards", {}).get("failed", 1) != 0:
            raise APIError(503, "keyword_partial_search", "关键词查询未完整完成。")
        hits = result.get("hits", {}).get("hits")
        if not isinstance(hits, list):
            raise APIError(503, "keyword_response_invalid", "关键词搜索响应结构无效。")
        return hits
