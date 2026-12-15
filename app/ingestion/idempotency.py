"""Project's quoted Idempotency-Key subset, inspired by draft-08 (not an RFC)."""

import json
import re
from hashlib import sha256

from fastapi import Request

from app.errors import APIError

_KEY = re.compile(r'"([A-Za-z0-9][A-Za-z0-9._:-]{7,127})"', re.ASCII)


def idempotency_openapi_extra(*, required: bool = False) -> dict:
    """Describe the manual header parser without replacing duplicate-header checks."""
    accepted_headers = {
        "Location": {
            "description": "当前任务查询地址。",
            "schema": {"type": "string"},
        },
        "Ingestion-Attempt-No": {
            "description": "原请求受理的执行代次；响应正文可以展示更晚的当前代次。",
            "schema": {"type": "integer", "minimum": 1},
        },
    }
    return {
        "parameters": [
            {
                "name": "Idempotency-Key",
                "in": "header",
                "required": required,
                "description": (
                    "只接受一个双引号包围的 8～128 位 ASCII 标识；示例中的双引号须一并输入。"
                    "不接受裸值、重复请求头或控制字符。本项目采用 draft-08 的受限子集。"
                ),
                "schema": {
                    "type": "string",
                    "minLength": 10,
                    "maxLength": 130,
                    "pattern": r'^"[A-Za-z0-9][A-Za-z0-9._:-]{7,127}"$',
                },
                "example": '"docmind-request-20261025-001"',
            }
        ],
        "responses": {
            "200": {
                "headers": {
                    **accepted_headers,
                    "Idempotency-Replayed": {
                        "description": "已受理请求的幂等重放。",
                        "schema": {"type": "string", "enum": ["true"]},
                    },
                }
            },
            "202": {"headers": accepted_headers},
        },
    }


def parse_idempotency_key(request: Request, required: bool = False) -> str | None:
    """Validate one quoted ASCII key; return only its digest for persistence."""
    values = request.headers.getlist("idempotency-key")
    if not values and not required:
        return None
    match = _KEY.fullmatch(values[0]) if len(values) == 1 else None
    if match is None:
        raise APIError(
            400,
            "ingestion_idempotency_key_invalid",
            "Idempotency-Key 必须是一个双引号包围的 8～128 位 ASCII 标识。",
        )
    return sha256(match.group(1).encode("ascii")).hexdigest()


def request_fingerprint(value: dict) -> str:
    """Fingerprint client semantics, excluding server defaults, budgets and models."""
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()
