"""Shared usage contract independent of retrieval and answer schemas."""

from uuid import UUID

from pydantic import BaseModel


class GenerationReceipt(BaseModel):
    model: str
    profile_sha256: str
    prompt_version: str
    prompt_sha256: str
    input_bytes: int
    max_input_bytes: int
    max_output_tokens: int
    model_requests: int
    input_tokens: int
    output_tokens: int
    provider_request_id: str | None
    model_call_id: UUID | None
    finish_reason: str
