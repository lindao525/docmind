"""Collect runtime responses without passing gold labels to the application."""

import time
from uuid import uuid4

from app.errors import APIError
from app.evaluation.artifacts import fingerprint, write_json
from app.generation.models import AnswerRequest

FRESH_ANSWER_CACHE_POLICY = {"cache_mode": "bypass", "measurement": "fresh_model_execution"}


class RecordingRetrieval:
    def __init__(self, service):
        self.service, self.vectors = service, service.vectors
        self.traces = {}

    def __getattr__(self, name):
        # Preserve the authoritative service's preflight, source guard and cache
        # snapshot interface while intercepting only executed search traces.
        return getattr(self.service, name)

    def search(self, request, *, request_id):
        result = self.service.search(request, request_id=request_id)
        self.traces[request_id] = result
        return result


def collect_case(item, binding, answers, recording, path, policy):
    if path.exists():
        raise ValueError("An observation cannot be silently overwritten or paid requests replayed")
    request_id = uuid4()
    sources = [
        {k: binding["documents"][key][k] for k in ("document_id", "chunk_set_id", "index_id")}
        for key in item["requested_documents"]
    ]
    # Fresh evaluation measures retrieval and model execution on every case.
    # Caller policy must never turn a warmed cache into a zero-call benchmark.
    payload = {"question": item["question"], "sources": sources, **policy, "cache_mode": "bypass"}
    observation = {
        "case_id": item["case_id"],
        "request_id": str(request_id),
        "state": "in_flight",
        "input_sha256": fingerprint(item),
        "request": payload,
        "cache_policy": dict(FRESH_ANSWER_CACHE_POLICY),
    }
    write_json(path, observation)
    started = time.perf_counter()
    try:
        response = answers.answer(AnswerRequest(**payload), request_id=request_id)
        observation.update(state="completed", response=response.model_dump(mode="json"), error=None)
    except APIError as exc:
        observation.update(
            state="error", response=None, error={"status": exc.status_code, "code": exc.code}
        )
    finally:
        trace = recording.traces.pop(request_id, None)
        observation["retrieval"] = trace.model_dump(mode="json") if trace else None
        observation["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        observation["observation_sha256"] = fingerprint(
            {k: v for k, v in observation.items() if k != "observation_sha256"}
        )
        write_json(path, observation)
    return observation
