"""Separate deterministic provenance guarantees from fallible semantic judgments."""

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx2
import pytest
from test_generation import (
    CitationDouble,
    GeneratorDouble,
    RetrievalDouble,
    bundle,
    envelope,
    provider,
    settings,
    valid_answer,
)

from app.citations.service import anchor_quote
from app.errors import APIError
from app.generation.models import AnswerRequest, GeneratedAnswer
from app.generation.prompt import GenerationError
from app.generation.service import AnswerService
from app.generation.support import (
    SupportRejected,
    check_claims,
    parse_verdict,
    prepare_verification,
)


def checked(answer=None, result=None):
    result = bundle() if result is None else result
    answer = GeneratedAnswer.model_validate(valid_answer() if answer is None else answer)
    return check_claims(answer, result, CitationDouble().snapshots(result.evidence))


def test_exact_quote_has_readback_paths_and_raw_source_positions():
    claims = checked()
    anchor = claims[0]["anchors"][0]
    assert anchor["text"] == "其他城市住宿报销上限为 350 元。"
    assert anchor["locations"][0]["text"] == anchor["text"]
    assert anchor["locations"][0]["readback_url"].startswith("/api/v1/documents/")
    assert "text_sha256=" in anchor["locations"][0]["readback_url"]


@pytest.mark.parametrize(
    "case,reason",
    [
        ("none", "missing_claims"),
        ("id", "invalid_claim_ids"),
        ("quote", "quote_not_exact"),
        ("ambiguous", "quote_ambiguous"),
        ("number", "number_not_in_quotes"),
        ("unlisted_text", "answer_claims_mismatch"),
        ("duplicate", "duplicate_quote"),
        ("inline", "invalid_claim_text"),
    ],
)
def test_deterministic_failure_never_becomes_an_answer(case, reason):
    body, result = valid_answer(), bundle()
    claim = body["claims"][0]
    if case == "none":
        body["claims"] = []
    if case == "id":
        claim["claim_id"] = "C2"
    if case == "quote":
        claim["supports"][0]["quote"] = "其他城市住宿上限999元。"
    if case == "ambiguous":
        result = bundle(result.evidence[0].text * 2)
    if case == "number":
        claim["text"] = "上限999元。"
    if case == "unlisted_text":
        body["answer"] += "无需审批。"
    if case == "duplicate":
        claim["supports"] *= 2
    if case == "inline":
        claim["text"] += "[E1]"
    with pytest.raises(SupportRejected) as exc:
        checked(body, result)
    assert exc.value.reason == reason


def test_numeral_gate_alone_does_not_prove_scope_time_or_negation():
    for text in ["所有城市350元。", "每月350元。", "无需审批350元。"]:
        body = valid_answer()
        body["claims"][0]["text"] = text
        body["answer"] = text + "[E1]"
        assert checked(body)  # These require semantic or human checks, not substring matching.


def test_crlf_and_emoji_offsets_map_back_to_original_codepoints():
    result = bundle("前😀\n后350元。")
    evidence = result.evidence[0]
    source = evidence.sources[0]
    source.citations[0].end_char += 1
    raw = "前😀\r\n后350元。"
    snapshots = {
        (source.document_id, source.chunk_set_id): SimpleNamespace(
            sections=[SimpleNamespace(text=raw)]
        )
    }
    anchor = anchor_quote(evidence.text, evidence.text_sha256, [source], snapshots, 2, 5, "E1")
    location = anchor.locations[0]
    assert raw[location.start_char : location.end_char] == "\r\n后3"
    assert location.start_char == 2 and location.end_char == 6


@pytest.mark.parametrize("case", ["changed", "section", "unmapped", "raw_range"])
def test_broken_source_mapping_is_an_error_not_evidence_insufficiency(case):
    result = bundle()
    evidence = result.evidence[0]
    snapshots = CitationDouble().snapshots(result.evidence)
    citation = evidence.sources[0].citations[0]
    if case == "changed":
        snapshots[next(iter(snapshots))].sections[0].text = "wrong"
    if case == "section":
        citation.section_index = 99
    if case == "unmapped":
        evidence.sources[0].citations.clear()
    if case == "raw_range":
        citation.end_char = 9999
    with pytest.raises(APIError) as exc:
        anchor_quote(
            evidence.text,
            evidence.text_sha256,
            evidence.sources,
            snapshots,
            0,
            len(evidence.text),
            "E1",
        )
    assert exc.value.status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {"evidence_sufficient": "true", "conflict": False, "claims": []},
        {"evidence_sufficient": True, "conflict": False, "claims": []},
        {
            "evidence_sufficient": True,
            "conflict": False,
            "claims": [{"claim_id": "C9", "supported": True}],
        },
        {
            "evidence_sufficient": True,
            "conflict": False,
            "claims": [{"claim_id": "C1", "supported": True}] * 2,
        },
        {
            "evidence_sufficient": True,
            "conflict": False,
            "claims": [{"claim_id": "C1", "supported": True}],
            "reason": "extra",
        },
    ],
)
def test_checker_cannot_omit_claims_coerce_booleans_or_add_fields(body):
    with pytest.raises(GenerationError):
        parse_verdict(json.dumps(body), ("C1",))


def test_checker_prompt_carries_full_evidence_not_only_the_selected_quote():
    result = bundle("其他城市住宿报销上限为 350 元。\n另一个版本上限为400元。")
    answer = GeneratedAnswer.model_validate(valid_answer())
    prompt = prepare_verification(result, answer, 48000)
    messages = json.loads(prompt.messages_json)
    user = json.loads(messages[1]["content"])
    assert "400" in user["evidence"][0]["text"]
    assert user["claims"][0]["supports"][0]["quote"].endswith("350 元。")
    with pytest.raises(GenerationError):
        prepare_verification(result, answer, prompt.input_bytes - 1)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("unsupported", "claim_not_supported"),
        ("partial", "question_not_fully_answered"),
        ("conflict", "conflicting_evidence"),
        ("badquote", "quote_not_exact"),
    ],
)
def test_service_refuses_semantic_negatives_and_does_not_leak_the_draft(case, reason):
    retrieval, generator = RetrievalDouble(bundle()), GeneratorDouble()
    old_verify, old_generate = generator.verify, generator.generate

    def verify(prompt, request_id):
        result = old_verify(prompt, request_id)
        body = result.verdict.model_dump()
        if case == "unsupported":
            body["claims"][0]["supported"] = False
        if case == "partial":
            body["evidence_sufficient"] = False
        if case == "conflict":
            body["conflict"] = True
        return replace(result, verdict=parse_verdict(json.dumps(body), prompt.evidence_ids))

    def generate(prompt, request_id):
        result = old_generate(prompt, request_id)
        if case == "badquote":
            result.answer.claims[0].supports[0].quote = "不存在的证据片段"
        return result

    generator.verify, generator.generate = verify, generate
    service = AnswerService(retrieval, generator, settings(), CitationDouble())
    result = service.answer(AnswerRequest(question="住宿上限？", sources=retrieval.result.sources))
    assert result.status == "insufficient_evidence" and result.reason == reason
    assert result.claims == result.citations == [] and "350" not in result.answer
    assert len(generator.verify_calls) == (0 if case == "badquote" else 1)
    assert generator.decisions == [reason]


def test_checker_failure_remains_503_and_releases_slot():
    retrieval, generator = RetrievalDouble(bundle()), GeneratorDouble()

    def verify(*args):
        raise GenerationError("generation_transport", "核对服务连接失败。")

    generator.verify = verify
    service = AnswerService(retrieval, generator, settings(), CitationDouble())
    with pytest.raises(APIError) as exc:
        service.answer(AnswerRequest(question="住宿上限？", sources=retrieval.result.sources))
    assert exc.value.status_code == 503
    assert service.slots.acquire(blocking=False)
    service.slots.release()


def test_native_checker_receipt_has_separate_profile_and_same_job_budget(monkeypatch):
    generator, budget = provider(
        monkeypatch,
        lambda r: httpx2.Response(
            200,
            json=envelope(
                json.dumps(
                    {
                        "evidence_sufficient": True,
                        "conflict": False,
                        "claims": [{"claim_id": "C1", "supported": True}],
                    }
                )
            ),
        ),
    )
    prompt = prepare_verification(bundle(), GeneratedAnswer.model_validate(valid_answer()), 48000)
    result = generator.verify(prompt, __import__("uuid").uuid4())
    assert result.receipt.prompt_version == "support-check-v1"
    assert result.receipt.max_output_tokens == 1024
    assert budget.reserves[0][0].fingerprint != generator.profile.fingerprint
