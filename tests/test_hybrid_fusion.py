"""RRF math and score semantics, independent of external services."""

from dataclasses import replace

import pytest
from pydantic import ValidationError
from test_retrieval_organizer import candidate, request

from app.retrieval.fusion import fuse
from app.retrieval.organizer import organize


def test_rank_fusion_does_not_add_incomparable_raw_scores():
    a, b, c = (
        candidate("甲内容", 0.99),
        candidate("乙内容", 0.8, doc=2),
        candidate("丙内容", 0.7, doc=3),
    )
    result = fuse([a, b, c], [replace(b, score=10000), replace(c, score=10)], 60)
    assert result[0].chunk.id == b.chunk.id
    assert result[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert result[-1].chunk.id == a.chunk.id
    detail = result[0].score_details[str(b.chunk.id)]
    assert detail == {"dense": {"rank": 2, "score": 0.8}, "keyword": {"rank": 1, "score": 10000}}


def test_missing_branch_contributes_zero_and_empty_keyword_is_valid():
    a = candidate("只有向量结果", 0.8)
    result = fuse([a], [], 60)
    assert result[0].score == pytest.approx(1 / 61)
    assert fuse([], []) == []


def test_equal_scores_have_stable_source_tie_order():
    a, b = candidate("a", 0.8), candidate("b", 0.8, doc=2)
    first = fuse([a, b], [replace(a, score=4), replace(b, score=4)])
    second = fuse([b, a], [replace(b, score=4), replace(a, score=4)])
    assert [c.chunk.id for c in first] == [c.chunk.id for c in second]


def test_duplicate_ids_and_disagreeing_text_cannot_be_fused():
    a = candidate("文字", 0.8)
    with pytest.raises(ValueError):
        fuse([a, a], [])
    changed = a.chunk.model_copy(update={"text": "篡改"})
    with pytest.raises(ValueError):
        fuse([a], [replace(a, chunk=changed)])


@pytest.mark.parametrize("constant", [0, -1, True])
def test_rrf_constant_is_positive_integer(constant):
    with pytest.raises(ValueError):
        fuse([], [], constant)


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
@pytest.mark.parametrize("threshold", [0, 0.5, -0.5])
def test_cosine_threshold_cannot_be_reused_for_other_modes(mode, threshold):
    with pytest.raises(ValidationError):
        request(retrieval_mode=mode, min_score=threshold)


def test_mode_is_explicit_and_dense_remains_default():
    assert request().retrieval_mode == "dense"
    with pytest.raises(ValidationError):
        request(retrieval_mode="silent_fallback")


def test_exact_text_merge_preserves_branch_details_for_every_source():
    a, b = candidate("相同原文", 0.8), candidate("相同原文", 0.7, doc=2)
    fused = fuse([a, b], [replace(a, score=30), replace(b, score=20)])
    result = organize(fused, top_k=5, max_chars=6000, min_score=None, overlap_ratio=1)
    assert len(result.evidence) == 1 and len(result.evidence[0].sources) == 2
    assert set(result.evidence[0].score_details) == {str(a.chunk.id), str(b.chunk.id)}
