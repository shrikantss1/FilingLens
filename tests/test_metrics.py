import pytest

from filinglens.metrics import (
    mean_scores,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_question,
)

A1, A2, A3, B1 = ("a", 1), ("a", 2), ("a", 3), ("b", 1)
GOLD = {A1, A2}
# rank 1 misses, rank 2 hits page A1, rank 3 is the wrong document,
# rank 4 covers the other gold page A2 plus an unrelated page.
RANKED = [{("a", 9)}, {A1}, {B1}, {A2, A3}]


def test_recall_counts_gold_pages_covered():
    assert recall_at_k(RANKED, GOLD, 1) == 0
    assert recall_at_k(RANKED, GOLD, 2) == 0.5
    assert recall_at_k(RANKED, GOLD, 4) == 1


def test_recall_ignores_repeated_pages():
    assert recall_at_k([{A1}, {A1}, {A1}], GOLD, 3) == 0.5


def test_precision_counts_chunks_that_touch_gold():
    assert precision_at_k(RANKED, GOLD, 2) == 0.5
    assert precision_at_k(RANKED, GOLD, 4) == 0.5


def test_precision_divides_by_k_even_with_fewer_results():
    assert precision_at_k(RANKED, GOLD, 10) == 0.2


def test_same_page_in_another_document_is_not_a_hit():
    assert reciprocal_rank([{("b", 1)}], {("a", 1)}) == 0


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank(RANKED, GOLD) == 0.5
    assert reciprocal_rank([{A1}], GOLD) == 1
    assert reciprocal_rank([{B1}, {B1}], GOLD) == 0


def test_empty_results_score_zero():
    assert recall_at_k([], GOLD, 5) == 0
    assert precision_at_k([], GOLD, 5) == 0
    assert reciprocal_rank([], GOLD) == 0


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 3)
    with pytest.raises(ValueError):
        precision_at_k(RANKED, GOLD, 0)
    with pytest.raises(ValueError):
        reciprocal_rank(RANKED, set())


def test_score_question_and_mean():
    one = score_question(RANKED, GOLD, ks=(1, 4))
    assert one == {
        "recall@1": 0, "recall@4": 1,
        "precision@1": 0, "precision@4": 0.5,
        "rr": 0.5,
    }
    miss = score_question([{B1}], GOLD, ks=(1, 4))
    mean = mean_scores([one, miss])
    assert mean["rr"] == 0.25  # MRR
    assert mean["recall@4"] == 0.5
    with pytest.raises(ValueError):
        mean_scores([])
