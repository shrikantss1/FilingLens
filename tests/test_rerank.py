from filinglens.rerank import reorder


def test_reorder_puts_highest_score_first():
    assert reorder([0.1, 2.0, -1.0, 0.5]) == [1, 3, 0, 2]


def test_reorder_keeps_original_order_for_ties():
    assert reorder([1.0, 1.0, 2.0, 1.0]) == [2, 0, 1, 3]


def test_reorder_empty():
    assert reorder([]) == []
