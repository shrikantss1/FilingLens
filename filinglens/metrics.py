"""Retrieval metrics at page level.

A ranked result is a list, best first, with one entry per retrieved chunk. Each
entry is the set of (doc_name, page) pairs that chunk covers. Gold is the set of
(doc_name, page) pairs that hold the evidence for the question.

Matching on pages, not chunk IDs, keeps the labels valid when chunking changes.
"""

Page = tuple[str, int]


def _check(gold: set[Page], k: int | None = None) -> None:
    if not gold:
        raise ValueError("gold must contain at least one page")
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")


def recall_at_k(ranked: list[set[Page]], gold: set[Page], k: int) -> float:
    """Share of the evidence pages covered by the top k chunks."""
    _check(gold, k)
    covered: set[Page] = set()
    for pages in ranked[:k]:
        covered |= pages
    return len(covered & gold) / len(gold)


def precision_at_k(ranked: list[set[Page]], gold: set[Page], k: int) -> float:
    """Share of the top k chunks that touch an evidence page.

    Always divides by k, so returning fewer than k chunks lowers the score.
    """
    _check(gold, k)
    return sum(1 for pages in ranked[:k] if pages & gold) / k


def reciprocal_rank(ranked: list[set[Page]], gold: set[Page]) -> float:
    """1 / rank of the first chunk that touches an evidence page, or 0 if none."""
    _check(gold)
    for rank, pages in enumerate(ranked, start=1):
        if pages & gold:
            return 1 / rank
    return 0.0


def score_question(
    ranked: list[set[Page]], gold: set[Page], ks: tuple[int, ...] = (1, 3, 5, 10)
) -> dict[str, float]:
    """All metrics for one question. Average these over questions for MRR."""
    scores = {f"recall@{k}": recall_at_k(ranked, gold, k) for k in ks}
    scores |= {f"precision@{k}": precision_at_k(ranked, gold, k) for k in ks}
    scores["rr"] = reciprocal_rank(ranked, gold)
    return scores


def mean_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    """Average per-question scores. The mean of `rr` is MRR."""
    if not rows:
        raise ValueError("no scores to average")
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
