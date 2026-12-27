"""How much of the shortlist does the reranker use? Recall@5 achieved against the best possible.

usage (from the repo root): recall_ceiling.py [collection]      default: md_1024
Reads the reranker scores cached by rerank_eval.py (filtered scope). For each
shortlist size N (the top N dense chunks):
  best possible   Recall@5 if a perfect reranker chose the 5 best chunks from the
                  shortlist (picked greedily to cover as many evidence pages as it can)
  achieved        Recall@5 of the actual reranker on the same shortlist
  any hit         share of questions with at least one evidence page in the shortlist
"""
import json
import sys

from filinglens import config
from filinglens.metrics import recall_at_k
from filinglens.rerank import reorder

collection = sys.argv[1] if len(sys.argv) > 1 else "md_1024"
cache = json.loads((config.RERANK_DIR / f"{collection}_filtered.json").read_text())
questions = config.questions()


def pages(chunk):
    return {(chunk["doc"], p) for p in chunk["pages"]}


def gold_of(q):
    return {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}


def best_possible(chunks, gold, k=5):
    """Greedily pick up to k chunks that cover the most evidence pages."""
    covered, pool = set(), list(chunks)
    for _ in range(k):
        pool.sort(key=lambda c: -len((pages(c) & gold) - covered))
        if not pool or not (pages(pool[0]) & gold) - covered:
            break
        covered |= pages(pool.pop(0)) & gold
    return len(covered) / len(gold)


print(f"{'shortlist':<11}{'best possible R@5':>19}{'achieved R@5':>14}{'any hit':>10}")
for n in (5, 10, 20, 30, 50, 100):
    if n > cache["depth"]:
        break
    best = achieved = anyhit = 0
    for q in questions:
        chunks = cache["questions"][q["financebench_id"]]["candidates"][:n]
        gold = gold_of(q)
        best += best_possible(chunks, gold)
        ranked = [chunks[i] for i in reorder([c["rerank"] for c in chunks])]
        achieved += recall_at_k([pages(c) for c in ranked], gold, 5)
        anyhit += any(pages(c) & gold for c in chunks)
    print(f"top {n:<7}{best / len(questions):>19.3f}{achieved / len(questions):>14.3f}{anyhit / len(questions):>10.3f}")
