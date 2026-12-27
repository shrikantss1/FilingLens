"""Compare the rerankers question by question, on identical shortlists.

usage (from the repo root): compare_rerankers.py [collection]      default: md_1024
Reads the caches written by rerank_eval.py for bge, qwen with the filing instruction and
qwen with the default instruction (filtered scope), and for the 4B model if its cache exists.
If the 4B cache holds only some questions (a sample or a run still in progress), every
reranker is compared on exactly those questions. For shortlists of the top 20 and 30
dense chunks, each reranker orders the same chunks, and the script prints MRR and
Recall@5, then how many questions one reranker ranks higher than another, with a rough
two-sided sign test (p). The table rows should equal those printed by rerank_eval.py.
"""
import json
import math
import sys

from filinglens import config
from filinglens.metrics import recall_at_k, reciprocal_rank
from filinglens.rerank import reorder

collection = sys.argv[1] if len(sys.argv) > 1 else "md_1024"
NAMES = {"bge": "", "qwen filing": "_qwen-filing", "qwen default": "_qwen-default"}
if (config.RERANK_DIR / f"{collection}_filtered_qwen4b-filing.json").exists():
    NAMES["qwen 4B filing"] = "_qwen4b-filing"
caches = {n: json.loads((config.RERANK_DIR / f"{collection}_filtered{sfx}.json").read_text())["questions"]
          for n, sfx in NAMES.items()}
questions = config.questions()
if "qwen 4B filing" in NAMES:
    questions = [q for q in questions if q["financebench_id"] in caches["qwen 4B filing"]]
    print(f"{len(questions)} questions scored by the 4B model; all rerankers compared on these")


def key(c):
    return (c["doc"], tuple(c["pages"]), round(c["dense"], 4))


def pages(c):
    return {(c["doc"], p) for p in c["pages"]}


def scores(n_chunks, name, qid, shortlist):
    """The named reranker's score for each chunk of the shortlist (matched by chunk, not position)."""
    by_key = {key(c): c["rerank"] for c in caches[name][qid]["candidates"]}
    return [by_key.get(key(c), float("-inf")) for c in shortlist]


def sign_test(up, down):
    n = up + down
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(max(up, down), n + 1)) / 2 ** n) if n else 1.0


for n in (20, 30):
    results = {name: {"rr": [], "r5": []} for name in NAMES}
    for q in questions:
        qid = q["financebench_id"]
        gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        shortlist = caches["qwen filing"][qid]["candidates"][:n]  # the same chunks for every reranker
        for name in NAMES:
            order = reorder(scores(n, name, qid, shortlist))
            ranked = [pages(shortlist[i]) for i in order]
            results[name]["rr"].append(reciprocal_rank(ranked[:20], gold))
            results[name]["r5"].append(recall_at_k(ranked, gold, 5))
    print(f"\nshortlist of {n}, {len(questions)} questions")
    print(f"{'':<14}{'MRR':>7}{'Recall@5':>10}")
    for name, r in results.items():
        print(f"{name:<14}{sum(r['rr']) / len(questions):>7.3f}{sum(r['r5']) / len(questions):>10.3f}")
    pairs = [("qwen filing", "bge"), ("qwen default", "bge"), ("qwen filing", "qwen default")]
    if "qwen 4B filing" in NAMES:
        pairs += [("qwen 4B filing", "qwen filing"), ("qwen 4B filing", "bge")]
    for a, b in pairs:
        up = sum(x > y for x, y in zip(results[a]["rr"], results[b]["rr"]))
        down = sum(x < y for x, y in zip(results[a]["rr"], results[b]["rr"]))
        print(f"  {a} against {b}: {up} ranked higher, {down} lower, {len(questions) - up - down} the same "
              f"(sign test p = {sign_test(up, down):.4f})")
