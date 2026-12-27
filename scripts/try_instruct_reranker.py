"""Trial of the instruction-aware reranker (Qwen3-Reranker-0.6B) against the current one.

usage (from the repo root): try_instruct_reranker.py [--questions 20] [--depth 30]
1. Sanity check: the model card's example must score the matching pairs far above the mismatched ones.
2. On the first N questions, take the filtered dense top <depth> chunks from md_1024 and order them by
   - dense similarity,
   - the current reranker (bge-reranker-v2-m3, scores cached by rerank_eval.py),
   - the Qwen reranker with its default instruction,
   - the Qwen reranker with an instruction written for SEC filings (rerank.FILING_INSTRUCTION).
   Then print the usual metrics for the top 20 and the top <depth> as shortlists, plus speed.
A short trial, not a result: with 20 questions the scores are very noisy.
"""
import argparse
import json
import time

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, score_question
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.rerank import DEFAULT_INSTRUCTION, FILING_INSTRUCTION, InstructReranker, reorder
from filinglens.retrieve import make_client, pages_covered, search_or_everything

ap = argparse.ArgumentParser()
ap.add_argument("--questions", type=int, default=20)
ap.add_argument("--depth", type=int, default=30)
args = ap.parse_args()
KS = (1, 3, 5, 10, 20)

qwen = InstructReranker()
print("sanity check (model card example), probability of yes:")
queries = ["What is the capital of China?", "Explain gravity"]
docs = ["The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other and gives weight to physical objects."]
for q in queries:
    print(f"  {q:<32}", [round(s, 3) for s in qwen.score(q, docs, DEFAULT_INSTRUCTION)], "(first = Beijing, second = gravity)")

cache = json.loads((config.RERANK_DIR / "md_1024_filtered.json").read_text())["questions"]
client, embedder = make_client(), load_model()
questions = config.questions()[: args.questions]
vectors = embedder.encode([q["question"] for q in questions], batch_size=16, normalize_embeddings=True,
                          show_progress_bar=False)


def key(doc, pages, dense):
    return (doc, tuple(pages), round(dense, 4))


orders = {name: [] for name in ("dense", "bge (current)", "qwen default instruction", "qwen filing instruction")}
seconds = {"qwen default instruction": [], "qwen filing instruction": []}
for q, vector in zip(questions, vectors):
    flt = to_qdrant_filter(parse_question(q["question"]))
    hits, _ = search_or_everything(client, "md_1024", vector, flt, limit=args.depth)
    stored = {key(c["doc"], c["pages"], c["dense"]): c["rerank"] for c in cache[q["financebench_id"]]["candidates"]}
    bge = [stored.get(key(h.payload["doc_name"], h.payload["pages"], h.score), float("-inf")) for h in hits]
    texts = [h.payload["text"] for h in hits]
    scored = {}
    for name, instruction in (("qwen default instruction", DEFAULT_INSTRUCTION),
                              ("qwen filing instruction", FILING_INSTRUCTION)):
        t = time.time()
        scored[name] = qwen.score(q["question"], texts, instruction)
        seconds[name].append(time.time() - t)
    gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
    in_dense_order = [pages_covered(h) for h in hits]
    for name, scores in (("dense", None), ("bge (current)", bge), *scored.items()):
        orders[name].append((gold, in_dense_order, scores))

for n in (20, args.depth):
    print(f"\nshortlist of {n}: the top {n} dense chunks, reordered, first 20 scored ({len(questions)} questions)")
    print(f"{'':<26}{'MRR':>7}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'R@10':>7}{'no hit':>8}")
    for name, rows in orders.items():
        per_q = []
        for gold, in_dense_order, scores in rows:
            shortlist = in_dense_order[:n]
            order = range(len(shortlist)) if scores is None else reorder(scores[:n])
            per_q.append(score_question([shortlist[i] for i in order][:20], gold, ks=KS))
        m = mean_scores(per_q)
        print(f"{name:<26}{m['rr']:>7.3f}{m['recall@1']:>7.3f}{m['recall@3']:>7.3f}{m['recall@5']:>7.3f}"
              f"{m['recall@10']:>7.3f}{sum(s['rr'] == 0 for s in per_q):>8}")
for name, secs in seconds.items():
    print(f"{name}: median {sorted(secs)[len(secs) // 2]:.1f}s per question for {args.depth} chunks")
