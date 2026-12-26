"""Rerank the dense-search shortlist and score the result.

usage (from the repo root):
  rerank_eval.py [collection] [--depth 50] [--limit N] [--show K] [--no-filter]
Default collection is md_1024.

For each question: take the top <depth> chunks from dense search (with the
company/year/type filter unless --no-filter), score each chunk against the
question with the reranker, and save those scores to artifacts/rerank/. Scores
are cached per question, so a rerun only does the missing questions.

Then, for several shortlist sizes N, the top N dense chunks are re-sorted by
reranker score and the first 20 are scored with the usual metrics, next to the
dense-only top 20. Dense-only here must match the "filtered" (or "corpus")
scope of evaluate.py. A question-by-question comparison shows how many
questions the reranker moved up or down.

--limit N uses only the first N questions (a quick trial; results are not saved).
--show K prints the dense and reranked top 5 for the first K questions.
"""
import argparse
import collections
import json
import statistics
import time

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, score_question
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.rerank import load_reranker, reorder, score_pairs
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("collection", nargs="?", default="md_1024")
ap.add_argument("--depth", type=int, default=50)
ap.add_argument("--limit", type=int)
ap.add_argument("--show", type=int, default=0)
ap.add_argument("--no-filter", action="store_true")
args = ap.parse_args()

KS = (1, 3, 5, 10, 20)
SIZES = [n for n in (10, 20, 30, 50, 100) if n <= args.depth]
scope = "corpus" if args.no_filter else "filtered"
cache_path = config.RERANK_DIR / f"{args.collection}_{scope}.json"
questions = config.questions()[: args.limit]

cache = {"model": config.RERANK_MODEL, "depth": args.depth, "questions": {}}
if cache_path.exists():
    cache = json.loads(cache_path.read_text())
    if cache["model"] != config.RERANK_MODEL or cache["depth"] != args.depth:
        raise SystemExit(f"{cache_path} was made with another model or depth. Delete it to start over.")
todo = [q for q in questions if q["financebench_id"] not in cache["questions"]]

# --- 1. get reranker scores for the shortlist of every question not cached yet
if todo:
    client, embedder, reranker = make_client(), load_model(), load_reranker()
    vectors = embedder.encode([q["question"] for q in todo], batch_size=16,
                              normalize_embeddings=True, show_progress_bar=False)
    from filinglens.retrieve import search_or_everything  # after the models, to keep the output tidy

    config.RERANK_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for i, (q, vector) in enumerate(zip(todo, vectors), 1):
        query_filter = None if args.no_filter else to_qdrant_filter(parse_question(q["question"]))
        hits, _ = search_or_everything(client, args.collection, vector, query_filter, limit=args.depth)
        t = time.time()
        scores = score_pairs(reranker, q["question"], [h.payload["text"] for h in hits])
        cache["questions"][q["financebench_id"]] = {
            "seconds": time.time() - t,
            "candidates": [
                {"doc": h.payload["doc_name"], "pages": h.payload["pages"], "dense": h.score,
                 "rerank": s, "labels": h.payload["labels"],
                 "snippet": " ".join(h.payload["text"].split())[:110]}
                for h, s in zip(hits, scores)],
        }
        if i % 5 == 0 or i == len(todo):
            cache_path.write_text(json.dumps(cache))
            done, rate = i, i / (time.time() - started)
            print(f"scored {done}/{len(todo)} questions ({rate * 60:.1f} per minute)", flush=True)

# --- 2. score dense-only and reranked orderings
def pages(c):
    return {(c["doc"], p) for p in c["pages"]}


def gold_of(q):
    return {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}


def top20_dense(cands):
    return cands[:20]


def top20_reranked(cands, n):
    shortlist = cands[:n]
    return [shortlist[i] for i in reorder([c["rerank"] for c in shortlist])][:20]


def score(q, ordering):
    return score_question([pages(c) for c in ordering], gold_of(q), ks=KS)


rows = {"dense": []}
rows.update({f"rerank top {n}": [] for n in SIZES})
for q in questions:
    cands = cache["questions"][q["financebench_id"]]["candidates"]
    rows["dense"].append(score(q, top20_dense(cands)))
    for n in SIZES:
        rows[f"rerank top {n}"].append(score(q, top20_reranked(cands, n)))

print(f"\n{len(questions)} questions, collection {args.collection}, scope {scope}, "
      f"reranker {config.RERANK_MODEL}\n")
print(f"{'':<16}{'MRR':>7}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'R@10':>7}{'R@20':>7}{'P@1':>7}{'no hit':>8}")
summary = {}
for name, scores in rows.items():
    m = mean_scores(scores)
    summary[name] = {**m, "no_hit": sum(s["rr"] == 0 for s in scores)}
    print(f"{name:<16}{m['rr']:>7.3f}{m['recall@1']:>7.3f}{m['recall@3']:>7.3f}{m['recall@5']:>7.3f}"
          f"{m['recall@10']:>7.3f}{m['recall@20']:>7.3f}{m['precision@1']:>7.3f}{summary[name]['no_hit']:>8}")

print("\nquestion by question, reciprocal rank versus dense-only (higher / lower / unchanged):")
paired = {}
for name in list(rows)[1:]:
    up = sum(r["rr"] > d["rr"] for r, d in zip(rows[name], rows["dense"]))
    down = sum(r["rr"] < d["rr"] for r, d in zip(rows[name], rows["dense"]))
    paired[name] = {"higher": up, "lower": down, "unchanged": len(questions) - up - down}
    print(f"  {name:<16}{up:>4} higher {down:>4} lower {len(questions) - up - down:>4} unchanged")

if len(questions) >= 100:
    print("\nby question type (MRR, dense -> rerank top 20 / top 50):")
    for t in ("domain-relevant", "metrics-generated", "novel-generated"):
        idx = [i for i, q in enumerate(questions) if q["question_type"] == t]
        mrr = lambda name: statistics.mean(rows[name][i]["rr"] for i in idx)
        last = f"rerank top {SIZES[-1]}"
        print(f"  {t:<19}{mrr('dense'):.3f} -> {mrr('rerank top 20'):.3f} / {mrr(last):.3f}")

secs = [cache["questions"][q["financebench_id"]]["seconds"] for q in questions]
print(f"\nreranking {args.depth} chunks took a median {statistics.median(secs):.1f}s per question "
      f"(max {max(secs):.1f}s)")

for q in questions[: args.show]:
    cands = cache["questions"][q["financebench_id"]]["candidates"]
    gold = gold_of(q)
    print(f"\n--- {q['financebench_id'][-5:]} {q['question'][:140]}\n    evidence {sorted(gold)}")
    for title, ordering in (("dense", cands[:5]), ("reranked", top20_reranked(cands, args.depth)[:5])):
        print(f"  {title}:")
        for c in ordering:
            hit = "HIT " if pages(c) & gold else "    "
            print(f"   {hit}{c['doc']} p{c['pages']} {c['labels']} rerank {c['rerank']:.2f} | {c['snippet'][:80]}")

if not args.limit:
    out = config.RESULT_DIR / f"{args.collection}_rerank_{scope}.json"
    out.write_text(json.dumps({"collection": args.collection, "scope": scope, "model": config.RERANK_MODEL,
                               "depth": args.depth, "summary": summary, "paired": paired}, indent=2))
    print(f"\nsaved {out.relative_to(config.ROOT)}")
