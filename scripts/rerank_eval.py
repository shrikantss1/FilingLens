"""Rerank the dense-search shortlist and score the result.

usage (from the repo root):
  rerank_eval.py [collection] [--depth 50] [--limit N] [--show K] [--no-filter]
                 [--reranker bge|qwen|qwen4b] [--instruction filing|default]
Default collection is md_1024, default reranker bge (bge-reranker-v2-m3). --reranker qwen uses
the instruction-aware Qwen3-Reranker (0.6B; qwen4b is the 4B model, loaded in bfloat16)
with the chosen instruction (see filinglens/rerank.py);
each combination has its own cache file and results file.

For each question: take the top <depth> chunks from dense search (with the
company/year/type filter unless --no-filter), score each chunk against the
question with the reranker, and save those scores to artifacts/rerank/. Scores
are cached per question. A rerun scores only what is missing, so asking for a
larger --depth later scores just the extra chunks.

Then, for several shortlist sizes N, the top N dense chunks are re-sorted by
reranker score and the first 20 are scored with the usual metrics, next to the
dense-only top 20. Dense-only here must match the "filtered" (or "corpus")
scope of evaluate.py. A question-by-question comparison shows how many
questions the reranker moved up or down.

--limit N uses only the first N questions (a quick trial; results are not saved).
--sample N --seed S scores a random sample of N questions, in random order, skipping those with no
evidence page in the dense shortlist (no reranker can change those). Scores are cached as they come,
so a run can be read early (see compare_rerankers.py) and continued later. Results cover the sample only.
--show K prints the dense and reranked top 5 for the first K questions.
"""
import argparse
import collections
import json
import statistics
import time

import torch

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, score_question
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.rerank import (DEFAULT_INSTRUCTION, FILING_INSTRUCTION, InstructReranker, load_reranker,
                               reorder, score_pairs)
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("collection", nargs="?", default="md_1024")
ap.add_argument("--depth", type=int, default=50)
ap.add_argument("--limit", type=int)
ap.add_argument("--sample", type=int)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--show", type=int, default=0)
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--reranker", choices=("bge", "qwen", "qwen4b"), default="bge")
ap.add_argument("--instruction", choices=("filing", "default"), default="filing")
args = ap.parse_args()

KS = (1, 3, 5, 10, 20)
SIZES = [n for n in (10, 20, 30, 50, 100) if n <= args.depth]
scope = "corpus" if args.no_filter else "filtered"
if args.reranker == "bge":
    model_id, suffix = config.RERANK_MODEL, ""
elif args.reranker == "qwen":
    model_id = f"{config.INSTRUCT_RERANK_MODEL} ({args.instruction} instruction)"
    suffix = f"_qwen-{args.instruction}"
else:
    model_id = f"{config.INSTRUCT_RERANK_MODEL_4B} ({args.instruction} instruction)"
    suffix = f"_qwen4b-{args.instruction}"
cache_path = config.RERANK_DIR / f"{args.collection}_{scope}{suffix}.json"
questions = config.questions()[: args.limit]
if args.sample:
    import random

    from filinglens.retrieve import pages_covered, search_or_everything
    _client, _embedder = make_client(), load_model()
    _vectors = _embedder.encode([q["question"] for q in questions], batch_size=16,
                                normalize_embeddings=True, show_progress_bar=False)
    informative = []
    for q, v in zip(questions, _vectors):
        flt = None if args.no_filter else to_qdrant_filter(parse_question(q["question"]))
        hits, _ = search_or_everything(_client, args.collection, v, flt, limit=args.depth)
        gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        if any(pages_covered(h) & gold for h in hits):
            informative.append(q)
    random.Random(args.seed).shuffle(informative)
    questions = informative[: args.sample]
    print(f"{len(informative)} of {len(config.questions())} questions have an evidence page in the dense "
          f"top {args.depth}; scoring a random sample of {len(questions)}", flush=True)

cache = {"model": model_id, "depth": args.depth, "questions": {}}
if cache_path.exists():
    cache = json.loads(cache_path.read_text())
    if cache["model"] != model_id:
        raise SystemExit(f"{cache_path} was made with another reranker. Delete it to start over.")
    cache["depth"] = max(cache["depth"], args.depth)


def has_all(qid):
    """True if this question's shortlist is already scored to the requested depth."""
    entry = cache["questions"].get(qid)
    return bool(entry) and (len(entry["candidates"]) >= args.depth or entry.get("exhausted", False))


todo = [q for q in questions if not has_all(q["financebench_id"])]

# --- 1. get reranker scores for the shortlist of every question not cached yet
if todo:
    client, embedder = make_client(), load_model()
    if args.reranker == "bge":
        reranker = load_reranker()
        rerank_texts = lambda question, texts: score_pairs(reranker, question, texts)
    else:
        if args.reranker == "qwen4b":
            reranker = InstructReranker(config.INSTRUCT_RERANK_MODEL_4B, dtype=torch.bfloat16)
        else:
            reranker = InstructReranker()
        instruction = FILING_INSTRUCTION if args.instruction == "filing" else DEFAULT_INSTRUCTION
        rerank_texts = lambda question, texts: reranker.score(question, texts, instruction)
    vectors = embedder.encode([q["question"] for q in todo], batch_size=16,
                              normalize_embeddings=True, show_progress_bar=False)
    from filinglens.retrieve import search_or_everything  # after the models, to keep the output tidy

    config.RERANK_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for i, (q, vector) in enumerate(zip(todo, vectors), 1):
        query_filter = None if args.no_filter else to_qdrant_filter(parse_question(q["question"]))
        hits, _ = search_or_everything(client, args.collection, vector, query_filter, limit=args.depth)
        entry = cache["questions"].get(q["financebench_id"], {"seconds": 0.0, "candidates": []})

        def key(doc, pages, dense):
            return (doc, tuple(pages), round(dense, 4))

        # Reuse stored reranker scores by matching chunks, not positions: chunks with
        # equal dense scores can swap places when a different number of results is asked for.
        stored = {key(c["doc"], c["pages"], c["dense"]): c for c in entry["candidates"]}
        fresh = [h for h in hits if key(h.payload["doc_name"], h.payload["pages"], h.score) not in stored]
        missing = len(stored) - (len(hits) - len(fresh))
        if missing > 2:  # a tie at the cut-off can drop one or two; more means the data changed
            raise SystemExit(f"cached shortlist for {q['financebench_id']} no longer matches the collection")
        t = time.time()
        scores = rerank_texts(q["question"], [h.payload["text"] for h in fresh]) if fresh else []
        entry["seconds"] += time.time() - t
        scored = {key(h.payload["doc_name"], h.payload["pages"], h.score): (h, sc) for h, sc in zip(fresh, scores)}
        candidates = []
        for h in hits:
            k = key(h.payload["doc_name"], h.payload["pages"], h.score)
            if k in stored:
                candidates.append({**stored[k], "dense": h.score})
            else:
                hit, sc = scored[k]
                candidates.append({"doc": hit.payload["doc_name"], "pages": hit.payload["pages"],
                                   "dense": hit.score, "rerank": sc, "labels": hit.payload["labels"],
                                   "snippet": " ".join(hit.payload["text"].split())[:110]})
        entry["candidates"] = candidates
        entry["exhausted"] = len(hits) < args.depth  # the filter leaves fewer chunks than asked for
        cache["questions"][q["financebench_id"]] = entry
        if i % 5 == 0 or i == len(todo):
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(cache_path)  # a reader never sees a half-written file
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
      f"reranker {model_id}\n")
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
    print(f"\nby question type (MRR, dense -> rerank top 20 / top {SIZES[-1]}):")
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

if not args.limit and not args.sample:
    out = config.RESULT_DIR / f"{args.collection}_rerank_{scope}{suffix}.json"
    out.write_text(json.dumps({"collection": args.collection, "scope": scope, "model": model_id,
                               "depth": args.depth, "summary": summary, "paired": paired}, indent=2))
    print(f"\nsaved {out.relative_to(config.ROOT)}")
