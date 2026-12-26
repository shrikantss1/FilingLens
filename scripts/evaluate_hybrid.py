"""Compare dense, keyword (BM25) and hybrid search on all 150 questions.

usage (from the repo root): evaluate_hybrid.py [collection] [--prefetch 100]
Default collection is hy_md_1024 (make it with add_sparse.py).

Each mode is scored with and without the company/year/type filter. The usual
metrics use the top 20 results, so they compare with the earlier tables. Because
a reranker works on a longer shortlist, Recall@50 and the number of questions
with no evidence page in the top 50 are reported too: they show how much a
reranker could still reach.
"""
import argparse
import collections
import json

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, recall_at_k, score_question
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.retrieve import make_client, ranked_pages, search_hybrid_or_everything

ap = argparse.ArgumentParser()
ap.add_argument("collection", nargs="?", default="hy_md_1024")
ap.add_argument("--prefetch", type=int, default=100)
args = ap.parse_args()

KS, MODES = (1, 3, 5, 10, 20), ("dense", "bm25", "hybrid")
client, embedder = make_client(), load_model()
questions = config.questions()
vectors = embedder.encode([q["question"] for q in questions], batch_size=16,
                          normalize_embeddings=True, show_progress_bar=False)

results = {"collection": args.collection, "prefetch": args.prefetch, "scopes": {}}
for scope in ("filtered", "corpus"):
    rows = {m: [] for m in MODES}
    extra = {m: [] for m in MODES}
    for q, vector in zip(questions, vectors):
        gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        query_filter = to_qdrant_filter(parse_question(q["question"])) if scope == "filtered" else None
        for mode in MODES:
            hits, _ = search_hybrid_or_everything(
                client, args.collection, vector, q["question"], query_filter, mode=mode,
                limit=50, prefetch=args.prefetch, with_payload=["doc_name", "pages"])
            ranked = ranked_pages(hits)
            rows[mode].append(score_question(ranked[:20], gold, ks=KS))
            extra[mode].append({"recall@50": recall_at_k(ranked, gold, 50),
                                "hit@50": any(p & gold for p in ranked)})
    summary = {}
    print(f"\nscope: {scope}   ({len(questions)} questions, collection {args.collection})")
    print(f"{'':<8}{'MRR':>7}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'R@20':>7}{'R@50':>7}{'no hit@20':>11}{'no hit@50':>11}")
    for mode in MODES:
        m = mean_scores(rows[mode])
        no20 = sum(s["recall@20"] == 0 for s in rows[mode])
        no50 = sum(not e["hit@50"] for e in extra[mode])
        r50 = sum(e["recall@50"] for e in extra[mode]) / len(questions)
        summary[mode] = {**m, "recall@50": r50, "no_hit@20": no20, "no_hit@50": no50}
        print(f"{mode:<8}{m['rr']:>7.3f}{m['recall@1']:>7.3f}{m['recall@5']:>7.3f}{m['recall@10']:>7.3f}"
              f"{m['recall@20']:>7.3f}{r50:>7.3f}{no20:>11}{no50:>11}")
    paired = {}
    for mode in ("bm25", "hybrid"):
        up = sum(a["rr"] > b["rr"] for a, b in zip(rows[mode], rows["dense"]))
        down = sum(a["rr"] < b["rr"] for a, b in zip(rows[mode], rows["dense"]))
        paired[mode] = {"higher": up, "lower": down, "unchanged": len(questions) - up - down}
        print(f"  {mode} against dense, reciprocal rank: {up} higher, {down} lower, {len(questions) - up - down} unchanged")
    by_type = collections.defaultdict(dict)
    for t in ("domain-relevant", "metrics-generated", "novel-generated"):
        idx = [i for i, q in enumerate(questions) if q["question_type"] == t]
        for mode in MODES:
            by_type[t][mode] = sum(rows[mode][i]["rr"] for i in idx) / len(idx)
        print(f"  {t:<19}MRR " + "  ".join(f"{m} {by_type[t][m]:.3f}" for m in MODES))
    results["scopes"][scope] = {"summary": summary, "paired": paired, "mrr_by_type": by_type}

out = config.RESULT_DIR / f"{args.collection}_hybrid.json"
out.write_text(json.dumps(results, indent=2))
print(f"\nsaved {out.relative_to(config.ROOT)}")
