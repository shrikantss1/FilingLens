"""Score retrieval on all FinanceBench questions: Recall@k, Precision@k and MRR.

usage (from the repo root): evaluate.py [collection] [--hnsw-ef N] [--rescore on|off] [--oversampling X]
                            [--scopes corpus document filtered] [--tag TEXT]       default: baseline
By default it uses exact search, so the scores reflect the chunks and the embeddings, not HNSW.
--hnsw-ef N uses the approximate HNSW index instead, with search effort N; --rescore and --oversampling set
how a collection built with vector compression re-scores its best candidates. --scopes limits the scopes
scored and --tag is added to the output file name, so a run does not overwrite the exact-search results.
Two scopes are scored:
  corpus    search every chunk in the collection
  document  search only the filings that hold the evidence for that question
            (separates "found the wrong filing" from "found the wrong page")
  filtered  search only filings matching the company, year and filing type read
            out of the question text (filinglens/query_filter.py). If that finds
            nothing, search the whole collection instead.
MRR here only looks at the top 20 results, so a question whose first hit is
below rank 20 scores 0 for it.
Writes artifacts/results/<collection>[_<tag>].json with the score of every question.
"""
import argparse
import collections
import json

from qdrant_client import models

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, score_question
from filinglens.query_filter import allows, parse_question, to_qdrant_filter
from filinglens.retrieve import in_docs_filter, make_client, ranked_pages, search, search_or_everything

ap = argparse.ArgumentParser()
ap.add_argument("collection", nargs="?", default="baseline")
ap.add_argument("--hnsw-ef", type=int)
ap.add_argument("--rescore", choices=["on", "off"])
ap.add_argument("--oversampling", type=float, default=1.0)
ap.add_argument("--scopes", nargs="*", default=["corpus", "document", "filtered"])
ap.add_argument("--tag", default="")
args = ap.parse_args()
collection = args.collection
KS = (1, 3, 5, 10, 20)

search_params = None  # exact search
if args.hnsw_ef:
    quantization = (models.QuantizationSearchParams(ignore=False, rescore=args.rescore == "on",
                                                    oversampling=args.oversampling) if args.rescore else None)
    search_params = models.SearchParams(exact=False, hnsw_ef=args.hnsw_ef, quantization=quantization)

client = make_client()
questions = config.questions()
model = load_model()
vectors = model.encode([q["question"] for q in questions], batch_size=16,
                       normalize_embeddings=True, show_progress_bar=False)


def top_pages(vector, query_filter=None):
    """Top 20 chunks as page sets, best first, plus whether the filter matched nothing."""
    hits, fell_back = search_or_everything(
        client, collection, vector, query_filter, limit=max(KS), with_payload=["doc_name", "pages"],
        search_params=search_params)
    return ranked_pages(hits), fell_back


results = {"collection": collection, "model": config.EMBED_MODEL, "scopes": {}}
info = config.documents()
for scope in args.scopes:
    per_question, by_type = [], collections.defaultdict(list)
    filter_stats = collections.Counter()
    for q, vector in zip(questions, vectors):
        gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        if scope == "document":
            ranked, _ = top_pages(vector, in_docs_filter({d for d, _ in gold}))
        elif scope == "filtered":
            spec = parse_question(q["question"])
            query_filter = to_qdrant_filter(spec)
            filter_stats["has a filter"] += query_filter is not None
            filter_stats["evidence filing kept"] += all(allows(spec, info[d]) for d, _ in gold)
            ranked, fell_back = top_pages(vector, query_filter)
            filter_stats["empty, searched everything"] += fell_back
        else:
            ranked, _ = top_pages(vector)
        scores = score_question(ranked, gold, ks=KS)
        per_question.append({"id": q["financebench_id"], "type": q["question_type"], **scores})
        by_type[q["question_type"]].append(scores)
        by_type["ALL"].append(scores)
    results["scopes"][scope] = {
        "per_question": per_question,
        "mean": {t: mean_scores(rows) for t, rows in by_type.items()},
        "counts": {t: len(rows) for t, rows in by_type.items()},
    }

    print(f"\nscope: {scope}   ({len(questions)} questions)")
    print(f"{'question type':<20}{'n':>5}{'MRR':>7}"
          + "".join(f"{'R@' + str(k):>7}" for k in KS) + "".join(f"{'P@' + str(k):>7}" for k in (1, 5, 10)))
    for name in sorted(by_type, key=lambda n: (n == "ALL", n)):
        m = mean_scores(by_type[name])
        print(f"{name:<20}{len(by_type[name]):>5}{m['rr']:>7.3f}"
              + "".join(f"{m[f'recall@{k}']:>7.3f}" for k in KS)
              + "".join(f"{m[f'precision@{k}']:>7.3f}" for k in (1, 5, 10)))
    missed = sum(1 for s in per_question if s["rr"] == 0)
    print(f"questions with no evidence page in the top {max(KS)}: {missed}")
    if filter_stats:
        print("filter:", dict(filter_stats))

config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
suffix = f"_{args.tag}" if args.tag else ""
out = config.RESULT_DIR / f"{collection}{suffix}.json"
out.write_text(json.dumps(results, indent=2))
print(f"\nsaved {out.relative_to(config.ROOT)}")
