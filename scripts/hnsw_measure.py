"""Measure an HNSW index: how much of the exact search's top results it finds, and how fast.

usage (from the repo root): hnsw_measure.py COLLECTION [--ef 16 32 64 128 256 512] [--k 10 20] [--truth-key KEY] [--label TEXT]
                         [--rescore on|off] [--oversampling X]
Queries are the 150 FinanceBench question vectors plus 350 noisy copies of real chunk vectors (500 in all;
saved in artifacts/scale/queries.npz so every run uses the same ones). Each query is asked twice: with no
filter, and, for the 150 questions, with the company/year/type filter read from the question.
For each hnsw_ef value, queries run one after another and are timed (search only: no payload is returned).
ANN recall@k is the share of the exact search's top k that the index returns. The exact search is run once
per collection (exact=True) and used as the reference. With --truth-key the reference is saved under that key and
reused by later runs, which is right whenever the data is the same (index settings do not change exact results).
--label is stored with each row (for example the m and ef_construct the index was built with).
--rescore and --oversampling apply to a collection built with quantization: with --rescore on, the best
candidates found with the compressed vectors are re-scored against the original vectors (oversampling X means
X times as many candidates are re-scored); with --rescore off the compressed scores are final.
Appends to artifacts/results/phase4_sweeps.jsonl.
"""
import argparse
import json
import statistics
import time

import numpy as np
from qdrant_client import models

from filinglens import config
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("collection")
ap.add_argument("--ef", type=int, nargs="*", default=[16, 32, 64, 128, 256, 512])
ap.add_argument("--k", type=int, nargs="*", default=[10, 20])
ap.add_argument("--truth-key")
ap.add_argument("--label", default="")
ap.add_argument("--rescore", choices=["on", "off"])
ap.add_argument("--oversampling", type=float, default=1.0)
args = ap.parse_args()

questions = config.questions()
queries_file = config.ROOT / "artifacts" / "scale" / "queries.npz"
if not queries_file.exists():
    from filinglens.embed import load_model

    rng = np.random.default_rng(0)
    real = np.load(config.ROOT / "artifacts" / "scale" / "md_1024_24934_vectors.npy", mmap_mode="r")
    pick = np.asarray(real[rng.choice(len(real), 350, replace=False)])
    noisy = pick + rng.normal(0, 0.1 / np.sqrt(pick.shape[1]), pick.shape).astype(np.float32)
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    asked = load_model().encode([q["question"] for q in questions], batch_size=16, normalize_embeddings=True)
    np.savez(queries_file, questions=asked.astype(np.float32), chunks=noisy.astype(np.float32))
data = np.load(queries_file)
vectors = np.vstack([data["questions"], data["chunks"]])
filters = [to_qdrant_filter(parse_question(q["question"])) for q in questions] + [None] * len(data["chunks"])
client = make_client()
KMAX = max(args.k)


def run(vector, flt, **params):
    if args.rescore and not params.get("exact"):
        params["quantization"] = models.QuantizationSearchParams(
            ignore=False, rescore=args.rescore == "on", oversampling=args.oversampling)
    started = time.perf_counter()
    hits = client.query_points(args.collection, query=vector.tolist(), query_filter=flt, limit=KMAX,
                               with_payload=False, search_params=models.SearchParams(**params)).points
    return [h.id for h in hits], (time.perf_counter() - started) * 1000


def pctl(values, p):
    return float(np.percentile(values, p))


scopes = {"unfiltered": list(range(len(vectors))), "filtered": [i for i in range(len(questions)) if filters[i] is not None]}
rows = []
truth_file = config.ROOT / "artifacts" / "scale" / f"truth_{args.truth_key}.json" if args.truth_key else None
saved = json.loads(truth_file.read_text()) if truth_file and truth_file.exists() else {}
for scope, idx in scopes.items():
    if scope in saved:
        truth = {int(i): ids for i, ids in saved[scope].items()}
    else:
        truth = {i: run(vectors[i], None if scope == "unfiltered" else filters[i], exact=True)[0] for i in idx}
        saved[scope] = {str(i): ids for i, ids in truth.items()}
        if truth_file:
            truth_file.write_text(json.dumps(saved))
    for ef in args.ef:
        for i in idx[:20]:  # warm up
            run(vectors[i], None if scope == "unfiltered" else filters[i], hnsw_ef=ef)
        found, times = {}, []
        for i in idx:
            found[i], ms = run(vectors[i], None if scope == "unfiltered" else filters[i], hnsw_ef=ef)
            times.append(ms)
        row = {"collection": args.collection, "label": args.label, "scope": scope, "hnsw_ef": ef, "queries": len(idx),
               "p50_ms": round(pctl(times, 50), 1), "p95_ms": round(pctl(times, 95), 1), "p99_ms": round(pctl(times, 99), 1)}
        for k in args.k:
            recalls = [len(set(found[i][:k]) & set(truth[i][:k])) / len(truth[i][:k]) for i in idx if truth[i][:k]]
            row[f"recall@{k}"] = round(statistics.mean(recalls), 4)
        rows.append(row)
        print(json.dumps(row), flush=True)

path = config.RESULT_DIR / "phase4_sweeps.jsonl"
with open(path, "a") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
print(f"\nappended {len(rows)} rows to {path.relative_to(config.ROOT)}")
