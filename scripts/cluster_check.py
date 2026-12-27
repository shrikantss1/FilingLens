"""Check that a cluster collection gives the same answers as a direct calculation on the vector file.

usage (from the repo root): cluster_check.py COLLECTION [--vectors artifacts/scale/md_1024_200000_vectors.npy] [--route]
For each of the 500 saved queries (150 question vectors and 350 noisy chunk copies) the exact top 20 is computed
with numpy over all the vectors, and the cluster is asked for the same with exact search. A query passes if the
cluster's 20 results have the same similarity scores, rank by rank, as numpy's (ties may come in a different order).
The same is done for the 149 questions that have a metadata filter, with the filter applied. With --route, on a
collection with custom sharding, a filtered search names the company's shard key, so it touches one shard.
"""
import argparse
import json
import time

import numpy as np
from qdrant_client import models

from filinglens import config
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.retrieve import make_cluster_client

ap = argparse.ArgumentParser()
ap.add_argument("collection")
ap.add_argument("--vectors", default="artifacts/scale/md_1024_200000_vectors.npy")
ap.add_argument("--route", action="store_true")
args = ap.parse_args()

V = np.load(args.vectors)
meta = json.load(open(args.vectors.replace("_vectors.npy", "_meta.json")))
payloads = [meta["payloads"][p] for p in meta["parents"]]
company = np.array([p["company"] for p in payloads])
year = np.array([p["doc_period"] for p in payloads])
doc_type = np.array([p["doc_type"] for p in payloads])
data = np.load(config.ROOT / "artifacts" / "scale" / "queries.npz")
queries = np.vstack([data["questions"], data["chunks"]])
questions = config.questions()
client = make_cluster_client()
exact = models.SearchParams(exact=True)


def mask_for(spec):
    mask = np.ones(len(V), dtype=bool)
    if spec["companies"]:
        mask &= np.isin(company, sorted(spec["companies"]))
    if spec["years"]:
        mask &= np.isin(year, sorted(spec["years"]))
    if spec["doc_types"]:
        mask &= np.isin(doc_type, sorted(spec["doc_types"]))
    return mask


def top20(scores, mask=None):
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    idx = np.argpartition(-scores, 20)[:20]
    idx = idx[np.argsort(-scores[idx])]
    return [(i, scores[i]) for i in idx if scores[i] > -np.inf]


def same_scores(found_ids, q, expected):
    got = sorted((float(V[i] @ q) for i in found_ids), reverse=True)
    want = [float(s) for _, s in expected]
    return len(got) == len(want) and all(abs(a - b) < 1e-5 for a, b in zip(got, want))


def check(label, items):
    passed, started = 0, time.time()
    for q, flt, selector, mask in items:
        hits = client.query_points(args.collection, query=q.tolist(), query_filter=flt, limit=20, with_payload=False,
                                   search_params=exact, shard_key_selector=selector).points
        passed += same_scores([h.id for h in hits], q, top20(V @ q, mask))
    print(f"{label}: {passed} of {len(items)} queries return the same top 20 as numpy ({time.time() - started:.0f}s)")
    return passed == len(items)


unfiltered = [(q, None, None, None) for q in queries]
filtered = []
for q, text in zip(queries[:len(questions)], [x["question"] for x in questions]):
    spec = parse_question(text)
    flt = to_qdrant_filter(spec)
    if flt is None:
        continue
    selector = sorted(spec["companies"]) if args.route and spec["companies"] else None
    filtered.append((q, flt, selector, mask_for(spec)))

ok = check("no filter", unfiltered)
ok = check("with the metadata filter" + (" and the company's shard key" if args.route else ""), filtered) and ok
print("ALL PASS" if ok else "SOME QUERIES DIFFER")
