"""Experiment D: does ANN recall hold when a lot of new vectors are added to an index that already exists?

usage (from the repo root): upsert_experiment.py [--base 100000] [--add 100000] [--quant none|scalar] [--batch 1000]
Builds an index on the first --base vectors of artifacts/scale/md_1024_<base+add>_vectors.npy (make it with
scale_vectors.py), switches indexing back to Qdrant's default threshold (20,000 KB, about 5,000 vectors), then
adds the next --add vectors in batches, the way a burst of new filings would arrive. New points first land in
an unindexed segment that is searched in full, and the optimizer indexes and merges segments in the background.
Right after the last batch, and then every 10 seconds until the collection is green and fully indexed, it
measures ANN recall@10 and @20 against exact search on all the data, p50/p95 latency, segments and how many
vectors are indexed. Synthetic data (see scale_vectors.py). The collection is deleted at the end.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time

import numpy as np
from qdrant_client import models

from filinglens import config
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=int, default=100_000)
ap.add_argument("--add", type=int, default=100_000)
ap.add_argument("--quant", default="none", choices=["none", "scalar"])
ap.add_argument("--batch", type=int, default=1000)
args = ap.parse_args()

total = args.base + args.add
path = config.ROOT / "artifacts" / "scale" / f"md_1024_{total}_vectors.npy"
vectors, meta = np.load(path, mmap_mode="r"), json.load(open(str(path).replace("_vectors.npy", "_meta.json")))
name = f"up_{args.quant}_{args.base}_{args.add}"
client = make_client()
queries = np.vstack([np.load(config.ROOT / "artifacts" / "scale" / "queries.npz")[k] for k in ("questions", "chunks")])
params = models.SearchParams(exact=False, hnsw_ef=64, quantization=models.QuantizationSearchParams(
    ignore=False, rescore=True, oversampling=1.0) if args.quant != "none" else None)

print(f"building the base index on {args.base} vectors ({args.quant})", flush=True)
done = subprocess.run([sys.executable, "scripts/hnsw_build.py", name, str(path), "--limit", str(args.base),
                       "--quant", args.quant], capture_output=True, text=True)
if done.returncode:
    raise SystemExit(done.stderr[-800:])
print(next(line for line in done.stdout.splitlines() if line.startswith("{")), flush=True)
client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=20_000))


def measure(truth=None):
    """(recall@10, recall@20, p50, p95, truth). If truth is None, the exact results are computed."""
    exact = truth is None
    found, times = [], []
    for v in queries:
        started = time.perf_counter()
        hits = client.query_points(name, query=v.tolist(), limit=20, with_payload=False,
                                   search_params=models.SearchParams(exact=True) if exact else params).points
        times.append((time.perf_counter() - started) * 1000)
        found.append([h.id for h in hits])
    if exact:
        return None, None, None, None, found
    r10 = statistics.mean(len(set(f[:10]) & set(t[:10])) / 10 for f, t in zip(found, truth))
    r20 = statistics.mean(len(set(f) & set(t)) / 20 for f, t in zip(found, truth))
    return r10, r20, float(np.percentile(times, 50)), float(np.percentile(times, 95)), None


def state():
    info = client.get_collection(name)
    return info.status.value, info.segments_count, info.points_count, info.indexed_vectors_count or 0


started = time.time()
for start in range(args.base, total, args.batch):
    chunk = np.asarray(vectors[start:start + args.batch])
    client.upsert(name, models.Batch(ids=list(range(start, start + len(chunk))), vectors=chunk.tolist(),
                                     payloads=[meta["payloads"][meta["parents"][i]] for i in range(start, start + len(chunk))]), wait=True)
print(f"added {args.add} vectors in {time.time() - started:.0f}s", flush=True)

_, _, _, _, truth = measure()  # exact results on all the data, once
rows, t0 = [], time.time()
while True:
    status, segments, points, indexed = state()
    r10, r20, p50, p95, _ = measure(truth)
    row = {"seconds_after_last_batch": round(time.time() - t0), "status": status, "segments": segments, "points": points,
           "indexed": indexed, "recall@10": round(r10, 4), "recall@20": round(r20, 4), "p50_ms": round(p50, 1), "p95_ms": round(p95, 1)}
    rows.append(row)
    print(json.dumps(row), flush=True)
    if status == "green" and indexed >= points * 0.999:
        break
    if time.time() - t0 > 1800:
        print("stopped waiting after 30 minutes", flush=True)
        break
    time.sleep(10)
with open(config.RESULT_DIR / "phase4_upserts.jsonl", "a") as f:
    f.write(json.dumps({"quant": args.quant, "base": args.base, "added": args.add, "rows": rows}) + "\n")
client.delete_collection(name)
