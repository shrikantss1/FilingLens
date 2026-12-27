"""Build one Qdrant collection from a vector file with chosen HNSW settings, and time it.

usage (from the repo root):
  hnsw_build.py NAME VECTORS.npy [--m 16] [--ef-construct 128] [--limit N] [--quant none|scalar|binary|product16|product32]
VECTORS.npy is a file made by scale_vectors.py (its _meta.json sits beside it). The collection NAME is
recreated. Vectors are uploaded with indexing switched off, then indexing is switched on and the script waits
until the index is built. It reports upload time, index build time, segments, and the memory the Qdrant
container uses before and after (a rough figure: it includes cached disk pages). Each run is appended to
artifacts/results/phase4_builds.jsonl.
--quant compresses the vectors held in memory for searching: scalar (8 bits per number, 4 times smaller),
binary (1 bit per number, 32 times smaller) or product (16 or 32 times smaller). The original vectors are kept,
so searches can re-score their best candidates against them.
"""
import argparse
import json
import subprocess
import time

import numpy as np
from qdrant_client import models

from filinglens import config
from filinglens.retrieve import make_client
from filinglens.store import QUANTIZATION_KINDS, quantization_config

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("vectors")
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--ef-construct", type=int, default=128)
ap.add_argument("--limit", type=int)
ap.add_argument("--quant", default="none", choices=list(QUANTIZATION_KINDS))
args = ap.parse_args()



def container_memory_gb():
    out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "filinglens-qdrant-1"],
                         capture_output=True, text=True).stdout.split("/")[0].strip()
    value = float(out[:-3]) if out.endswith(("MiB", "GiB", "KiB")) else float(out.rstrip("B"))
    return value / 1024 if out.endswith("MiB") else value if out.endswith("GiB") else value / 1024 / 1024


vectors = np.load(args.vectors, mmap_mode="r")
meta = json.load(open(args.vectors.replace("_vectors.npy", "_meta.json")))
n = min(args.limit or len(vectors), len(vectors))
client = make_client()
if client.collection_exists(args.name):
    client.delete_collection(args.name)
client.create_collection(
    args.name,
    vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
    hnsw_config=models.HnswConfigDiff(m=args.m, ef_construct=args.ef_construct),
    optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),  # no indexing while uploading
    quantization_config=quantization_config(args.quant),
)
for field, kind in [("company", "keyword"), ("doc_period", "integer"), ("doc_type", "keyword")]:
    client.create_payload_index(args.name, field, field_schema=kind)  # before the index, so it can use them

memory_before = container_memory_gb()
started = time.time()
for start in range(0, n, 1000):
    chunk = np.asarray(vectors[start:start + 1000])
    client.upsert(args.name, models.Batch(
        ids=list(range(start, start + len(chunk))), vectors=chunk.tolist(),
        payloads=[meta["payloads"][meta["parents"][i]] for i in range(start, start + len(chunk))]), wait=True)
upload_seconds = time.time() - started
print(f"uploaded {n} vectors in {upload_seconds:.0f}s", flush=True)

client.update_collection(args.name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))
started = time.time()
while True:
    info = client.get_collection(args.name)
    if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= n * 0.999:
        break
    if time.time() - started > 3 * 3600:
        raise SystemExit("index did not finish within 3 hours")
    time.sleep(2)
index_seconds = time.time() - started
memory_after = container_memory_gb()
disk = subprocess.run(["du", "-sk", str(config.ROOT / "qdrant_storage" / "collections" / args.name)],
                      capture_output=True, text=True).stdout.split()
row = {"name": args.name, "n": n, "m": args.m, "ef_construct": args.ef_construct, "quant": args.quant,
       "disk_mb": round(int(disk[0]) / 1024) if disk else None,
       "upload_s": round(upload_seconds, 1), "index_s": round(index_seconds, 1), "segments": info.segments_count,
       "indexed": info.indexed_vectors_count, "memory_gb_before": round(memory_before, 2),
       "memory_gb_after": round(memory_after, 2), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
print(json.dumps(row))
path = config.RESULT_DIR / "phase4_builds.jsonl"
path.parent.mkdir(parents=True, exist_ok=True)
with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")
