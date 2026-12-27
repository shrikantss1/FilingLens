"""Make a file of N vectors for index timing tests: all the real vectors of a collection, then synthetic ones.

usage (from the repo root): scale_vectors.py SOURCE N [--seed 0]          e.g. scale_vectors.py md_1024 100000
Reads every vector of SOURCE (and its company, doc_period and doc_type). If N is larger, adds synthetic vectors,
each a random blend of two real ones plus a little noise (about 0.1 of a unit vector), normalised. That keeps them
near the real data, but they are made up: use them for build time, memory and speed, not for retrieval quality.
Writes artifacts/scale/<SOURCE>_<N>_vectors.npy (float32) and _meta.json (the payload of each vector's parent).
"""
import argparse
import json

import numpy as np

from filinglens import config
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("n", type=int)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

client = make_client()
vectors, meta, offset = [], [], None
while True:
    points, offset = client.scroll(args.source, limit=1000, offset=offset, with_vectors=True,
                                   with_payload=["company", "doc_period", "doc_type"])
    vectors += [p.vector for p in points]
    meta += [p.payload for p in points]
    if offset is None:
        break
real = np.asarray(vectors, dtype=np.float32)
print(f"{len(real)} real vectors of {real.shape[1]} numbers read from {args.source}")
n = max(args.n, len(real)) if args.n < len(real) else args.n
if args.n < len(real):
    print(f"N={args.n} is smaller than the real data; using all {len(real)} real vectors")

out = config.ROOT / "artifacts" / "scale" / f"{args.source}_{n}"
out.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
file = np.lib.format.open_memmap(f"{out}_vectors.npy", mode="w+", dtype=np.float32, shape=(n, real.shape[1]))
file[:len(real)] = real
parents = list(range(len(real)))
for start in range(len(real), n, 50_000):
    size = min(50_000, n - start)
    a, b = rng.integers(0, len(real), size), rng.integers(0, len(real), size)
    w = rng.uniform(0.3, 0.7, (size, 1)).astype(np.float32)
    noise = rng.normal(0, 0.1 / np.sqrt(real.shape[1]), (size, real.shape[1])).astype(np.float32)
    blend = w * real[a] + (1 - w) * real[b] + noise
    file[start:start + size] = blend / np.linalg.norm(blend, axis=1, keepdims=True)
    parents += a.tolist()
file.flush()
json.dump({"real": len(real), "parents": parents, "payloads": meta}, open(f"{out}_meta.json", "w"))
print(f"wrote {n} vectors ({n * real.shape[1] * 4 / 1e9:.2f} GB), {n - len(real)} of them synthetic -> {out}_vectors.npy")
