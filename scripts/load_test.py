"""Send searches to Qdrant at rising concurrency and record throughput and latency. Runs inside the loadgen pod.

usage: load_test.py --collection NAME [--mix questions|unfiltered] [--route] [--levels 1 2 4 8 16 32 64]
                    [--seconds 15] [--warmup 5] [--ef 64] [--vectors PATH] [--queries PATH]
Needs only qdrant-client and numpy. QDRANT_HOST and QDRANT_API_KEY come from the environment.
Closed loop: at each level N, N workers each send a search, wait for the answer, and send the next, for --seconds
(after --warmup seconds that are not counted). Searches use HNSW (hnsw_ef), top 20, no payload.
  mix questions   the 149 FinanceBench questions that have a metadata filter, each with its filter
  mix unfiltered  all 500 query vectors, no filter
  --route         on a collection with custom sharding, name the company's shard key so one shard is searched
Prints one JSON line per level, then a table. "client cpu" is the load generator's own CPU use (1.0 = one core):
if it is near the pod's limit, the client, not Qdrant, is the bottleneck.
"""
import argparse
import asyncio
import itertools
import json
import os
import time

import numpy as np
from qdrant_client import AsyncQdrantClient, models

ap = argparse.ArgumentParser()
ap.add_argument("--collection", required=True)
ap.add_argument("--mix", choices=["questions", "unfiltered"], default="questions")
ap.add_argument("--route", action="store_true")
ap.add_argument("--levels", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32, 64])
ap.add_argument("--seconds", type=float, default=15)
ap.add_argument("--warmup", type=float, default=5)
ap.add_argument("--ef", type=int, default=64)
ap.add_argument("--vectors", default="/work/loadtest_vectors.npy")
ap.add_argument("--queries", default="/work/loadtest_queries.json")
args = ap.parse_args()

vectors = np.load(args.vectors)
entries = json.load(open(args.queries))
if args.mix == "questions":
    entries = [e for e in entries if e["filter"] is not None]
queries = [(vectors[e["i"]].tolist(),
            models.Filter.model_validate(e["filter"]) if e["filter"] and args.mix == "questions" else None,
            e["shard_keys"] if args.route and args.mix == "questions" else None) for e in entries]
params = models.SearchParams(exact=False, hnsw_ef=args.ef)


async def level(client, concurrency, seconds):
    latencies, errors, source = [], [], itertools.cycle(range(len(queries)))

    async def worker(stop):
        while time.perf_counter() < stop:
            vector, flt, keys = queries[next(source)]
            started = time.perf_counter()
            try:
                await client.query_points(args.collection, query=vector, query_filter=flt, limit=20, with_payload=False,
                                          search_params=params, shard_key_selector=keys)
                latencies.append((time.perf_counter() - started) * 1000)
            except Exception as exc:  # noqa: BLE001
                errors.append(type(exc).__name__)

    cpu0, wall0 = time.process_time(), time.perf_counter()
    await asyncio.gather(*(worker(wall0 + seconds) for _ in range(concurrency)))
    wall = time.perf_counter() - wall0
    return latencies, errors, wall, (time.process_time() - cpu0) / wall


async def main():
    client = AsyncQdrantClient(host=os.environ["QDRANT_HOST"], port=6333, grpc_port=6334, prefer_grpc=True,
                               api_key=os.environ["QDRANT_API_KEY"], https=False, timeout=60)
    rows = []
    for n in args.levels:
        await level(client, n, args.warmup)
        lat, errors, wall, cpu = await level(client, n, args.seconds)
        p = lambda q: round(float(np.percentile(lat, q)), 1) if lat else None
        row = {"collection": args.collection, "mix": args.mix, "routed": args.route, "concurrency": n,
               "requests": len(lat), "errors": len(errors), "qps": round(len(lat) / wall, 1),
               "p50_ms": p(50), "p95_ms": p(95), "p99_ms": p(99), "client_cpu": round(cpu, 2)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    print("\nclients   qps    p50 ms  p95 ms  p99 ms  errors  client cpu")
    for r in rows:
        print(f"{r['concurrency']:>7}{r['qps']:>7}{r['p50_ms']:>9}{r['p95_ms']:>8}{r['p99_ms']:>8}{r['errors']:>8}{r['client_cpu']:>8}")


asyncio.run(main())
