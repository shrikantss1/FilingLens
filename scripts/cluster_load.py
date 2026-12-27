"""Create a collection in the Qdrant cluster with a chosen sharding layout and load the test vectors into it.

usage (from the repo root): cluster_load.py LAYOUT [--name NAME] [--vectors artifacts/scale/md_1024_200000_vectors.npy]
LAYOUT is one of:
  single   one shard, one copy: the whole collection sits on one pod (the baseline)
  auto     6 shards, 2 copies of each, spread over the pods; a point goes to a shard by the hash of its id
  company  custom sharding: one shard key per company (2 copies each); a search can name the company to touch one shard
Needs the cluster port-forward (kubectl port-forward svc/qdrant 16333:6333) and QDRANT_API_KEY in .env.
The collection is recreated. Reports how long the upload and indexing took and where the shards ended up.
The vectors are the real md_1024 vectors plus synthetic blends (scale_vectors.py); payload: company, doc_period, doc_type.
"""
import argparse
import collections
import json
import time

import numpy as np
from qdrant_client import models

from filinglens.retrieve import make_cluster_client

ap = argparse.ArgumentParser()
ap.add_argument("layout", choices=["single", "auto", "company"])
ap.add_argument("--name")
ap.add_argument("--vectors", default="artifacts/scale/md_1024_200000_vectors.npy")
args = ap.parse_args()
name = args.name or f"scale_{args.layout}"

vectors = np.load(args.vectors, mmap_mode="r")
meta = json.load(open(args.vectors.replace("_vectors.npy", "_meta.json")))
payloads = [meta["payloads"][p] for p in meta["parents"]]
client = make_cluster_client()
if client.collection_exists(name):
    client.delete_collection(name)

layout_settings = {"single": dict(shard_number=1, replication_factor=1),
                   "auto": dict(shard_number=6, replication_factor=2),
                   "company": dict(sharding_method=models.ShardingMethod.CUSTOM, replication_factor=2)}
client.create_collection(name, vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
                         hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128), **layout_settings[args.layout])
for field, kind in [("company", "keyword"), ("doc_period", "integer"), ("doc_type", "keyword")]:
    client.create_payload_index(name, field, field_schema=kind)

groups = {None: list(range(len(vectors)))}
if args.layout == "company":
    groups = collections.defaultdict(list)
    for i, p in enumerate(payloads):
        groups[p["company"]].append(i)
    for company in groups:
        client.create_shard_key(name, shard_key=company, shards_number=1, replication_factor=2)

started = time.time()
for key, ids in groups.items():
    for start in range(0, len(ids), 1000):
        batch = ids[start:start + 1000]
        client.upsert(name, models.Batch(ids=batch, vectors=np.asarray(vectors[batch]).tolist(),
                                         payloads=[payloads[i] for i in batch]), shard_key_selector=key, wait=True)
upload = time.time() - started
started, last, steady = time.time(), None, 0
while True:  # done when the collection is green and the number of indexed vectors has stopped changing
    info = client.get_collection(name)
    indexed = info.indexed_vectors_count or 0
    steady = steady + 1 if info.status == models.CollectionStatus.GREEN and indexed == last else 0
    last = indexed
    if steady >= 5:
        break
    time.sleep(2)
print(f"{name}: {info.points_count} points; upload {upload:.0f}s, indexing then took {time.time() - started:.0f}s more; "
      f"{indexed} vectors have an HNSW index (a shard smaller than the indexing threshold is searched without one)")

cluster = client.http.distributed_api.collection_cluster_info(name).result
peers = collections.Counter(s.peer_id for s in cluster.remote_shards) + collections.Counter({cluster.peer_id: len(cluster.local_shards)})
print(f"shards: {len(cluster.local_shards) + len(cluster.remote_shards)} shard copies over {len(peers)} pods, per pod: "
      f"{sorted(peers.values())}; replication factor {client.get_collection(name).config.params.replication_factor}")
