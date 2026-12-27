"""Copy a collection, with all its payloads, into one with different index or compression settings.

usage (from the repo root): copy_collection.py SOURCE DEST [--m 16] [--ef-construct 128] [--quant none|scalar|binary|product16|product32]
Reads every point (vector and payload) of SOURCE and writes it to a new collection DEST built with the given
HNSW settings and vector compression, then waits for the index. SOURCE is left unchanged. DEST is recreated.
"""
import argparse
import time

from qdrant_client import models

from filinglens.retrieve import make_client
from filinglens.store import INDEXED_FIELDS, QUANTIZATION_KINDS, quantization_config

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("dest")
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--ef-construct", type=int, default=128)
ap.add_argument("--quant", default="none", choices=list(QUANTIZATION_KINDS))
args = ap.parse_args()

client = make_client()
size = client.get_collection(args.source).config.params.vectors.size
if client.collection_exists(args.dest):
    client.delete_collection(args.dest)
client.create_collection(
    args.dest, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
    hnsw_config=models.HnswConfigDiff(m=args.m, ef_construct=args.ef_construct),
    optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    quantization_config=quantization_config(args.quant))
for field, kind in INDEXED_FIELDS:
    client.create_payload_index(args.dest, field, field_schema=kind)

started, offset, copied = time.time(), None, 0
while True:
    points, offset = client.scroll(args.source, limit=500, offset=offset, with_vectors=True, with_payload=True)
    client.upsert(args.dest, [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points], wait=True)
    copied += len(points)
    if offset is None:
        break
client.update_collection(args.dest, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))
while True:
    info = client.get_collection(args.dest)
    if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= copied * 0.999:
        break
    time.sleep(1)
print(f"copied {copied} points into {args.dest} (m={args.m}, ef_construct={args.ef_construct}, quant={args.quant}) "
      f"in {time.time() - started:.0f}s; {info.segments_count} segments")
