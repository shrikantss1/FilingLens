"""Embed chunks with BGE-M3 (dense) and load them into a Qdrant collection.

usage: load_chunks.py <chunks.jsonl> <doc_name> <collection>
Recreates the collection each time.
Each chunk is stored with doc_name, company, doc_type and doc_period (from
filinglens.config.filing_metadata), plus the fields in the chunk file.
"""
import json
import sys

import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from filinglens import config
from filinglens.store import ensure_collection, point_id

path, doc_name, collection = sys.argv[1:4]
rows = [json.loads(line) for line in open(path)]
filing = config.filing_metadata(doc_name)  # fails early if the name is unknown

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer("BAAI/bge-m3", device=device)
model.max_seq_length = 1024
vectors = model.encode([r["text"] for r in rows], batch_size=16,
                       normalize_embeddings=True, show_progress_bar=False)

client = QdrantClient(url="http://localhost:6333")
if client.collection_exists(collection):
    client.delete_collection(collection)
ensure_collection(client, collection, vectors.shape[1])


client.upload_points(collection, [
    models.PointStruct(id=point_id(doc_name, r), vector=v.tolist(), payload={**filing, **r})
    for r, v in zip(rows, vectors)], wait=True)
print(f"device {device}: loaded {client.count(collection).count} of {len(rows)} chunks into '{collection}'")
