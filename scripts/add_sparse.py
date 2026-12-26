"""Copy a collection into a hybrid one: same chunks and dense vectors, plus BM25 keyword vectors.

usage (from the repo root): add_sparse.py SOURCE TARGET      e.g. add_sparse.py md_1024 hy_md_1024
Nothing is re-embedded: the dense vectors are copied from SOURCE as they are.
The keyword vectors are built from each chunk's text (filinglens/sparse.py).
TARGET must not exist yet. SOURCE is left unchanged.
"""
import sys
import time

from qdrant_client import models

from filinglens import config
from filinglens.retrieve import make_client
from filinglens.sparse import document_vector, tokenize
from filinglens.store import ensure_hybrid_collection

source, target = sys.argv[1:3]
client = make_client()
if client.collection_exists(target):
    raise SystemExit(f"{target} already exists. Delete it first to rebuild.")
BATCH = 256


def scroll(**kwargs):
    offset = None
    while True:
        points, offset = client.scroll(source, limit=BATCH, offset=offset, **kwargs)
        yield from points
        if offset is None:
            return


# Pass 1: the average chunk length, which BM25 needs to normalise for length.
lengths = [len(tokenize(p.payload["text"])) for p in scroll(with_payload=["text"], with_vectors=False)]
avg_len = sum(lengths) / len(lengths)
print(f"{len(lengths)} chunks, average {avg_len:.0f} keyword tokens", flush=True)

# Pass 2: copy each point with its dense vector and add the keyword vector.
dense_size = len(next(iter(scroll(with_payload=False, with_vectors=True))).vector)
ensure_hybrid_collection(client, target, dense_size)
started, batch, empty, done = time.time(), [], 0, 0
for p in scroll(with_payload=True, with_vectors=True):
    indices, values = document_vector(p.payload["text"], avg_len)
    vector = {"dense": p.vector}
    if indices:  # a chunk with no keywords simply has no keyword vector
        vector["bm25"] = models.SparseVector(indices=indices, values=values)
    else:
        empty += 1
    batch.append(models.PointStruct(id=p.id, vector=vector, payload=p.payload))
    if len(batch) == BATCH:
        client.upsert(target, batch, wait=True)
        done += len(batch)
        batch = []
        if done % (BATCH * 20) == 0:
            print(f"  {done} points, {time.time() - started:.0f}s", flush=True)
if batch:
    client.upsert(target, batch, wait=True)
    done += len(batch)
print(f"copied {done} points into {target} in {time.time() - started:.0f}s "
      f"({empty} chunks without keywords); target now has {client.count(target, exact=True).count}")
