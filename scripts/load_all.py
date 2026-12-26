"""Chunk, embed and load the parsed evaluation documents into one Qdrant collection.

usage (from the repo root):
  load_all.py [--collection NAME] [--table-format triplet|markdown] [--max-tokens N] [doc_name ...]
Defaults (baseline, triplet, 512) reproduce the baseline collection. Use a new
collection name for each setting.
With no document names, loads every document that holds question evidence (84), reading
the files that parse_docs.py wrote to artifacts/parsed/.
Resumable: a document whose chunks are all in the collection is skipped.
Does not recreate the collection. To start over, delete it first.
"""
import argparse
import time

from docling_core.types.doc import DoclingDocument
from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.chunking import TABLE_FORMATS, chunk_rows, make_chunker
from filinglens.embed import load_model
from filinglens.store import ensure_collection, point_id

ap = argparse.ArgumentParser()
ap.add_argument("docs", nargs="*")
ap.add_argument("--collection", default="baseline")
ap.add_argument("--table-format", choices=TABLE_FORMATS, default="triplet")
ap.add_argument("--max-tokens", type=int, default=512)
args = ap.parse_args()
COLLECTION = args.collection

names = args.docs or config.eval_doc_names()
client = QdrantClient(url=config.QDRANT_URL, timeout=120)
model = load_model()
chunker = make_chunker(args.table_format, args.max_tokens)
ensure_collection(client, COLLECTION, model.get_embedding_dimension())

print(f"collection {COLLECTION}: table_format={args.table_format}, max_tokens={args.max_tokens}", flush=True)
failed, started, total = [], time.time(), 0
for i, name in enumerate(names, 1):
    try:
        filing = config.filing_metadata(name)
        doc = DoclingDocument.load_from_json(config.PARSED_DIR / f"{name}.json")
        rows = list(chunk_rows(chunker, doc))
        ids = [point_id(name, r) for r in rows]

        in_doc = models.Filter(must=[models.FieldCondition(
            key="doc_name", match=models.MatchValue(value=name))])
        if client.count(COLLECTION, count_filter=in_doc, exact=True).count == len(set(ids)):
            print(f"[{i}/{len(names)}] {name}: already loaded", flush=True)
            continue

        t = time.time()
        vectors = model.encode([r["text"] for r in rows], batch_size=16,
                               normalize_embeddings=True, show_progress_bar=False)
        client.upload_points(COLLECTION, [
            models.PointStruct(id=pid, vector=v.tolist(), payload={**filing, **r})
            for pid, r, v in zip(ids, rows, vectors)], wait=True)
    except Exception as exc:
        failed.append(name)
        print(f"[{i}/{len(names)}] {name}: FAILED {exc!r}", flush=True)
        continue
    total += len(rows)
    secs = time.time() - t
    print(f"[{i}/{len(names)}] {name}: {len(rows)} chunks, {len(rows) / secs:.1f} chunks/s, "
          f"{secs:.0f}s (total {(time.time() - started) / 60:.0f} min, "
          f"collection {client.count(COLLECTION).count} points)", flush=True)

print(f"done, {total} chunks loaded, {len(failed)} failed: {failed}", flush=True)
