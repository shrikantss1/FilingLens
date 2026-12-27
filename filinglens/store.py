"""Qdrant helpers shared by the loading scripts."""
import hashlib
import uuid

from qdrant_client import models

INDEXED_FIELDS = [("doc_name", "keyword"), ("company", "keyword"),
                  ("doc_type", "keyword"), ("doc_period", "integer")]


def point_id(doc_name, row):
    """Same document, pages and text always give the same ID, so reloading
    overwrites a chunk instead of duplicating it."""
    key = f"{doc_name}|{row['pages']}|{row['text']}"
    return str(uuid.UUID(bytes=hashlib.sha256(key.encode()).digest()[:16]))


def ensure_collection(client, name, size):
    """Create the collection and the payload indexes if they don't exist yet."""
    if client.collection_exists(name):
        return
    client.create_collection(name, vectors_config=models.VectorParams(
        size=size, distance=models.Distance.COSINE))
    for field, kind in INDEXED_FIELDS:
        client.create_payload_index(name, field, field_schema=kind)


def ensure_hybrid_collection(client, name, dense_size):
    """Like ensure_collection, with a named dense vector and a named BM25 sparse vector.

    The sparse vector uses the IDF modifier, so Qdrant applies word rarity at search time.
    """
    if client.collection_exists(name):
        return
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=dense_size, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field, kind in INDEXED_FIELDS:
        client.create_payload_index(name, field, field_schema=kind)


QUANTIZATION_KINDS = ("none", "scalar", "binary", "product16", "product32")


def quantization_config(kind):
    """The Qdrant setting for a kind of vector compression (see scripts/hnsw_build.py), or None."""
    if kind not in QUANTIZATION_KINDS:
        raise ValueError(f"quantization must be one of {QUANTIZATION_KINDS}, got {kind!r}")
    return {
        "none": None,
        "scalar": models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
        "binary": models.BinaryQuantization(binary=models.BinaryQuantizationConfig(always_ram=True)),
        "product16": models.ProductQuantization(product=models.ProductQuantizationConfig(
            compression=models.CompressionRatio.X16, always_ram=True)),
        "product32": models.ProductQuantization(product=models.ProductQuantizationConfig(
            compression=models.CompressionRatio.X32, always_ram=True)),
    }[kind]


LIVE_INDEXED_FIELDS = INDEXED_FIELDS + [
    ("accession", "keyword"), ("form_base", "keyword"), ("period_end", "keyword"),
    ("item", "keyword"), ("filing_date", "keyword"), ("is_current", "bool"), ("fiscal_period", "keyword"),
]


def ensure_live_collection(client, name, dense_size):
    """The collection for live EDGAR filings: the same dense vector as the others, and indexes on the
    fields used to find a filing's chunks and to hide superseded ones. Safe to call again: it adds
    any index that is missing (for example one added in a later version)."""
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=models.VectorParams(size=dense_size, distance=models.Distance.COSINE))
    for field, kind in LIVE_INDEXED_FIELDS:
        client.create_payload_index(name, field, field_schema=kind)
