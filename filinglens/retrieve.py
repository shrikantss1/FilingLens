"""Searching a collection. Shared by the evaluation, the question script and the reranker."""
from qdrant_client import QdrantClient, models

from filinglens import config


def make_client():
    return QdrantClient(url=config.QDRANT_URL, timeout=120)


def make_cluster_client():
    """A client for the Qdrant cluster on Kubernetes (phase 5), reached through kubectl port-forward.

    The address comes from QDRANT_CLUSTER_URL (default http://localhost:16333) and the API key from
    QDRANT_API_KEY, in the environment or in the untracked .env file.
    """
    import os

    from filinglens.edgar import read_env_file

    env = {**read_env_file(), **os.environ}
    return QdrantClient(url=env.get("QDRANT_CLUSTER_URL", "http://localhost:16333"),
                        api_key=env.get("QDRANT_API_KEY"), timeout=300)


def in_docs_filter(docs):
    """A filter that keeps only chunks from these filings (by doc_name)."""
    return models.Filter(must=[models.FieldCondition(
        key="doc_name", match=models.MatchAny(any=sorted(docs)))])


def search(client, collection, vector, query_filter=None, limit=20, exact=True, with_payload=True,
           search_params=None):
    """The `limit` chunks closest to `vector`, best first. Exact search unless exact=False.

    search_params (a qdrant SearchParams) overrides `exact`, to set hnsw_ef or quantization re-scoring.
    """
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return client.query_points(
        collection, query=vector, query_filter=query_filter, limit=limit,
        with_payload=with_payload, search_params=search_params or models.SearchParams(exact=exact),
    ).points


def search_or_everything(client, collection, vector, query_filter, **kwargs):
    """Search with the filter; if it matches nothing, search the whole collection.

    Returns (hits, fell_back).
    """
    hits = search(client, collection, vector, query_filter, **kwargs)
    if not hits and query_filter is not None:
        return search(client, collection, vector, None, **kwargs), True
    return hits, False


def pages_covered(hit):
    """The (doc_name, page) pairs a retrieved chunk covers."""
    return {(hit.payload["doc_name"], p) for p in hit.payload["pages"]}


def ranked_pages(hits):
    """What the metrics in filinglens.metrics expect: one set of pages per chunk, best first."""
    return [pages_covered(h) for h in hits]


# --- Hybrid search: collections made by scripts/add_sparse.py, with "dense" and "bm25" vectors

def search_hybrid(client, collection, vector, question, query_filter=None, mode="hybrid",
                  limit=20, prefetch=100, with_payload=True):
    """Search a hybrid collection.

    mode "dense"   closest dense vectors (exact search)
         "bm25"    best keyword (BM25) matches
         "hybrid"  both searched for `prefetch` chunks each, then combined by
                   reciprocal rank fusion (a chunk ranked high in either list ranks high)
    """
    from qdrant_client import models

    from filinglens.sparse import query_vector

    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    indices, values = query_vector(question)
    sparse = models.SparseVector(indices=indices, values=values) if indices else None
    exact = models.SearchParams(exact=True)
    if mode == "dense" or (sparse is None and mode == "hybrid"):
        return client.query_points(collection, query=vector, using="dense", query_filter=query_filter,
                                   limit=limit, with_payload=with_payload, search_params=exact).points
    if mode == "bm25":
        if sparse is None:
            return []
        return client.query_points(collection, query=sparse, using="bm25", query_filter=query_filter,
                                   limit=limit, with_payload=with_payload).points
    return client.query_points(
        collection,
        prefetch=[
            models.Prefetch(query=vector, using="dense", filter=query_filter, limit=prefetch, params=exact),
            models.Prefetch(query=sparse, using="bm25", filter=query_filter, limit=prefetch),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=with_payload,
    ).points


def search_hybrid_or_everything(client, collection, vector, question, query_filter, **kwargs):
    """Like search_or_everything, for a hybrid collection. Returns (hits, fell_back)."""
    hits = search_hybrid(client, collection, vector, question, query_filter, **kwargs)
    if not hits and query_filter is not None:
        return search_hybrid(client, collection, vector, question, None, **kwargs), True
    return hits, False
