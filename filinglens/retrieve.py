"""Searching a collection. Shared by the evaluation, the question script and the reranker."""
from qdrant_client import QdrantClient, models

from filinglens import config


def make_client():
    return QdrantClient(url=config.QDRANT_URL, timeout=120)


def in_docs_filter(docs):
    """A filter that keeps only chunks from these filings (by doc_name)."""
    return models.Filter(must=[models.FieldCondition(
        key="doc_name", match=models.MatchAny(any=sorted(docs)))])


def search(client, collection, vector, query_filter=None, limit=20, exact=True, with_payload=True):
    """The `limit` chunks closest to `vector`, best first. Exact search unless exact=False."""
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return client.query_points(
        collection, query=vector, query_filter=query_filter, limit=limit,
        with_payload=with_payload, search_params=models.SearchParams(exact=exact),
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
