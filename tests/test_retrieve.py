from types import SimpleNamespace

from filinglens.retrieve import in_docs_filter, pages_covered, ranked_pages, search


def hit(doc, pages):
    return SimpleNamespace(payload={"doc_name": doc, "pages": pages})


def test_pages_covered_pairs_each_page_with_its_document():
    assert pages_covered(hit("A", [3, 4])) == {("A", 3), ("A", 4)}


def test_ranked_pages_keeps_order():
    assert ranked_pages([hit("A", [1]), hit("B", [1])]) == [{("A", 1)}, {("B", 1)}]


def test_in_docs_filter_is_sorted_and_deduplicated():
    cond = in_docs_filter({"B", "A", "B"}).must[0]
    assert cond.key == "doc_name" and cond.match.any == ["A", "B"]


def test_search_accepts_search_params():
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    client.upsert("c", [models.PointStruct(id=1, vector=[1.0, 0.0], payload={}),
                        models.PointStruct(id=2, vector=[0.0, 1.0], payload={})])
    for params in (None, models.SearchParams(exact=False, hnsw_ef=32)):
        hits = search(client, "c", [1.0, 0.1], limit=1, search_params=params, with_payload=False)
        assert [h.id for h in hits] == [1]
