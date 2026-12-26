"""Show the top 10 chunks Qdrant returns for each question about the 3M 2018 10-K.

usage (from the repo root): ask_3m.py
Needs the `baseline_3m` collection (see load_chunks.py). Uses exact search.
HIT marks a chunk on an evidence page. It does not check the chunk holds the answer.
"""
from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.embed import load_model

COLLECTION, DOC = "baseline_3m", "3M_2018_10K"

model = load_model()
client = QdrantClient(url=config.QDRANT_URL)

for q in config.questions():
    gold = {e["evidence_page_num"] for e in q["evidence"] if e["doc_name"] == DOC}
    if not gold:
        continue
    vector = model.encode(q["question"], normalize_embeddings=True).tolist()
    hits = client.query_points(
        COLLECTION, query=vector, limit=10, with_payload=True,
        search_params=models.SearchParams(exact=True),
    ).points
    print(f"\n=== {q['financebench_id'][-5:]} gold pages {sorted(gold)} | answer: {q['answer'][:60]}")
    print(f"Q: {q['question'][:230]}")
    for rank, hit in enumerate(hits, 1):
        p = hit.payload
        tag = "HIT " if gold & set(p["pages"]) else "    "
        print(f"{tag}#{rank} score {hit.score:.3f} pages {p['pages']} {p['labels']} | {p['text'][:75]!r}")
