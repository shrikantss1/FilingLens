"""Score retrieval on the questions about the 3M 2018 10-K: Recall@k, Precision@k, MRR.

usage (from the repo root): score_3m.py
Needs the `baseline_3m` collection (see load_chunks.py). Uses exact search.
"""
from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.embed import load_model
from filinglens.metrics import mean_scores, score_question

COLLECTION, DOC = "baseline_3m", "3M_2018_10K"

model = load_model()
client = QdrantClient(url=config.QDRANT_URL)
rows = []

for q in config.questions():
    gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
    if not all(doc == DOC for doc, _ in gold):
        continue
    vector = model.encode(q["question"], normalize_embeddings=True).tolist()
    hits = client.query_points(
        COLLECTION, query=vector, limit=10, with_payload=["doc_name", "pages"],
        search_params=models.SearchParams(exact=True),
    ).points
    ranked = [{(h.payload["doc_name"], p) for p in h.payload["pages"]} for h in hits]
    scores = score_question(ranked, gold)
    rows.append(scores)
    print(q["financebench_id"][-5:], {k: round(v, 3) for k, v in scores.items()})

mean = mean_scores(rows)
print("mean", {k: round(v, 3) for k, v in mean.items()}, "| MRR =", round(mean["rr"], 3))
