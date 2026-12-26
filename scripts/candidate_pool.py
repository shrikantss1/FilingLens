"""How often does a candidate pool contain an evidence page? (The most a reranker could reach.)

usage (from the repo root): candidate_pool.py [collection]      default: hy_md_1024
Uses the company/year/type filter. Compares dense top 50, keyword (BM25) top 50,
the two combined, and dense top 100. "Present" means at least one chunk in the
pool is on an evidence page of the question.
"""
import sys

from filinglens import config
from filinglens.embed import load_model
from filinglens.query_filter import parse_question, to_qdrant_filter
from filinglens.retrieve import make_client, pages_covered, search_hybrid_or_everything

collection = sys.argv[1] if len(sys.argv) > 1 else "hy_md_1024"
client, embedder = make_client(), load_model()
questions = config.questions()
vectors = embedder.encode([q["question"] for q in questions], batch_size=16,
                          normalize_embeddings=True, show_progress_bar=False)

present = {"dense top 50": 0, "keyword top 50": 0, "dense top 50 + keyword top 50": 0, "dense top 100": 0}
union_sizes = []
for q, vector in zip(questions, vectors):
    gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
    query_filter = to_qdrant_filter(parse_question(q["question"]))

    def get(mode, n):
        return search_hybrid_or_everything(client, collection, vector, q["question"], query_filter,
                                           mode=mode, limit=n, with_payload=["doc_name", "pages"])[0]

    def has_evidence(hits):
        return any(pages_covered(h) & gold for h in hits)

    dense50, keyword50, dense100 = get("dense", 50), get("bm25", 50), get("dense", 100)
    both = {h.id: h for h in dense50 + keyword50}
    present["dense top 50"] += has_evidence(dense50)
    present["keyword top 50"] += has_evidence(keyword50)
    present["dense top 50 + keyword top 50"] += has_evidence(both.values())
    present["dense top 100"] += has_evidence(dense100)
    union_sizes.append(len(both))

for name, n in present.items():
    print(f"{name:<32}{n:>4} of {len(questions)} questions ({n / len(questions):.3f})")
print(f"combined pool size: median {sorted(union_sizes)[len(union_sizes) // 2]}, max {max(union_sizes)}")
