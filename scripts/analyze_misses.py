"""Explain why questions missed: for each question with no evidence page in the
top 20 (searching the whole collection), find out what came back instead.

usage (from the repo root): analyze_misses.py [collection]      default: baseline
Needs artifacts/results/<collection>.json from evaluate.py.

Causes, in order of checking:
  wrong filing, other company        no top-20 chunk is from the evidence filing,
                                     and none is from the evidence company
  wrong filing, same company         the company is right but the year or type is not
  right filing, wrong page           the evidence filing is in the top 20, but not
                                     the evidence page
Also reported for each miss: whether the question names the company and a year
(so a filter could be built from the question), whether the evidence page holds
a table, and whether searching only the evidence filing would have found it.
Writes artifacts/results/<collection>_misses.json with every miss in detail.
"""
import collections
import json
import re
import sys

from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.embed import load_model

collection = sys.argv[1] if len(sys.argv) > 1 else "baseline"
results = json.loads((config.RESULT_DIR / f"{collection}.json").read_text())
by_id = {q["financebench_id"]: q for q in config.questions()}
info = config.documents()
in_filing_scope = {r["id"]: r["rr"] for r in results["scopes"]["document"]["per_question"]}
missed = [r["id"] for r in results["scopes"]["corpus"]["per_question"] if r["rr"] == 0]

client = QdrantClient(url=config.QDRANT_URL, timeout=120)
model = load_model()


def names_company(question, company):
    """Rough test: does the question contain the company name (without 'Corporation')?"""
    short = re.sub(r"\s+(Corporation|Corp\.?|Inc\.?)$", "", company, flags=re.I)
    return short.lower().replace("-", "") in question.lower().replace("-", "")


def evidence_page_chunks(doc_name, page):
    """All chunks stored for one evidence page."""
    flt = models.Filter(must=[
        models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name)),
        models.FieldCondition(key="pages", match=models.MatchValue(value=page)),
    ])
    points, _ = client.scroll(collection, scroll_filter=flt, limit=200,
                              with_payload=["labels", "tokens"])
    return [p.payload for p in points]


rows = []
for qid in missed:
    q = by_id[qid]
    gold = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
    gold_docs = {d for d, _ in gold}
    gold_companies = {info[d]["company"] for d in gold_docs}

    vector = model.encode(q["question"], normalize_embeddings=True).tolist()
    hits = client.query_points(
        collection, query=vector, limit=20, with_payload=["doc_name", "company", "pages", "labels"],
        search_params=models.SearchParams(exact=True)).points
    top_docs = {h.payload["doc_name"] for h in hits}
    top_companies = {h.payload["company"] for h in hits}

    if not top_docs & gold_docs:
        cause = ("wrong filing, same company" if top_companies & gold_companies
                 else "wrong filing, other company")
    else:
        cause = "right filing, wrong page"

    page_chunks = [c for d, p in gold for c in evidence_page_chunks(d, p)]
    only_tables = bool(page_chunks) and all("table" in c["labels"] for c in page_chunks)
    rows.append({
        "id": qid, "cause": cause, "question_type": q["question_type"],
        "question": q["question"], "gold": sorted(gold),
        "names_company": all(names_company(q["question"], c) for c in gold_companies),
        "names_year": bool(re.search(r"\b(19|20)\d\d\b|\bFY\s?\d{2,4}\b", q["question"], re.I)),
        "evidence_is_table": only_tables,
        "chunks_on_evidence_page": len(page_chunks),
        "found_if_filing_known": in_filing_scope[qid] > 0,
        "top3": [(h.payload["doc_name"], h.payload["pages"]) for h in hits[:3]],
    })

print(f"{len(rows)} questions with no evidence page in the top 20\n")
for cause, n in collections.Counter(r["cause"] for r in rows).most_common():
    group = [r for r in rows if r["cause"] == cause]
    print(f"{cause}: {n}")
    print(f"   names the company {sum(r['names_company'] for r in group)}/{n}, "
          f"names a year {sum(r['names_year'] for r in group)}/{n}, "
          f"evidence page is a table {sum(r['evidence_is_table'] for r in group)}/{n}, "
          f"found if the filing were known {sum(r['found_if_filing_known'] for r in group)}/{n}")
    print("   by type:", dict(collections.Counter(r["question_type"] for r in group)))
    for r in group[:3]:
        print(f"   - {r['id'][-5:]} gold {r['gold']}  top3 {r['top3']}\n     {r['question'][:150]}")

out = config.RESULT_DIR / f"{collection}_misses.json"
out.write_text(json.dumps(rows, indent=2))
print(f"\nsaved {out.relative_to(config.ROOT)}")
