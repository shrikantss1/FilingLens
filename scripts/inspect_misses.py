"""Look closely at the "right filing, wrong page" misses from analyze_misses.py.

usage (from the repo root): inspect_misses.py [per_type]      default: 4 examples per question type
Needs artifacts/results/baseline_misses.json (run analyze_misses.py first).

Two measurements over all such misses:
  rank in filing   where the evidence page ranks when only that filing is searched (top 100)
  page distance    gap between the evidence page and the closest page that did come back
                   from the same filing in the whole-collection top 20
Then, for a few misses per question type, the question, the evidence chunk and the
top 3 chunks that came back, so they can be read side by side.
"""
import collections
import json
import sys

from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.embed import load_model

collection, per_type = "baseline", int(sys.argv[1]) if len(sys.argv) > 1 else 4
misses = [m for m in json.loads((config.RESULT_DIR / f"{collection}_misses.json").read_text())
          if m["cause"] == "right filing, wrong page"]
by_id = {q["financebench_id"]: q for q in config.questions()}
client = QdrantClient(url=config.QDRANT_URL, timeout=120)
model = load_model()
FIELDS = ["doc_name", "pages", "headings", "labels", "text"]


def in_docs(docs):
    return models.Filter(must=[models.FieldCondition(
        key="doc_name", match=models.MatchAny(any=sorted(docs)))])


def search(vector, limit, docs=None):
    return client.query_points(
        collection, query=vector, limit=limit, query_filter=in_docs(docs) if docs else None,
        with_payload=FIELDS, search_params=models.SearchParams(exact=True)).points


def evidence_chunks(doc, page):
    flt = models.Filter(must=[
        models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc)),
        models.FieldCondition(key="pages", match=models.MatchValue(value=page))])
    return [p.payload for p in client.scroll(collection, scroll_filter=flt, limit=50,
                                              with_payload=FIELDS)[0]]


def short(text, n):
    return " ".join(text.split())[:n]


ranks, distances, detail = [], [], collections.defaultdict(list)
for m in misses:
    q = by_id[m["id"]]
    gold = {tuple(g) for g in m["gold"]}
    gold_docs = {d for d, _ in gold}
    vector = model.encode(q["question"], normalize_embeddings=True).tolist()

    in_filing = search(vector, 100, gold_docs)
    rank = next((r for r, h in enumerate(in_filing, 1)
                 if any((h.payload["doc_name"], p) in gold for p in h.payload["pages"])), None)
    ranks.append(rank)

    top = search(vector, 20)
    gaps = [abs(p - gp) for h in top if h.payload["doc_name"] in gold_docs
            for p in h.payload["pages"] for d, gp in gold if d == h.payload["doc_name"]]
    distances.append(min(gaps))
    if len(detail[m["question_type"]]) < per_type:
        detail[m["question_type"]].append((m, gold, top[:3]))


def bucket(value, edges):
    for lo, hi, name in edges:
        if value is not None and lo <= value <= hi:
            return name
    return "not in the top 100"


print(f"{len(misses)} right-filing misses\n")
print("rank of the evidence page when only that filing is searched:")
for name, n in collections.Counter(bucket(r, [(1, 20, "1-20"),
        (21, 30, "21-30"), (31, 50, "31-50"), (51, 100, "51-100")]) for r in ranks).most_common():
    print(f"   {name}: {n}")
print("\ndistance between the evidence page and the closest page returned from that filing:")
for name, n in collections.Counter(bucket(d, [(0, 0, "same page"), (1, 2, "1-2 pages"),
        (3, 10, "3-10 pages"), (11, 10**6, "more than 10 pages")]) for d in distances).most_common():
    print(f"   {name}: {n}")

for qtype, items in detail.items():
    print(f"\n{'=' * 20} {qtype}")
    for m, gold, top in items:
        print(f"\n{m['id'][-5:]}  {by_id[m['id']]['question'][:260]}")
        for doc, page in sorted(gold):
            for c in evidence_chunks(doc, page)[:2]:
                print(f"  EVIDENCE {doc} p{page} {c['labels']} [{' > '.join(c['headings'])[:60]}] {short(c['text'], 170)}")
        for h in top:
            p = h.payload
            print(f"  GOT      {p['doc_name']} p{p['pages']} {p['labels']} [{' > '.join(p['headings'])[:60]}] {short(p['text'], 110)}")
