"""Ask questions about the filings and see which chunks come back.

usage (from the repo root):
  ask.py                          interactive: type a question, see results, repeat
  ask.py "question text"          one question
options:
  --collection NAME   which collection to search      (default: baseline)
  --top N             how many chunks to show         (default: 5)
  --no-filter         skip the company/year/type filter read from the question
  --full              print the whole chunk text instead of a short preview
  --approx            use the HNSW index instead of exact search

The filter (filinglens/query_filter.py) is built from the company, year and
filing type named in the question, e.g. "3M ... FY2018" searches only 3M filings
with doc_period 2018. If it matches nothing, the whole collection is searched.
Needs Qdrant running (docker compose up -d).
"""
import argparse

from qdrant_client import QdrantClient, models

from filinglens import config
from filinglens.embed import load_model
from filinglens.query_filter import parse_question, to_qdrant_filter

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--collection", default="baseline")
ap.add_argument("--top", type=int, default=5)
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--approx", action="store_true")
args = ap.parse_args()

client = QdrantClient(url=config.QDRANT_URL, timeout=120)
if not client.collection_exists(args.collection):
    names = [c.name for c in client.get_collections().collections]
    raise SystemExit(f"No collection called {args.collection!r}. Available: {names}")
model = load_model()


def search(vector, query_filter):
    return client.query_points(
        args.collection, query=vector, query_filter=query_filter, limit=args.top,
        with_payload=True, search_params=models.SearchParams(exact=not args.approx),
    ).points


def ask(question):
    vector = model.encode(question, normalize_embeddings=True).tolist()
    query_filter, note = None, "no filter"
    if not args.no_filter:
        spec = parse_question(question)
        query_filter = to_qdrant_filter(spec)
        shown = {k: sorted(v) for k, v in spec.items() if v}
        note = f"filter {shown}" if shown else "no company, year or filing type found, so no filter"
    hits = search(vector, query_filter)
    if not hits and query_filter is not None:
        note += "  -> matched nothing, searched everything"
        hits = search(vector, None)

    print(f"\n{note}\n")
    for rank, hit in enumerate(hits, 1):
        p = hit.payload
        where = f"{p['company']} {p['doc_type']} {p['doc_period']}  ({p['doc_name']})"
        print(f"#{rank}  score {hit.score:.3f}  {where}")
        print(f"    pages {p['pages']}   {', '.join(p['labels'])}   [{' > '.join(p['headings'])[:80]}]")
        text = p["text"] if args.full else " ".join(p["text"].split())[:300]
        print("    " + text.replace("\n", "\n    "))
        print()


if args.question:
    ask(args.question)
else:
    print(f"collection {args.collection}. Type a question (empty line to quit).")
    while True:
        try:
            question = input("\nquestion> ").strip()
        except EOFError:
            break
        if not question:
            break
        ask(question)
