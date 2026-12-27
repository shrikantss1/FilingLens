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
  --fallback          if the filter matches nothing, search the whole collection
                      instead of stopping with an explanation
  --include-superseded  in the live collection, also search chunks that a later amendment replaced
                      (by default only current chunks are searched there)

The filter (filinglens/query_filter.py) is built from the company, year and
filing type named in the question, e.g. "3M ... FY2018" searches only 3M filings
with doc_period 2018. If nothing matches (say the company or year is not loaded
in this collection), the script says why and lists what is available.
Needs Qdrant running (docker compose up -d).
"""
import argparse

from qdrant_client import models

from filinglens import config
from filinglens.embed import load_model
from filinglens.query_filter import CURRENT_ONLY, parse_question, to_qdrant_filter
from filinglens.retrieve import make_client, search as run_search

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--collection", default="baseline")
ap.add_argument("--top", type=int, default=5)
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--approx", action="store_true")
ap.add_argument("--fallback", action="store_true")
ap.add_argument("--include-superseded", action="store_true")
args = ap.parse_args()

client = make_client()
if not client.collection_exists(args.collection):
    names = [c.name for c in client.get_collections().collections]
    raise SystemExit(f"No collection called {args.collection!r}. Available: {names}")
model = load_model()
LIVE = args.collection.startswith("live")  # the live collection has is_current, accession and item fields
CURRENT_ONLY_FILTER = models.Filter(must=[CURRENT_ONLY]) if LIVE and not args.include_superseded else None


def loaded_values(key, only_company=None):
    """Values of a payload field present in the collection, optionally for one company."""
    flt = None
    if only_company:
        flt = models.Filter(must=[models.FieldCondition(
            key="company", match=models.MatchValue(value=only_company))])
    return sorted(h.value for h in client.facet(
        args.collection, key=key, facet_filter=flt, limit=1000, exact=True).hits)


def explain_nothing_matched(spec):
    """Say why a filter matched no chunks, and what the collection does hold."""
    info = config.documents()
    in_collection = set(loaded_values("company"))
    print("Nothing in this collection matches the filter.")
    for company in sorted(spec["companies"] or []):
        if company not in in_collection:
            n = sum(1 for r in info.values() if r["company"] == company)
            print(f"  - {company}: no filings are loaded in '{args.collection}' "
                  f"(the dataset has {n}).")
        else:
            held = loaded_values("accession" if LIVE else "doc_name", only_company=company)
            print(f"  - {company}: loaded filings are "
                  + ", ".join(d if LIVE else f"{d} ({info[d]['doc_type']} {info[d]['doc_period']})" for d in held))
    if not spec["companies"]:
        print("  - No company was named, so the year or filing type matched nothing.")
    print(f"Companies loaded in '{args.collection}': {', '.join(sorted(in_collection))}")
    print("Use --fallback to search the whole collection anyway, or --no-filter to skip the filter.")


def search(vector, query_filter):
    return run_search(client, args.collection, vector, query_filter,
                      limit=args.top, exact=not args.approx)


def ask(question):
    vector = model.encode(question, normalize_embeddings=True).tolist()
    query_filter, note, spec = CURRENT_ONLY_FILTER, "no filter", None
    if not args.no_filter:
        spec = parse_question(question)
        query_filter = to_qdrant_filter(spec, current_only=CURRENT_ONLY_FILTER is not None)
        shown = {k: sorted(v) for k, v in spec.items() if v}
        note = f"filter {shown}" if shown else "no company, year or filing type found, so no filter"
    if CURRENT_ONLY_FILTER is not None:
        note += " (current chunks only)"
    hits = search(vector, query_filter)
    if not hits and spec is not None and any(spec.values()):
        print(f"\n{note}\n")
        explain_nothing_matched(spec)
        if not args.fallback:
            return
        note, hits = "searched the whole collection (--fallback)", search(vector, CURRENT_ONLY_FILTER)
    elif spec and spec["companies"]:
        absent = spec["companies"] - set(loaded_values("company"))
        if absent:
            note += f"\nnote: no filings are loaded for {', '.join(sorted(absent))}"

    print(f"\n{note}\n")
    for rank, hit in enumerate(hits, 1):
        p = hit.payload
        where = f"{p['company']} {p['doc_type']} {p['doc_period']}  ({p.get('doc_name') or p['accession']})"
        print(f"#{rank}  score {hit.score:.3f}  {where}")
        place = f"{p['form']} period {p['period_end']}, {p['item'] or 'no Item'}" if LIVE else f"pages {p['pages']}"
        print(f"    {place}   {', '.join(p['labels'])}   [{' > '.join(p['headings'])[:80]}]")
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
