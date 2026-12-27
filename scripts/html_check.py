"""Stage 3b check: parse a cached EDGAR filing and compare the result with its PDF version.

usage (from the repo root): html_check.py [--search]
Uses the 3M 2018 10-K downloaded by edgar_check.py (artifacts/edgar/) and, for the comparison,
the chunks Docling makes from the PDF of the same filing (md_1024 settings).
Reports sections found, chunk statistics, whether the capital spending row survived whole,
and table size before and after cleaning.
With --search it also embeds the HTML chunks into a throwaway Qdrant collection, asks the two
3M questions of the question set, and reports where the first chunk holding the evidence
figure ranks. (HTML has no pages, so this checks content, not page labels.)
"""
import argparse
import collections
import hashlib
import statistics

from docling_core.types.doc import DoclingDocument

from filinglens import config, edgar
from filinglens.chunking import chunk_rows, make_chunker
from filinglens.html_parse import chunk_filing, parse_filing_html

ap = argparse.ArgumentParser()
ap.add_argument("--search", action="store_true")
args = ap.parse_args()

url = edgar.filing_url(66740, "0001558370-19-000470", "mmm-20181231x10k.htm")
raw = (edgar.CACHE_DIR / hashlib.sha1(url.encode()).hexdigest()).read_bytes()
doc = parse_filing_html(raw)
chunker = make_chunker("markdown", 1024)
rows = list(chunk_filing(doc, chunker))

pdf_doc = DoclingDocument.load_from_json(config.ROOT / "artifacts" / "parsed" / "3M_2018_10K.json")
pdf_rows = list(chunk_rows(chunker, pdf_doc))


def describe(name, rs):
    tokens = sorted(r["tokens"] for r in rs)
    kinds = collections.Counter("table" if "table" in r["labels"] else "text" for r in rs)
    print(f"{name:<6}{len(rs):>5} chunks | tokens median {statistics.median(tokens):.0f}, max {tokens[-1]} | "
          f"{dict(kinds)} | with a heading {sum(bool(r['headings']) for r in rs)}")


print(f"headings found: {sum(1 for t in doc.texts if t.label.value == 'section_header')} "
      f"(before promotion: 0); tables: {len(doc.tables)}")
describe("HTML", rows)
describe("PDF", pdf_rows)
items = collections.Counter(r["item"] for r in rows)
print(f"HTML chunks by Item: {dict(sorted(items.items(), key=lambda kv: (kv[0] is None, str(kv[0]))))}")

capex = [r for r in rows if "Purchases of property, plant and equipment" in r["text"] and "(1,577)" in r["text"]]
print(f"\nchunks holding the capex row with (1,577): {len(capex)}")
best = max(capex, key=lambda r: r["text"].count("|"))
print(f"  its Item: {best['item']} | headings: {best['headings'][-2:]}")
print("  first lines:\n    " + "\n    ".join(best["text"].splitlines()[:6])[:700])

if args.search:
    from qdrant_client import models
    from filinglens.embed import load_model
    from filinglens.retrieve import make_client, search

    client, model = make_client(), load_model()
    name = "trial_html_3m"
    if client.collection_exists(name):
        client.delete_collection(name)
    vectors = model.encode([r["text"] for r in rows], batch_size=16, normalize_embeddings=True,
                           show_progress_bar=False)
    client.create_collection(name, vectors_config=models.VectorParams(size=vectors.shape[1],
                                                                      distance=models.Distance.COSINE))
    client.upload_points(name, [models.PointStruct(id=i, vector=v.tolist(), payload=r)
                                for i, (r, v) in enumerate(zip(rows, vectors))], wait=True)
    figures = {"03029": ("(1,577)", "Purchases of property"), "04672": ("8,738", "property, plant and equipment")}
    for q in config.questions():
        key = q["financebench_id"][-5:]
        if key not in figures or q["evidence"][0]["doc_name"] != "3M_2018_10K":
            continue
        figure, label = figures[key]
        hits = search(client, name, model.encode(q["question"], normalize_embeddings=True), limit=10)
        rank = next((i for i, h in enumerate(hits, 1)
                     if figure in h.payload["text"] and label.lower() in h.payload["text"].lower()), None)
        print(f"\nquestion {key}: first chunk holding {figure} next to '{label}' ranks: {rank}")
        for h in hits[:3]:
            print(f"   {h.score:.3f} {h.payload['item']} {h.payload['headings'][-1:]} {h.payload['labels']}")
    client.delete_collection(name)
    print("\n(throwaway collection deleted)")
