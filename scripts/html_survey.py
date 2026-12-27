"""Stage 3b survey: does the HTML parser find sections in other companies' filings?

usage (from the repo root): html_survey.py [TICKER ...]      default: AAPL MSFT JPM WMT
For each company, downloads its latest 10-K from EDGAR (cached in artifacts/edgar/), parses it
and reports how many headings and Items were found, how many chunks have an Item, how the
tables came out, and how long parsing took. A healthy 10-K shows most of Items 1 to 16.
"""
import collections
import re
import sys
import time

from filinglens import edgar
from filinglens.chunking import make_chunker
from filinglens.html_parse import chunk_filing, parse_filing_html

tickers = sys.argv[1:] or ["AAPL", "MSFT", "JPM", "WMT"]
client = edgar.Client()
company_list = client.get_json("https://www.sec.gov/files/company_tickers.json")
chunker = make_chunker("markdown", 1024)

for ticker in tickers:
    company = next((c for c in company_list.values() if c["ticker"] == ticker), None)
    if company is None:
        print(f"{ticker}: not found")
        continue
    filings = edgar.recent_filings(client.get_json(edgar.submissions_url(company["cik_str"])))
    latest = next(f for f in filings if f["form"] == "10-K")
    raw = client.get_bytes(edgar.filing_url(company["cik_str"], latest["accession"], latest["document"]))
    started = time.time()
    doc = parse_filing_html(raw)
    seconds = time.time() - started
    rows = list(chunk_filing(doc, chunker))
    items = sorted({r["item"] for r in rows if r["item"]}, key=lambda i: (int(re.sub(r"\D", "", i)), i))
    headings = [t.text for t in doc.texts if t.label.value == "section_header"]
    widths = [t.data.num_cols for t in doc.tables]
    print(f"\n{company['title']} ({ticker}) 10-K for period {latest['report_date']}, {latest['document']}")
    print(f"  {len(raw) / 1e6:.1f} MB, parsed in {seconds:.0f}s | {len(doc.tables)} tables, "
          f"median {sorted(widths)[len(widths) // 2] if widths else 0} columns after cleaning")
    print(f"  headings: {len(headings)}; Items found in chunks: {len(items)} {[i.replace('Item ', '') for i in items]}")
    print(f"  chunks: {len(rows)}; with an Item {sum(bool(r['item']) for r in rows)}; "
          f"with any heading {sum(bool(r['headings']) for r in rows)}; "
          f"tokens median {sorted(r['tokens'] for r in rows)[len(rows) // 2]}")
    print(f"  sample headings: {[h[:50] for h in headings[3:9]]}")
print(f"\n{client.requests_made} requests to EDGAR this run")
