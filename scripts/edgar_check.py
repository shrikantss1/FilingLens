"""Stage 3a: can we reach a filing on EDGAR, match it to one we already have, and read its figures?

usage (from the repo root): edgar_check.py [--ticker MMM] [--doc 3M_2018_10K]
Needs EDGAR_USER_AGENT in the untracked .env file (see filinglens/edgar.py).

1. Looks the company up by ticker and lists its recent 10-K filings.
2. Finds the filing our dataset PDF came from, by the accession number in the dataset's link.
3. Downloads the filing's HTML and checks it holds the same cash flow figure as the evidence in
   the question set (for 3M 2018: purchases of property, plant and equipment, (1,577)).
Responses are cached in artifacts/edgar/, so a second run makes no requests.
"""
import argparse
import html
import re
import time

from filinglens import config, edgar

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="MMM")
ap.add_argument("--doc", default="3M_2018_10K")
args = ap.parse_args()

started = time.time()
client = edgar.Client()

tickers = client.get_json("https://www.sec.gov/files/company_tickers.json")
company = next((c for c in tickers.values() if c["ticker"] == args.ticker), None)
if company is None:
    raise SystemExit(f"ticker {args.ticker} not found")
cik = company["cik_str"]
print(f"{company['title']}: CIK {cik}")

filings = edgar.recent_filings(client.get_json(edgar.submissions_url(cik)))
annual = [f for f in filings if f["form"] == "10-K"]
print(f"\n{len(filings)} recent filings, {len(annual)} of them 10-K. The 10-Ks:")
for f in annual[:10]:
    print(f"  {f['accession']}  filed {f['filing_date']}  period {f['report_date']}  {f['document']}")

link = config.documents()[args.doc]["doc_link"]
accession = edgar.find_accession(link)
print(f"\nDataset document {args.doc}: link has accession {accession}")
match = next((f for f in filings if f["accession"] == accession), None)
if match is None:
    raise SystemExit("that accession is not among the recent filings (older filings need the history files)")
print(f"matches EDGAR: form {match['form']}, filed {match['filing_date']}, period {match['report_date']}, "
      f"document {match['document']}")

raw = client.get_bytes(edgar.filing_url(cik, accession, match["document"]))
page = raw.decode("utf-8", errors="replace")
text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())
print(f"\nHTML: {len(raw) / 1e6:.1f} MB, {page.lower().count('<table')} tables")

phrase = "Purchases of property, plant and equipment"
at = [m.start() for m in re.finditer(re.escape(phrase), text)]
nearby = [text[i:i + 120] for i in at if "1,577" in text[i:i + 120]]
print(f"'{phrase}' appears {len(at)} times; with (1,577) right after it: {len(nearby)}")
if nearby:
    print("  e.g.:", nearby[0])
items = sorted({m.group(1) for m in re.finditer(r"Item\s+(\d+[AB]?)\.", text)}, key=lambda i: (int(re.sub(r"\D", "", i)), i))
print(f"Item headings found ({len(items)}): {items}")
print(f"\n{client.requests_made} requests to EDGAR this run, {time.time() - started:.1f} s")
