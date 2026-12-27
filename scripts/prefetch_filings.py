"""Download (and cache) the documents of every filing in a registry, so a test measures processing, not downloading.

usage (from the repo root): prefetch_filings.py [--db state/registry.sqlite]
Uses the EDGAR client's rate limit and its cache in artifacts/edgar/, so a second run makes no requests.
"""
import argparse
import time

from filinglens import config, edgar
from filinglens.registry import Registry

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
args = ap.parse_args()

client, rows, started = edgar.Client(), Registry(args.db).db.execute("SELECT * FROM filings ORDER BY filing_date").fetchall(), time.time()
size = 0
for i, row in enumerate(rows, 1):
    size += len(client.get_bytes(edgar.filing_url(row["cik"], row["accession"], row["document"])))
    if i % 25 == 0:
        print(f"{i}/{len(rows)} filings, {size / 1e6:.0f} MB, {client.requests_made} requests", flush=True)
print(f"{len(rows)} filings, {size / 1e6:.0f} MB, {client.requests_made} requests, {time.time() - started:.0f}s")
