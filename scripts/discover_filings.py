"""Find the watched companies' 10-K and 10-Q filings (and amendments) and record the new ones.

usage (from the repo root): discover_filings.py [--tickers MMM AAPL ...] [--since 2026-10-01] [--db PATH]
Reads config/watchlist.csv (active companies only; --tickers narrows it), asks EDGAR for each
company's recent filings (1 request each, cached), and adds the ones filed on or after --since
that the registry has not seen. Running it again adds nothing. The registry defaults to
state/registry.sqlite. This only records filings; downloading and embedding them is stage 3e.
"""
import argparse
import collections
import csv

from filinglens import config, edgar
from filinglens.registry import Registry, discover_filings

ap = argparse.ArgumentParser()
ap.add_argument("--tickers", nargs="*")
ap.add_argument("--since", default="2026-10-01")
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
args = ap.parse_args()

with open(config.ROOT / "config" / "watchlist.csv") as f:
    watch = [r for r in csv.DictReader(f) if r["active"] == "yes" and (not args.tickers or r["ticker"] in args.tickers)]
if not watch:
    raise SystemExit("no watched company matches")

registry, client = Registry(args.db), edgar.Client()
new_total = known_total = 0
by_form = collections.Counter()
print(f"watching {len(watch)} companies, filings since {args.since}, registry {args.db}\n")
for row in watch:
    subs = client.get_json(edgar.submissions_url(row["cik"]))
    found = discover_filings(subs, {"cik": row["cik"], "company": row["company"], "ticker": row["ticker"]}, args.since)
    new = registry.add_new(found)
    new_total, known_total = new_total + len(new), known_total + len(found) - len(new)
    by_form.update(f["form"] for f in new)
    if new:
        print(f"{row['company']:<22}{len(new):>2} new  " + ", ".join(f"{f['form']} {f['period_end']}" for f in new))

print(f"\n{new_total} new filings, {known_total} already known; new by form: {dict(by_form)}")
print(f"registry now: {registry.counts()}")
linked = registry.db.execute("SELECT COUNT(*) FROM filings WHERE is_amendment = 1").fetchone()[0]
with_original = registry.db.execute("SELECT COUNT(*) FROM filings WHERE is_amendment = 1 AND amends IS NOT NULL").fetchone()[0]
print(f"amendments: {linked}, of which linked to an original in the registry: {with_original}")
print(f"{client.requests_made} requests to EDGAR this run")
