"""The live feed: find new filings of the watched companies and make them searchable.

usage (from the repo root):
  live_feed.py [--interval 600] [--since DATE] [--tickers MMM AAPL ...] [--limit N] [--accessions A B ...]
               [--collection live] [--db state/registry.sqlite]
Without --interval it runs one cycle and exits. With --interval N it repeats every N seconds until you
press Ctrl-C. A cycle:
  1. asks EDGAR for each watched company's recent filings (config/watchlist.csv, active companies) and
     records the ones not seen before in the registry (10-K, 10-Q and their amendments only);
  2. for each filing still pending, oldest first: downloads the HTML, parses and chunks it, embeds the
     chunks, adds them to the live collection and hides chunks that a later amendment replaced.
Safe to stop and restart: the registry remembers what is done, and failed filings are retried (3 tries).
Run one copy only. --accessions limits step 2 to those filings. --since defaults to 14 days ago.
"""
import argparse
import csv
import datetime
import statistics
import time

from filinglens import config, edgar
from filinglens.chunking import make_chunker
from filinglens.embed import load_model
from filinglens.html_parse import chunk_filing, parse_filing_html
from filinglens.ingest import ingest_filing
from filinglens.live import run_cycle
from filinglens.registry import Registry
from filinglens.retrieve import make_client
from filinglens.store import ensure_live_collection

ap = argparse.ArgumentParser()
ap.add_argument("--interval", type=int)
ap.add_argument("--since", default=(datetime.date.today() - datetime.timedelta(days=14)).isoformat())
ap.add_argument("--tickers", nargs="*")
ap.add_argument("--limit", type=int)
ap.add_argument("--accessions", nargs="*")
ap.add_argument("--collection", default="live")
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
args = ap.parse_args()

with open(config.ROOT / "config" / "watchlist.csv") as f:
    watch = [r for r in csv.DictReader(f) if r["active"] == "yes" and (not args.tickers or r["ticker"] in args.tickers)]
if not watch:
    raise SystemExit("no watched company matches")

registry, edgar_client, qdrant = Registry(args.db), edgar.Client(), make_client()
ensure_live_collection(qdrant, args.collection, 1024)  # BGE-M3 vectors have 1,024 dimensions
models_loaded = {}


def models():
    """Load the embedding model and chunker on first use: a cycle with nothing pending needs neither."""
    if not models_loaded:
        models_loaded.update(embedder=load_model(), chunker=make_chunker("markdown", 1024))
    return models_loaded


def ingest_one(filing):
    started = time.time()
    m = models()
    result = ingest_filing(
        filing, client=qdrant, collection=args.collection, registry=registry,
        download=lambda f: edgar_client.get_bytes(edgar.filing_url(f["cik"], f["accession"], f["document"])),
        embed=lambda texts: m["embedder"].encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False),
        build_rows=lambda raw: list(chunk_filing(parse_filing_html(raw), m["chunker"])))
    seconds = time.time() - started
    detail = (f"{result['chunks']} chunks, {result['older_chunks_hidden']} older and {result['own_chunks_hidden']} own "
              f"chunks hidden" if result["status"] == "embedded" else result.get("error", ""))
    print(f"  {result['status']:<9}{filing['company']:<20}{filing['form']:<7}period {filing['period_end']} "
          f"{filing['accession']}  {seconds:.0f}s  {detail}", flush=True)
    return result


def lag_hours(accession):
    row = registry.get(accession)
    parse = lambda t: datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))
    return (parse(row["embedded_at"]) - parse(row["accepted_at"])).total_seconds() / 3600


def cycle():
    print(f"\n[{datetime.datetime.now().isoformat(timespec='seconds')}] cycle: {len(watch)} companies, since {args.since}")
    outcome = run_cycle(registry, edgar_client, watch, args.since, ingest_one, limit=args.limit,
                        only=set(args.accessions) if args.accessions else None)
    print(f"{len(outcome['new'])} new filings recorded; processed {len(outcome['processed'])}: "
          f"{outcome['embedded']} embedded, {outcome['failed']} failed, {outcome['skipped']} skipped | "
          f"registry {registry.counts()}")
    lags = [lag_hours(f["accession"]) for f, r in outcome["processed"] if r["status"] == "embedded"]
    if lags:
        print(f"time from EDGAR accepting a filing to it being searchable: median {statistics.median(lags):.1f} h "
              f"(max {max(lags):.1f} h; this is large for filings that were already days old)")


try:
    cycle()
    while args.interval:
        time.sleep(args.interval)
        cycle()
except KeyboardInterrupt:
    print("\nstopped; the registry keeps what was done")
