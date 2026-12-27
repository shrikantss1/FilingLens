"""Watch EDGAR for new filings of the watched companies and put them on the Kafka queue.

usage (from the repo root): feed_watcher.py [--interval 60] [--since-days 14] [--reconcile-hours 6]
                                            [--requeue-pending] [--duration-hours H] [--once]
                                            [--db state/registry.sqlite] [--topic filings.discovered]
Every --interval seconds it reads EDGAR's "latest filings" feeds for 10-K and 10-Q (2 requests, whatever the number
of companies), keeps the entries of watched companies (config/watchlist.csv, active ones) that the registry has not
seen, records them in the registry and publishes them. Every --reconcile-hours it also asks EDGAR for each watched
company's recent filings, which catches anything missed while this was not running, and publishes any filing that was
recorded but never queued. --requeue-pending publishes everything pending at the start. The workers
(ingest_worker.py) do the rest. --once does one poll and exits.
"""
import argparse
import csv
import datetime
import time

from filinglens import config, edgar, feed, filing_queue, live
from filinglens.registry import Registry

ap = argparse.ArgumentParser()
ap.add_argument("--interval", type=int, default=60)
ap.add_argument("--since-days", type=int, default=14)
ap.add_argument("--reconcile-hours", type=float, default=6)
ap.add_argument("--requeue-pending", action="store_true")
ap.add_argument("--duration-hours", type=float)
ap.add_argument("--once", action="store_true")
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
ap.add_argument("--topic", default=filing_queue.TOPIC)
args = ap.parse_args()

with open(config.ROOT / "config" / "watchlist.csv") as f:
    watch = [r for r in csv.DictReader(f) if r["active"] == "yes"]
by_cik = {int(r["cik"]): r for r in watch}
registry, client = Registry(args.db), edgar.Client()
filing_queue.ensure_topics({args.topic: 3, filing_queue.FAILED_TOPIC: 1})
producer = filing_queue.make_producer()
since = lambda: (datetime.date.today() - datetime.timedelta(days=args.since_days)).isoformat()


def publish(rows):
    for row in rows:
        filing_queue.publish(producer, args.topic, registry.get(row["accession"]))
        registry.mark_queued(row["accession"])
    producer.flush(30)
    return len(rows)


def stamp():
    return time.strftime("%H:%M:%S")


if args.requeue_pending:
    print(f"[{stamp()}] requeued {publish(registry.pending())} pending filings", flush=True)
end = time.time() + args.duration_hours * 3600 if args.duration_hours else None
next_reconcile = time.time() + args.reconcile_hours * 3600
polls = 0
try:
    while True:
        try:
            entries = feed.latest(client)
            mine = [e for e in entries if e["cik"] in by_cik]
            added = live.detect_from_feed(registry, client, by_cik, entries)
            queued = publish(added)
            polls += 1
            print(f"[{stamp()}] poll {polls}: {len(entries)} feed entries, {len(mine)} of watched companies, "
                  f"{len(added)} new, {queued} queued", flush=True)
            if time.time() >= next_reconcile:
                found = live.discover(registry, client, watch, since())
                unqueued = [r for r in registry.pending() if r["queued_at"] is None]
                print(f"[{stamp()}] reconciliation: {len(found)} filings found that the feed missed, "
                      f"{publish(unqueued)} queued", flush=True)
                next_reconcile = time.time() + args.reconcile_hours * 3600
        except Exception as exc:  # noqa: BLE001 - a bad poll (network, EDGAR) must not stop the watcher
            print(f"[{stamp()}] poll failed: {type(exc).__name__}: {exc}", flush=True)
        if args.once or (end and time.time() >= end):
            break
        time.sleep(args.interval)
except KeyboardInterrupt:
    print("stopped", flush=True)
