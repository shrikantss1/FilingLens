"""A snapshot of the live feed: the registry, how fresh the filings are, and the queue.

usage (from the repo root): feed_status.py [--db state/registry.sqlite] [--group ingest-workers]
Prints filings by status; for embedded filings the freshness lag (EDGAR accepting the filing to it being searchable),
the time it waited in the queue and the time a worker spent on it; failures; and, if Kafka is reachable, how many
messages are waiting on the queue and on the failed topic.
"""
import argparse
import datetime
import statistics

from filinglens import config, filing_queue
from filinglens.registry import Registry

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
ap.add_argument("--group", default="ingest-workers")
args = ap.parse_args()
registry = Registry(args.db)
rows = [dict(r) for r in registry.db.execute("SELECT * FROM filings")]
print(f"registry {args.db}: {len(rows)} filings, by status {registry.counts()}")

parse = lambda t: datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))


def summary(label, values, unit, divisor):
    if values:
        values = sorted(v / divisor for v in values)
        print(f"  {label:<44}median {statistics.median(values):.1f} {unit}, p95 {values[min(len(values) - 1, int(0.95 * len(values)))]:.1f}, "
              f"max {values[-1]:.1f}  ({len(values)} filings)")


embedded = [r for r in rows if r["status"] == "embedded" and r["embedded_at"]]
summary("accepted by EDGAR to searchable", [(parse(r["embedded_at"]) - parse(r["accepted_at"])).total_seconds()
                                            for r in embedded if r["accepted_at"]], "hours", 3600)
summary("waited in the queue", [(parse(r["started_at"]) - parse(r["queued_at"])).total_seconds()
                                for r in embedded if r["queued_at"] and r["started_at"]], "seconds", 1)
summary("a worker's time on the filing", [(parse(r["embedded_at"]) - parse(r["started_at"])).total_seconds()
                                          for r in embedded if r["started_at"]], "seconds", 1)
failing = [r for r in rows if r["status"] == "failed"]
print(f"failures: {len(failing)}" + "".join(f"\n  {r['accession']} {r['company']} {r['form']} attempts {r['attempts']}: {r['last_error']}" for r in failing[:5]))
try:
    print(f"queue: {filing_queue.depth(args.group, filing_queue.TOPIC)} messages not yet done on {filing_queue.TOPIC}")
    print(f"       {filing_queue.depth('status-inspector', filing_queue.FAILED_TOPIC)} messages on {filing_queue.FAILED_TOPIC} (all that ever failed)")
except Exception as exc:  # noqa: BLE001
    print(f"queue: Kafka not reachable ({type(exc).__name__})")
