"""Put filings from a registry onto the Kafka queue.

usage (from the repo root): publish_filings.py [--db state/registry.sqlite] [--topic filings.discovered]
                                               [--accessions A B ...] [--limit N]
Publishes the filings that are still pending (discovered, half done, or failed with attempts left), oldest
first, or just the ones named. Each is recorded as queued in the registry. The message key is the company's CIK.
"""
import argparse

from filinglens import config, filing_queue
from filinglens.registry import Registry

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
ap.add_argument("--topic", default=filing_queue.TOPIC)
ap.add_argument("--accessions", nargs="*")
ap.add_argument("--limit", type=int)
args = ap.parse_args()

registry = Registry(args.db)
filing_queue.ensure_topics({filing_queue.TOPIC: 3, filing_queue.FAILED_TOPIC: 1})
pending = [f for f in registry.pending() if not args.accessions or f["accession"] in args.accessions]
if args.limit:
    pending = pending[:args.limit]
producer = filing_queue.make_producer()
for filing in pending:
    filing_queue.publish(producer, args.topic, filing)
    registry.mark_queued(filing["accession"])
producer.flush(30)
print(f"published {len(pending)} filings to {args.topic}")
