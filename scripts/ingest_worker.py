"""A worker: take filings off the Kafka queue and make them searchable in Qdrant.

usage (from the repo root):
  ingest_worker.py [--topic filings.discovered] [--group ingest-workers] [--collection live]
                   [--db state/registry.sqlite] [--name w1] [--max-idle-seconds 0]
Run as many as you like with the same --group: Kafka shares the topic's partitions among them, and all filings of
one company go to one worker. For each message: ingest the filing (download, parse, embed, store; amendments hide
the original's chunks), update the registry, then commit the message. A filing that fails is put back on the queue
(after a short wait) until it has used its 3 attempts, then goes to the filings.failed topic. A worker that is
killed mid-filing loses nothing: Kafka hands the message to another worker, and processing is repeatable.
Stops on Ctrl-C or SIGTERM after the filing in hand; with --max-idle-seconds N it also stops after N seconds with
no message. Needs Kafka (docker compose up -d kafka) and Qdrant.
"""
import argparse
import json
import signal
import time

from filinglens import config, edgar, filing_queue
from filinglens.registry import Registry
from filinglens.retrieve import make_client
from filinglens.runtime import build_ingestor
from filinglens.store import ensure_live_collection
from filinglens.worker import process

ap = argparse.ArgumentParser()
ap.add_argument("--topic", default=filing_queue.TOPIC)
ap.add_argument("--group", default="ingest-workers")
ap.add_argument("--collection", default="live")
ap.add_argument("--db", default=str(config.STATE_DIR / "registry.sqlite"))
ap.add_argument("--name", default="worker")
ap.add_argument("--max-idle-seconds", type=float, default=0)
args = ap.parse_args()

registry, qdrant = Registry(args.db), make_client()
ensure_live_collection(qdrant, args.collection, 1024)
ingest_one = build_ingestor(args.collection, registry, qdrant, edgar.Client(), name=args.name)
producer, consumer = filing_queue.make_producer(), filing_queue.make_consumer(args.group, args.topic)
stopping = []
for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda *_: stopping.append(True))

print(f"[{args.name}] listening on {args.topic} as group {args.group}, collection {args.collection}", flush=True)
last_message = time.time()
try:
    while not stopping:
        msg = consumer.poll(1.0)
        if msg is None:
            if args.max_idle_seconds and time.time() - last_message > args.max_idle_seconds:
                print(f"[{args.name}] no message for {args.max_idle_seconds:g} s, stopping", flush=True)
                break
            continue
        if msg.error():
            print(f"[{args.name}] queue error: {msg.error()}", flush=True)
            continue
        last_message = time.time()
        filing = json.loads(msg.value())
        outcome = process(registry, filing, ingest_one)
        if outcome == "retry":
            time.sleep(3 * registry.get(filing["accession"])["attempts"])
            filing_queue.publish(producer, args.topic, filing)
        elif outcome == "dead":
            filing_queue.publish(producer, filing_queue.FAILED_TOPIC, filing,
                                 error=registry.get(filing["accession"])["last_error"])
        producer.flush(30)  # anything we put on a queue is safe before this message is committed
        consumer.commit(message=msg, asynchronous=False)
finally:
    consumer.close()
    print(f"[{args.name}] stopped", flush=True)
