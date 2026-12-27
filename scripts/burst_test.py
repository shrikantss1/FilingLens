"""Replay a burst of filings through Kafka and the workers, and measure it.

usage (from the repo root): burst_test.py --workers N [--filings 40] [--seed 0] [--db state/registry_test.sqlite]
                                          [--collection live_test] [--kill-worker-after SECONDS]
Takes --filings filings from the test registry (a seeded random sample, the same for the same seed; 0 = all),
puts them back to "discovered", recreates the test collection, creates a fresh topic and consumer group, starts N
workers, then publishes all the filings at once, like an earnings-season burst. It reports progress every 10 s, and
at the end: wall time, filings per hour, chunks per second, queue wait and processing time per filing, failures,
and a check that every filing's chunks are in Qdrant exactly once. With --kill-worker-after the first worker is
killed (SIGKILL) that many seconds after the start; its filing must be redelivered to another worker.
The registry and collection are throwaway test ones, never state/registry.sqlite or the live collection.
Results are appended to artifacts/results/phase6_burst.jsonl. Worker logs are in artifacts/burst_logs/.
"""
import argparse
import datetime
import json
import random
import statistics
import subprocess
import sys
import time

from qdrant_client import models

from filinglens import config, filing_queue
from filinglens.registry import MAX_ATTEMPTS, Registry
from filinglens.retrieve import make_client
from filinglens.store import ensure_live_collection

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, required=True)
ap.add_argument("--filings", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--db", default=str(config.STATE_DIR / "registry_test.sqlite"))
ap.add_argument("--collection", default="live_test")
ap.add_argument("--kill-worker-after", type=float)
ap.add_argument("--timeout-minutes", type=float, default=240)
args = ap.parse_args()

if "registry.sqlite" in args.db.split("/")[-1] and "test" not in args.db or args.collection == "live":
    raise SystemExit("refusing to run a burst test on the real registry or the live collection")

registry, qdrant = Registry(args.db), make_client()
everything = sorted(r["accession"] for r in registry.db.execute("SELECT accession FROM filings"))
chosen = everything if not args.filings or args.filings >= len(everything) else sorted(
    random.Random(args.seed).sample(everything, args.filings))
registry.reset(chosen)
if qdrant.collection_exists(args.collection):
    qdrant.delete_collection(args.collection)
ensure_live_collection(qdrant, args.collection, 1024)

run = time.strftime("%Y%m%d-%H%M%S")
topic, group = f"filings.burst.{run}", f"burst-{run}"
filing_queue.ensure_topics({topic: 3, filing_queue.FAILED_TOPIC: 1})
log_dir = config.ROOT / "artifacts" / "burst_logs"
log_dir.mkdir(parents=True, exist_ok=True)
workers = []
for k in range(args.workers):
    log = open(log_dir / f"{run}_w{k}.log", "w")
    workers.append(subprocess.Popen(
        [sys.executable, "scripts/ingest_worker.py", "--topic", topic, "--group", group, "--collection", args.collection,
         "--db", args.db, "--name", f"w{k}", "--max-idle-seconds", "90"], stdout=log, stderr=subprocess.STDOUT))
for k in range(args.workers):  # wait until each worker is listening
    for _ in range(120):
        if "listening" in open(log_dir / f"{run}_w{k}.log").read():
            break
        time.sleep(1)
time.sleep(6)  # let Kafka share the partitions out

producer, rows = filing_queue.make_producer(), {r["accession"]: dict(r) for r in registry.db.execute("SELECT * FROM filings")}
t0 = time.time()
for accession in chosen:
    filing_queue.publish(producer, topic, rows[accession])
    registry.mark_queued(accession)
producer.flush(30)
print(f"run {run}: {len(chosen)} filings published, {args.workers} workers", flush=True)


def terminal(row):
    return row["status"] in ("embedded", "skipped") or (row["status"] == "failed" and row["attempts"] >= MAX_ATTEMPTS)


killed = False
while True:
    time.sleep(10)
    states = [registry.get(a) for a in chosen]
    done = sum(terminal(s) for s in states)
    busy = sum(s["status"] == "parsed" for s in states)
    print(f"  {time.time() - t0:>6.0f}s  done {done}/{len(chosen)}  parsing/embedding {busy}  waiting {len(chosen) - done - busy}", flush=True)
    if args.kill_worker_after and not killed and time.time() - t0 >= args.kill_worker_after:
        workers[0].kill()
        killed = True
        print("  -- killed worker w0 (SIGKILL)", flush=True)
    if done == len(chosen) or time.time() - t0 > args.timeout_minutes * 60:
        break
    if all(w.poll() is not None for w in workers):
        print("  -- every worker has stopped before the filings were done; ending the run", flush=True)
        break
wall = time.time() - t0
for w in workers:
    if w.poll() is None:
        w.terminate()
for w in workers:
    try:
        w.wait(timeout=120)
    except subprocess.TimeoutExpired:
        w.kill()
filing_queue.delete_topics([topic])

parse = lambda t: datetime.datetime.fromisoformat(t)
final = [registry.get(a) for a in chosen]
embedded = [r for r in final if r["status"] == "embedded"]
wait = [(parse(r["started_at"]) - parse(r["queued_at"])).total_seconds() for r in embedded]
work = [(parse(r["embedded_at"]) - parse(r["started_at"])).total_seconds() for r in embedded]
total = [(parse(r["embedded_at"]) - parse(r["queued_at"])).total_seconds() for r in embedded]
chunks = sum(r["chunk_count"] or 0 for r in embedded)
missing, extra = [], []
for r in embedded:
    n = qdrant.count(args.collection, exact=True, count_filter=models.Filter(must=[
        models.FieldCondition(key="accession", match=models.MatchValue(value=r["accession"]))])).count
    if n < r["chunk_count"]:
        missing.append((r["accession"], n, r["chunk_count"]))
    elif n > r["chunk_count"]:
        extra.append((r["accession"], n, r["chunk_count"]))
per_worker = {f"w{k}": open(log_dir / f"{run}_w{k}.log").read().count("] embedded") for k in range(args.workers)}
pct = lambda v, p: round(sorted(v)[min(len(v) - 1, int(p / 100 * len(v)))], 1) if v else None
result = {"run": run, "workers": args.workers, "filings": len(chosen), "embedded": len(embedded),
          "failed": sum(r["status"] == "failed" for r in final), "skipped": sum(r["status"] == "skipped" for r in final),
          "wall_s": round(wall), "filings_per_hour": round(len(embedded) / wall * 3600, 1), "chunks": chunks,
          "chunks_per_s": round(chunks / wall, 2), "wait_p50_s": pct(wait, 50), "wait_p95_s": pct(wait, 95),
          "work_p50_s": pct(work, 50), "work_p95_s": pct(work, 95), "total_p50_s": pct(total, 50),
          "total_p95_s": pct(total, 95), "total_max_s": round(max(total), 1) if total else None,
          "per_worker_filings": per_worker, "chunks_missing": missing, "chunks_extra": extra,
          "killed_a_worker": killed, "seed": args.seed}
print("\n" + json.dumps(result, indent=1), flush=True)
with open(config.RESULT_DIR / "phase6_burst.jsonl", "a") as f:
    f.write(json.dumps(result) + "\n")
