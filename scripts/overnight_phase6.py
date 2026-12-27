"""The unattended overnight run for phase 6. Run it under caffeinate with the Mac plugged in.

usage (from the repo root): overnight_phase6.py [--soak-hours 3]
  1. Scaling test: the same 40 filings (seed 0) replayed through Kafka with 1, then 2, then 3 workers.
  2. Replay of all the filings in the test registry (151) with the worker count that gave the most filings per hour.
  3. Soak: the live watcher (scripts/feed_watcher.py) and one worker run against the real registry and the live
     collection for --soak-hours, with the status script printing every 30 minutes.
Each step's output goes to artifacts/overnight/. A step that fails does not stop the next one.
Results of 1 and 2 are appended to artifacts/results/phase6_burst.jsonl by burst_test.py.
"""
import argparse
import json
import subprocess
import sys
import time

from filinglens import config

ap = argparse.ArgumentParser()
ap.add_argument("--soak-hours", type=float, default=3)
args = ap.parse_args()
out = config.ROOT / "artifacts" / "overnight"
out.mkdir(parents=True, exist_ok=True)


def run(name, command, timeout=None):
    started = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start {name}", flush=True)
    with open(out / f"{name}.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
    print(f"[{time.strftime('%H:%M:%S')}] end {name}: exit {code}, {(time.time() - started) / 60:.0f} min", flush=True)
    return code


results = config.RESULT_DIR / "phase6_burst.jsonl"
for n in (1, 2, 3):
    run(f"scaling_{n}_workers", [sys.executable, "scripts/burst_test.py", "--workers", str(n), "--filings", "40", "--seed", "0"])

runs = [json.loads(l) for l in open(results)] if results.exists() else []
scaling = [r for r in runs if r["filings"] == 40 and r["seed"] == 0 and not r["killed_a_worker"] and r["embedded"] == 40][-3:]
best = max(scaling, key=lambda r: r["filings_per_hour"])["workers"] if scaling else 1
print(f"fastest of the scaling runs: {best} workers", flush=True)
run("replay_all_filings", [sys.executable, "scripts/burst_test.py", "--workers", str(best), "--filings", "0"])

if (config.ROOT / "scripts" / "feed_watcher.py").exists():
    from filinglens import filing_queue

    filing_queue.ensure_topics({filing_queue.TOPIC: 3, filing_queue.FAILED_TOPIC: 1})
    deadline = time.time() + args.soak_hours * 3600
    watcher = subprocess.Popen([sys.executable, "scripts/feed_watcher.py", "--interval", "60", "--since-days", "14",
                                "--requeue-pending"],
                               stdout=open(out / "soak_watcher.log", "w"), stderr=subprocess.STDOUT)
    worker = subprocess.Popen([sys.executable, "scripts/ingest_worker.py", "--name", "soak-worker"],
                              stdout=open(out / "soak_worker.log", "w"), stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] soak started for {args.soak_hours:g} h", flush=True)
    while time.time() < deadline:
        time.sleep(1800)
        run(f"soak_status_{time.strftime('%H%M')}", [sys.executable, "scripts/feed_status.py"])
        for name, p in (("watcher", watcher), ("worker", worker)):
            if p.poll() is not None:
                print(f"  {name} has exited with code {p.returncode}", flush=True)
    for p in (watcher, worker):
        if p.poll() is None:
            p.terminate()
    run("soak_status_final", [sys.executable, "scripts/feed_status.py"])
else:
    print("scripts/feed_watcher.py was not found; the soak step was skipped", flush=True)
print(f"[{time.strftime('%H:%M:%S')}] overnight run finished", flush=True)
