"""Experiment: how many searches per second can each cluster layout serve before latency passes the target?

usage (from the repo root): cluster_loadtest.py [--layouts single auto company] [--target-ms 100] [--seconds 15]
For each layout: loads it into the cluster (cluster_load.py), runs the load test (load_test.py, inside the loadgen
pod) at 1, 2, 4, 8, 16, 32 and 64 concurrent clients for each mix of searches, then deletes the collection.
  single   questions with their filters, and unfiltered
  auto     questions with their filters, and unfiltered
  company  questions with their filters (fan out to all shards), the same naming the company's shard key, and unfiltered
At each level it also reads the Qdrant pods' CPU counters before and after, giving the average cores each pod used
over that level's run (the warm-up is included). Rows go to artifacts/results/phase5_loadtest.jsonl, and a summary
is printed: the highest throughput with p95 latency at or under the target, and where p95 first passes it.
Needs the port-forward on localhost:16333 (for loading), the loadgen pod (deploy/k8s/loadgen.yaml), QDRANT_API_KEY in .env.
"""
import argparse
import json
import subprocess
import sys
import time

from filinglens import config
from filinglens.retrieve import make_cluster_client

ap = argparse.ArgumentParser()
ap.add_argument("--layouts", nargs="*", default=["single", "auto", "company"])
ap.add_argument("--target-ms", type=float, default=100)
ap.add_argument("--seconds", type=float, default=15)
args = ap.parse_args()

LEVELS = [1, 2, 4, 8, 16, 32, 64]
CONFIGS = {"single": [("questions", False), ("unfiltered", False)],
           "auto": [("questions", False), ("unfiltered", False)],
           "company": [("questions", False), ("questions", True), ("unfiltered", False)]}
PODS = ["qdrant-0", "qdrant-1", "qdrant-2"]
out_path = config.RESULT_DIR / "phase5_loadtest.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{' '.join(command[:4])} failed:\n{done.stderr[-800:]}")
    return done.stdout


def cpu_seconds(pod):
    text = run(["kubectl", "exec", pod, "-c", "qdrant", "--", "cat", "/sys/fs/cgroup/cpu.stat"])
    return int(next(l.split()[1] for l in text.splitlines() if l.startswith("usage_usec"))) / 1e6


run(["kubectl", "cp", "scripts/load_test.py", "loadgen:/work/load_test.py"])
run(["kubectl", "cp", "artifacts/scale/loadtest_vectors.npy", "loadgen:/work/loadtest_vectors.npy"])
run(["kubectl", "cp", "artifacts/scale/loadtest_queries.json", "loadgen:/work/loadtest_queries.json"])
memory_limit_mib = int(run(["kubectl", "exec", "qdrant-0", "-c", "qdrant", "--", "cat", "/sys/fs/cgroup/memory.max"])) // 1048576
rows, client = [], make_cluster_client()
for layout in args.layouts:
    name = f"scale_{layout}"
    print(f"\n=== loading {layout}", flush=True)
    print(run([sys.executable, "scripts/cluster_load.py", layout]).strip().splitlines()[-2:], flush=True)
    for mix, routed in CONFIGS[layout]:
        label = f"{layout} / {mix}{' / routed to the company shard' if routed else ''}"
        print(f"--- {label}", flush=True)
        for level in LEVELS:
            before, started = [cpu_seconds(p) for p in PODS], time.time()
            command = ["kubectl", "exec", "loadgen", "--", "python", "/work/load_test.py", "--collection", name,
                       "--mix", mix, "--levels", str(level), "--seconds", str(args.seconds)] + (["--route"] if routed else [])
            line = next(l for l in run(command).splitlines() if l.startswith("{"))
            window = time.time() - started
            row = json.loads(line)
            row.update({"layout": layout, "memory_limit_mib": memory_limit_mib, "pod_cpu_cores": round(sum(cpu_seconds(p) - b for p, b in zip(PODS, before)) / window / len(PODS), 2)})
            rows.append(row)
            open(out_path, "a").write(json.dumps(row) + "\n")
            print(f"  {level:>3} clients: {row['qps']:>7} qps  p50 {row['p50_ms']:>6}  p95 {row['p95_ms']:>6}  "
                  f"p99 {row['p99_ms']:>6} ms  errors {row['errors']}  pod cpu {row['pod_cpu_cores']} of 2.0 cores each", flush=True)
    client.delete_collection(name)

print(f"\n=== summary: highest throughput with p95 at or under {args.target_ms:g} ms")
for key in dict.fromkeys((r["layout"], r["mix"], r["routed"]) for r in rows):
    group = [r for r in rows if (r["layout"], r["mix"], r["routed"]) == key]
    ok = [r for r in group if r["p95_ms"] is not None and r["p95_ms"] <= args.target_ms]
    best = max(ok, key=lambda r: r["qps"]) if ok else None
    over = next((r["concurrency"] for r in group if r["p95_ms"] is None or r["p95_ms"] > args.target_ms), None)
    print(f"{key[0]:<8}{key[1]:<11}{'routed' if key[2] else '':<7}"
          + (f"{best['qps']:>8} qps at {best['concurrency']} clients (p95 {best['p95_ms']} ms)" if best else "never under the target")
          + (f"; p95 passes the target at {over} clients" if over else "; never passes it up to 64 clients")
          + f"; peak {max(r['qps'] for r in group)} qps; errors {sum(r['errors'] for r in group)}")
