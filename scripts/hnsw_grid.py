"""Run the HNSW sweep: build an index for each combination of m and ef_construct, measure it, delete it.

usage (from the repo root): hnsw_grid.py VECTORS.npy [--m 8 16 32] [--ef-construct 64 128 256]
Each combination calls hnsw_build.py and hnsw_measure.py (results go to artifacts/results/phase4_builds.jsonl
and phase4_sweeps.jsonl), then removes its collection so only one index is in memory at a time. The exact
reference results are computed once for the data file and reused.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("vectors")
ap.add_argument("--m", type=int, nargs="*", default=[8, 16, 32])
ap.add_argument("--ef-construct", type=int, nargs="*", default=[64, 128, 256])
args = ap.parse_args()

key = Path(args.vectors).name.replace("_vectors.npy", "")
client, started = make_client(), time.time()
for m in args.m:
    for ef_construct in args.ef_construct:
        name = f"grid_{key}_m{m}_e{ef_construct}".replace("md_1024_", "")
        print(f"\n=== m={m} ef_construct={ef_construct} ({(time.time() - started) / 60:.1f} min in)", flush=True)
        for command in (
            [sys.executable, "scripts/hnsw_build.py", name, args.vectors, "--m", str(m), "--ef-construct", str(ef_construct)],
            [sys.executable, "scripts/hnsw_measure.py", name, "--truth-key", key, "--label", f"m={m},ef_construct={ef_construct}"],
        ):
            done = subprocess.run(command, capture_output=True, text=True)
            lines = [l for l in done.stdout.splitlines() if l.startswith("{") and "hnsw_ef" not in l or l.startswith("uploaded")]
            print("\n".join(lines[-2:]), flush=True)
            if done.returncode:
                print(done.stderr[-800:], flush=True)
                raise SystemExit(f"{command[1]} failed for {name}")
        client.delete_collection(name)
print(f"\nfinished in {(time.time() - started) / 60:.1f} minutes")
