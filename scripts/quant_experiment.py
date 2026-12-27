"""Experiment B: what does compressing the vectors cost in recall, and what does it save?

usage (from the repo root): quant_experiment.py VECTORS.npy [--m 16] [--ef-construct 128] [--ef 64 128]
For each setting (none, scalar, binary, product x16, product x32) it builds an index with the same HNSW
settings, measures it at the given search efforts with re-scoring off, on, and on with 4 times oversampling
(where compression is used), then deletes it. Results append to artifacts/results/phase4_builds.jsonl and
phase4_sweeps.jsonl (the label says what was measured). The exact reference is reused from the data file.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("vectors")
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--ef-construct", type=int, default=128)
ap.add_argument("--ef", type=int, nargs="*", default=[64, 128])
args = ap.parse_args()

key = Path(args.vectors).name.replace("_vectors.npy", "")
client, started = make_client(), time.time()
for quant in ["none", "scalar", "binary", "product16", "product32"]:
    name = f"quant_{quant}_{key}".replace("md_1024_", "")
    print(f"\n=== {quant} ({(time.time() - started) / 60:.1f} min in)", flush=True)
    build = [sys.executable, "scripts/hnsw_build.py", name, args.vectors, "--m", str(args.m),
             "--ef-construct", str(args.ef_construct), "--quant", quant]
    variants = [("", [])] if quant == "none" else [
        (",rescore=off", ["--rescore", "off"]),
        (",rescore=on", ["--rescore", "on", "--oversampling", "1"]),
        (",rescore=on,oversampling=4", ["--rescore", "on", "--oversampling", "4"])]
    for command in [build] + [
            [sys.executable, "scripts/hnsw_measure.py", name, "--truth-key", key, "--ef", *map(str, args.ef),
             "--label", f"quant={quant}{suffix}", *flags] for suffix, flags in variants]:
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            print(done.stderr[-800:], flush=True)
            raise SystemExit(f"{command[1]} failed for {name}")
        if command[1].endswith("hnsw_build.py"):
            print([l for l in done.stdout.splitlines() if l.startswith("{")][-1], flush=True)
    client.delete_collection(name)
print(f"\nfinished in {(time.time() - started) / 60:.1f} minutes")
