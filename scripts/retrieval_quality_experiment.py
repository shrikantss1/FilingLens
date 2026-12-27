"""Does an approximate index or compressed vectors change retrieval scores on the real questions?

usage (from the repo root): retrieval_quality_experiment.py [--source md_1024]
Copies the real collection into four (no compression, scalar, binary, product x16; all HNSW m=16,
ef_construct=128), scores the 150 FinanceBench questions on each with approximate search at several settings
(scopes: whole collection, and with the metadata filter), and compares with exact search on the source,
question by question. Index-only differences can only lose results, so the point is to see how much, if any.
Result files: artifacts/results/<collection>_<tag>.json. The copies are deleted at the end.
"""
import argparse
import json
import subprocess
import sys

from filinglens import config
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="md_1024")
args = ap.parse_args()
client = make_client()

COPIES = {"none": "rq_none", "scalar": "rq_scalar", "binary": "rq_binary", "product16": "rq_product16"}
RUNS = [  # (label, collection, tag, evaluate.py flags)
    ("exact search (reference)", args.source, "exact", []),
    ("HNSW, no compression, effort 16", "rq_none", "ef16", ["--hnsw-ef", "16"]),
    ("HNSW, no compression, effort 64", "rq_none", "ef64", ["--hnsw-ef", "64"]),
    ("HNSW, no compression, effort 256", "rq_none", "ef256", ["--hnsw-ef", "256"]),
    ("scalar, re-score, effort 64", "rq_scalar", "ef64_rescore", ["--hnsw-ef", "64", "--rescore", "on", "--oversampling", "1"]),
    ("binary, no re-score, effort 64", "rq_binary", "ef64_norescore", ["--hnsw-ef", "64", "--rescore", "off"]),
    ("binary, re-score x4, effort 64", "rq_binary", "ef64_rescore4", ["--hnsw-ef", "64", "--rescore", "on", "--oversampling", "4"]),
    ("product x16, re-score x4, effort 64", "rq_product16", "ef64_rescore4", ["--hnsw-ef", "64", "--rescore", "on", "--oversampling", "4"]),
]


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        print(done.stderr[-1000:])
        raise SystemExit(f"failed: {' '.join(command[1:4])}")
    return done.stdout


for quant, name in COPIES.items():
    print(run([sys.executable, "scripts/copy_collection.py", args.source, name, "--quant", quant]).strip(), flush=True)
for label, collection, tag, flags in RUNS:
    print(f"scoring: {label}", flush=True)
    run([sys.executable, "scripts/evaluate.py", collection, "--scopes", "corpus", "filtered", "--tag", tag, *flags])

results = {tag_key: json.load(open(config.RESULT_DIR / f"{coll}_{tag}.json")) for _, coll, tag, _ in RUNS
           for tag_key in [(coll, tag)]}
reference = results[(args.source, "exact")]
for scope in ("corpus", "filtered"):
    ref_rr = {q["id"]: q["rr"] for q in reference["scopes"][scope]["per_question"]}
    print(f"\nscope: {scope}")
    print(f"{'setting':<40}{'MRR':>7}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'R@20':>7}{'no hit':>8}   vs exact, question by question")
    for label, coll, tag, _ in RUNS:
        data = results[(coll, tag)]["scopes"][scope]
        m = data["mean"]["ALL"]
        rr = {q["id"]: q["rr"] for q in data["per_question"]}
        up = sum(rr[i] > ref_rr[i] for i in rr)
        down = sum(rr[i] < ref_rr[i] for i in rr)
        print(f"{label:<40}{m['rr']:>7.3f}{m['recall@1']:>7.3f}{m['recall@5']:>7.3f}{m['recall@10']:>7.3f}"
              f"{m['recall@20']:>7.3f}{sum(v == 0 for v in rr.values()):>8}   {up} higher, {down} lower, {len(rr) - up - down} same")
for name in COPIES.values():
    client.delete_collection(name)
print("\ncopies deleted")
