"""Experiment C: switch the collection behind an alias while searches are running. Do any fail?

usage (from the repo root): alias_swap_experiment.py [A] [B] [--seconds 60] [--qps 20]       default A=md_1024, B=md_512
An alias is a name that points to a collection. Searches use the alias. The script points it at A, sends
steady searches (the 150 question vectors, round and round), then after a third of the time switches the alias
to B in ONE request (delete the alias and create it again at B, which Qdrant does atomically), and after
two thirds switches back to A. A and B must hold vectors of the same size.
Every answer is attributed to A or B by comparing its top result with what A and B return for that same
question when asked directly. It reports failed and empty searches, answers that match neither collection,
how many searches were answered by each collection in each period, how long the swap request took, and the
latency around the swaps.
"""
import argparse
import threading
import time

import numpy as np
from qdrant_client import models

from filinglens import config
from filinglens.retrieve import make_client

ap = argparse.ArgumentParser()
ap.add_argument("a", nargs="?", default="md_1024")
ap.add_argument("b", nargs="?", default="md_512")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--qps", type=float, default=20)
args = ap.parse_args()
ALIAS = "swap_test_alias"

queries = np.load(config.ROOT / "artifacts" / "scale" / "queries.npz")["questions"]
admin = make_client()


def top1(client, target, vector):
    hits = client.query_points(target, query=vector.tolist(), limit=1, with_payload=False,
                               search_params=models.SearchParams(exact=True)).points
    return hits[0].id if hits else None


expected = {name: [top1(admin, name, v) for v in queries] for name in (args.a, args.b)}
distinct = [i for i in range(len(queries)) if expected[args.a][i] != expected[args.b][i]]
print(f"{len(distinct)} of {len(queries)} questions have a different top result in {args.a} and {args.b}, "
      f"so their answers can be attributed", flush=True)


def point_alias_at(target, remove_first):
    operations = [models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=target, alias_name=ALIAS))]
    if remove_first:
        operations.insert(0, models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS)))
    started = time.perf_counter()
    admin.update_collection_aliases(change_aliases_operations=operations)
    return time.perf_counter() - started


for existing in admin.get_aliases().aliases:  # leftover from an earlier run
    if existing.alias_name == ALIAS:
        admin.update_collection_aliases(change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS))])
point_alias_at(args.a, remove_first=False)

records, stop = [], threading.Event()


def worker():
    client, n, begun = make_client(), 0, time.monotonic()
    while not stop.is_set():
        due = begun + n / args.qps
        time.sleep(max(0, due - time.monotonic()))
        i = n % len(queries)
        sent = time.monotonic()
        try:
            found, error = top1(client, ALIAS, queries[i]), None
        except Exception as exc:  # noqa: BLE001 - any failure counts
            found, error = None, f"{type(exc).__name__}: {exc}"
        records.append({"sent": sent, "ms": (time.monotonic() - sent) * 1000, "i": i, "id": found, "error": error})
        n += 1


thread = threading.Thread(target=worker)
thread.start()
origin = time.monotonic()
time.sleep(args.seconds / 3)
swap1_at, swap1_s = time.monotonic(), point_alias_at(args.b, remove_first=True)
time.sleep(args.seconds / 3)
swap2_at, swap2_s = time.monotonic(), point_alias_at(args.a, remove_first=True)
time.sleep(args.seconds / 3)
stop.set()
thread.join()
admin.update_collection_aliases(change_aliases_operations=[models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS))])


def served_by(r):
    if r["error"]:
        return "error"
    if r["id"] is None:
        return "empty"
    if r["i"] not in distinct:
        return "ambiguous"
    return args.a if r["id"] == expected[args.a][r["i"]] else args.b if r["id"] == expected[args.b][r["i"]] else "neither"


periods = {"before the first swap": (0, swap1_at), "between the swaps": (swap1_at, swap2_at), "after the second swap": (swap2_at, 1e18)}
print(f"\n{len(records)} searches in {args.seconds:.0f} s; swap requests took {swap1_s * 1000:.0f} ms and {swap2_s * 1000:.0f} ms\n")
print(f"{'period':<24}{'searches':>9}  answered by (ambiguous questions not counted)")
for label, (lo, hi) in periods.items():
    group = [r for r in records if lo <= r["sent"] < hi]
    counts = {}
    for r in group:
        counts[served_by(r)] = counts.get(served_by(r), 0) + 1
    print(f"{label:<24}{len(group):>9}  {({k: v for k, v in sorted(counts.items()) if k != 'ambiguous'})}")
bad = [r for r in records if r["error"] or r["id"] is None or served_by(r) == "neither"]
print(f"\nfailed, empty or unattributable searches: {len(bad)} of {len(records)}")
for r in bad[:3]:
    print("  ", r["error"] or ("empty" if r["id"] is None else "matches neither collection"))
for label, at in (("first swap", swap1_at), ("second swap", swap2_at)):
    near = [r["ms"] for r in records if abs(r["sent"] - at) < 0.5]
    far = [r["ms"] for r in records if abs(r["sent"] - at) >= 0.5]
    print(f"latency within 0.5 s of the {label}: p50 {np.percentile(near, 50):.1f} ms, max {max(near):.1f} ms "
          f"| elsewhere: p50 {np.percentile(far, 50):.1f} ms, p95 {np.percentile(far, 95):.1f} ms")
