"""Write the queries for the load test: 500 vectors, and for the 150 questions the metadata filter and company.

usage (from the repo root): loadtest_queries.py
Writes artifacts/scale/loadtest_vectors.npy and loadtest_queries.json. load_test.py runs inside a pod without this
package, so the filters are saved as plain JSON (what qdrant_client.models.Filter reads).
"""
import json

import numpy as np

from filinglens import config
from filinglens.query_filter import parse_question, to_qdrant_filter

data = np.load(config.ROOT / "artifacts" / "scale" / "queries.npz")
vectors = np.vstack([data["questions"], data["chunks"]]).astype(np.float32)
entries = []
for i, q in enumerate(config.questions()):
    spec = parse_question(q["question"])
    flt = to_qdrant_filter(spec)
    entries.append({"i": i, "filter": flt.model_dump(exclude_none=True) if flt else None,
                    "shard_keys": sorted(spec["companies"]) if spec["companies"] else None})
entries += [{"i": i, "filter": None, "shard_keys": None} for i in range(len(entries), len(vectors))]
out = config.ROOT / "artifacts" / "scale"
np.save(out / "loadtest_vectors.npy", vectors)
json.dump(entries, open(out / "loadtest_queries.json", "w"))
print(f"{len(vectors)} query vectors; {sum(e['filter'] is not None for e in entries)} with a filter, "
      f"{sum(e['shard_keys'] is not None for e in entries)} naming a company")
