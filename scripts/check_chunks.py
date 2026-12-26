"""Summarise a chunk file, and check how the 3M 2018 10-K evidence pages are covered.

usage (from the repo root): check_chunks.py <chunks.jsonl>
Evidence coverage is the share of evidence words found in the best chunk on the
evidence page. It is a rough measure: the evidence is a whole page, so no single
chunk can reach 100% when the page is split.
"""
import collections
import json
import re
import statistics
import sys

from filinglens import config

chunks = [json.loads(line) for line in open(sys.argv[1])]
tokens = sorted(c["tokens"] for c in chunks)
print(
    f"{len(chunks)} chunks; tokens min {tokens[0]}, median {int(statistics.median(tokens))}, "
    f"p90 {tokens[int(0.9 * len(tokens))]}, max {tokens[-1]}"
)
kinds = collections.Counter("table" if "table" in c["labels"] else "text" for c in chunks)
print("chunks by content:", dict(kinds))
print("chunks covering several pages:", sum(len(c["pages"]) > 1 for c in chunks))
print("chunks with no heading:", sum(not c["headings"] for c in chunks))


def words(text):
    return set(re.findall(r"[a-z]{3,}|\d[\d,.]+", text.lower()))


for q in config.questions():
    for e in q["evidence"]:
        if e["doc_name"] != "3M_2018_10K":
            continue
        page, evidence = e["evidence_page_num"], words(e["evidence_text"])
        on_page = [c for c in chunks if page in c["pages"]]
        best = max((len(evidence & words(c["text"])) / len(evidence) for c in on_page), default=0)
        print(f"\n{q['financebench_id'][-5:]} page {page}: {len(on_page)} chunks on page; "
              f"best chunk holds {best:.0%} of evidence words")
        print("  Q:", q["question"][:110])
