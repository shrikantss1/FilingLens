"""Baseline chunking of one parsed document.

usage: chunk_one.py <parsed.json> <chunks.jsonl>
"""
import json
import sys

from docling_core.types.doc import DoclingDocument

from filinglens.chunking import chunk_rows, make_chunker

parsed, out = sys.argv[1], sys.argv[2]
doc = DoclingDocument.load_from_json(parsed)
with open(out, "w") as f:
    for row in chunk_rows(make_chunker(), doc):
        f.write(json.dumps(row) + "\n")
