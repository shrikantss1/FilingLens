"""Print the structure Docling found: headings, Item sections, tables spanning pages.

usage: inspect_structure.py <parsed.json> [page ...]
Pages (Docling numbering, from 1) get their headings and text items listed.
Defaults to pages 59 and 60, the cash flow statement in the 3M 2018 10-K.
"""
import collections
import re
import sys

from docling_core.types.doc import DoclingDocument, SectionHeaderItem

doc = DoclingDocument.load_from_json(sys.argv[1])
pages = [int(p) for p in sys.argv[2:]] or [59, 60]

heads = [
    (h.prov[0].page_no, h.level, h.text)
    for h, _ in doc.iterate_items()
    if isinstance(h, SectionHeaderItem) and h.prov
]
levels = dict(collections.Counter(level for _, level, _ in heads))
print("section headers:", len(heads), "levels:", levels)

print("\nItem headers:")
for page, level, text in [h for h in heads if re.match(r"(?i)item\s*\d", h[2])][:30]:
    print(f"  p{page} L{level} {text[:70]}")

print(f"\nheaders on pages {pages}:")
for page, level, text in heads:
    if page in pages:
        print(f"  p{page} L{level} {text[:70]}")

spanning = [t for t in doc.tables if len({p.page_no for p in t.prov}) > 1]
print(f"\ntables whose provenance spans pages: {len(spanning)} of {len(doc.tables)}")
for table in spanning[:5]:
    shape = table.export_to_dataframe(doc).shape
    print("  pages", sorted({p.page_no for p in table.prov}), "shape", shape)

print(f"\ntext items on pages {pages}:")
for item, _ in doc.iterate_items():
    if getattr(item, "prov", None) and item.prov[0].page_no in pages and hasattr(item, "text"):
        print("  ", item.label, "|", item.text[:90])
