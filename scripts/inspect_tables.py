"""Print the tables Docling found on one page of a parsed document.

usage: inspect_tables.py <parsed.json> <page>
<page> counts from 1 (Docling's numbering). The question set counts from 0.
"""
import sys

from docling_core.types.doc import DoclingDocument

parsed, page = sys.argv[1], int(sys.argv[2])
doc = DoclingDocument.load_from_json(parsed)

for table in doc.tables:
    pages = {p.page_no for p in table.prov}
    if page in pages:
        df = table.export_to_dataframe(doc)
        print(f"table on pages {sorted(pages)}, shape {df.shape}")
        print(df.to_string(max_colwidth=45)[:3500])
        print()
