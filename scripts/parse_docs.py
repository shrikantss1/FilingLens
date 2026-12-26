"""Parse the evaluation documents with Docling, one JSON file per document.

usage (from the repo root): parse_docs.py [doc_name ...]
With no names, parses every document that holds question evidence (84).
Resumable: a document with an existing output file is skipped, so rerun after
a stop. A failed document is logged and skipped, and listed at the end.
"""
import sys
import time

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from filinglens import config

names = sys.argv[1:] or config.eval_doc_names()
config.PARSED_DIR.mkdir(parents=True, exist_ok=True)
converter = DocumentConverter(format_options={
    InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))
})

failed, started = [], time.time()
for i, name in enumerate(names, 1):
    out = config.PARSED_DIR / f"{name}.json"
    if out.exists():
        print(f"[{i}/{len(names)}] {name}: already parsed", flush=True)
        continue
    t = time.time()
    try:
        doc = converter.convert(config.PDF_DIR / f"{name}.pdf").document
        tmp = out.with_suffix(".tmp")
        doc.save_as_json(tmp)
        tmp.rename(out)  # only complete files get the final name
    except Exception as exc:
        failed.append(name)
        print(f"[{i}/{len(names)}] {name}: FAILED {exc!r}", flush=True)
        continue
    print(f"[{i}/{len(names)}] {name}: {len(doc.pages)} pages, {len(doc.tables)} tables, "
          f"{time.time() - t:.0f}s (total {(time.time() - started) / 60:.0f} min)", flush=True)

print(f"done, {len(failed)} failed: {failed}", flush=True)
