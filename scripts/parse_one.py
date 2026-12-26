import sys, time
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pdf, out = sys.argv[1], sys.argv[2]
conv = DocumentConverter(format_options={
    InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))})
t = time.time()
doc = conv.convert(pdf).document
print(f"parsed in {time.time()-t:.0f}s: {len(doc.pages)} pages, {len(doc.tables)} tables, {len(doc.texts)} text items")
doc.save_as_json(out + ".json")
open(out + ".md", "w").write(doc.export_to_markdown())
