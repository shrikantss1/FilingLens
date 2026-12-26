"""Baseline chunking: Docling's HybridChunker, 512 tokens, BGE-M3 tokenizer."""
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from filinglens import config

MAX_TOKENS = 512


def make_chunker():
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(config.EMBED_MODEL), max_tokens=MAX_TOKENS
    )
    return HybridChunker(tokenizer=tokenizer)


def chunk_rows(chunker, doc):
    """Yield one dict per chunk: pages, headings, labels, tokens, text."""
    for chunk in chunker.chunk(doc):
        text = chunker.contextualize(chunk)
        yield {
            # Docling counts pages from 1; the question set counts from 0.
            "pages": sorted({p.page_no - 1 for i in chunk.meta.doc_items for p in i.prov}),
            "headings": chunk.meta.headings or [],
            "labels": sorted({str(i.label.value) for i in chunk.meta.doc_items}),
            "tokens": chunker.tokenizer.count_tokens(text),
            "text": text,
        }
