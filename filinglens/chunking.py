"""Chunking with Docling's HybridChunker and the BGE-M3 tokenizer.

Two options change the result:
  table_format  how table cells are written as text
                "triplet"   `Accounts payable, 2018 = 408.` (Docling's default, the baseline)
                "markdown"  one pipe-table row per line, with the header repeated
                            when a table is split
  max_tokens    the size limit for a chunk (the baseline uses 512)
"""
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingSerializerProvider
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from transformers import AutoTokenizer

from filinglens import config

TABLE_FORMATS = ("triplet", "markdown")


class _MarkdownTables(ChunkingSerializerProvider):
    def get_serializer(self, doc):
        serializer = super().get_serializer(doc)
        return serializer.model_copy(update={"table_serializer": MarkdownTableSerializer()})


def make_chunker(table_format="triplet", max_tokens=512):
    if table_format not in TABLE_FORMATS:
        raise ValueError(f"table_format must be one of {TABLE_FORMATS}, got {table_format!r}")
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(config.EMBED_MODEL), max_tokens=max_tokens
    )
    provider = _MarkdownTables() if table_format == "markdown" else ChunkingSerializerProvider()
    return HybridChunker(tokenizer=tokenizer, serializer_provider=provider)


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
