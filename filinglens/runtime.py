"""Builds the function that ingests one filing, loading the embedding model only when first needed."""
import time

from filinglens import edgar
from filinglens.chunking import make_chunker
from filinglens.embed import load_model
from filinglens.html_parse import chunk_filing, parse_filing_html
from filinglens.ingest import ingest_filing


def build_ingestor(collection, registry, qdrant, edgar_client, log=lambda text: print(text, flush=True), name="worker"):
    loaded = {}

    def models():
        if not loaded:
            loaded.update(embedder=load_model(), chunker=make_chunker("markdown", 1024))
        return loaded

    def ingest_one(filing):
        started, m = time.time(), models()
        result = ingest_filing(
            filing, client=qdrant, collection=collection, registry=registry,
            download=lambda f: edgar_client.get_bytes(edgar.filing_url(f["cik"], f["accession"], f["document"])),
            embed=lambda texts: m["embedder"].encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False),
            build_rows=lambda raw: list(chunk_filing(parse_filing_html(raw), m["chunker"])))
        detail = result.get("chunks", result.get("error", ""))
        log(f"[{name}] {result['status']:<9}{filing['company']:<20}{filing['form']:<7}{filing['accession']}  "
            f"{time.time() - started:.0f}s  {detail}")
        return result

    return ingest_one
