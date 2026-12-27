"""Paths, settings and loaders for the question set shared by the scripts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = ROOT / "pdfs"
PARSED_DIR = ROOT / "artifacts" / "parsed"
STATE_DIR = ROOT / "state"  # state the live feed must keep (git-ignored), such as the filing registry
RESULT_DIR = ROOT / "artifacts" / "results"
QDRANT_URL = "http://localhost:6333"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
INSTRUCT_RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT_RERANK_MODEL_4B = "Qwen/Qwen3-Reranker-4B"
RERANK_DIR = ROOT / "artifacts" / "rerank"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def questions():
    return read_jsonl(DATA_DIR / "financebench_open_source.jsonl")


def eval_doc_names():
    """Documents that hold evidence for at least one question."""
    return sorted({e["doc_name"] for q in questions() for e in q["evidence"]})


def documents():
    """Filing metadata by doc_name: company, doc_type and doc_period.

    One name appears twice in the source file (FOOTLOCKER_2023_annualreport,
    periods 2023 and 2022, same PDF). The first row is kept.
    """
    info = {}
    for row in read_jsonl(DATA_DIR / "financebench_document_information.jsonl"):
        info.setdefault(row["doc_name"], row)
    return info


def filing_metadata(doc_name):
    """The fields stored on every chunk of this filing, for filtering."""
    try:
        row = documents()[doc_name]
    except KeyError:
        raise KeyError(f"{doc_name} is not in financebench_document_information.jsonl")
    return {
        "doc_name": doc_name,
        "company": row["company"],
        "doc_type": row["doc_type"],
        "doc_period": row["doc_period"],
    }
