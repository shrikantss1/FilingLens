import pytest

from filinglens.registry import MAX_ATTEMPTS, Registry
from filinglens.worker import process


def filing(accession="a"):
    return {"accession": accession, "cik": 1, "company": "X", "ticker": "X", "form": "10-K", "period_end": "2025-12-31",
            "filing_date": "2026-02-03", "accepted_at": "2026-02-03T06:00:00.000Z", "document": "x.htm"}


def ingest_that(reg, status):
    calls = []

    def ingest_one(row):
        calls.append(row["accession"])
        reg.mark(row["accession"], status, error="boom" if status == "failed" else None, chunk_count=3)
        return {"status": status}

    ingest_one.calls = calls
    return ingest_one


def test_a_message_for_an_unknown_filing_is_recorded_and_processed():
    reg = Registry()
    ingest = ingest_that(reg, "embedded")
    assert process(reg, filing(), ingest) == "done"
    assert reg.get("a")["status"] == "embedded" and reg.get("a")["started_at"] and ingest.calls == ["a"]


def test_a_filing_delivered_twice_is_processed_once():
    reg = Registry()
    ingest = ingest_that(reg, "embedded")
    process(reg, filing(), ingest)
    assert process(reg, filing(), ingest) == "done"
    assert ingest.calls == ["a"]


def test_a_skipped_filing_is_done():
    reg = Registry()
    assert process(reg, filing(), ingest_that(reg, "skipped")) == "done"


def test_a_failing_filing_is_retried_until_it_runs_out_of_attempts():
    reg = Registry()
    ingest = ingest_that(reg, "failed")
    outcomes = [process(reg, filing(), ingest) for _ in range(MAX_ATTEMPTS)]
    assert outcomes == ["retry"] * (MAX_ATTEMPTS - 1) + ["dead"]
    assert reg.get("a")["attempts"] == MAX_ATTEMPTS and "boom" in reg.get("a")["last_error"]


def test_a_filing_stopped_half_way_is_processed_again():
    reg = Registry()
    reg.add_new([filing()])
    reg.mark("a", "parsed", chunk_count=10)  # the worker died after parsing
    ingest = ingest_that(reg, "embedded")
    assert process(reg, filing(), ingest) == "done" and ingest.calls == ["a"]
