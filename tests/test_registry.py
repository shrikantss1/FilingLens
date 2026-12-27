import pytest

from filinglens.registry import MAX_ATTEMPTS, Registry, discover_filings, form_base


def filing(accession, form="10-K", period="2025-12-31", filed="2026-02-03", cik=66740, company="3M"):
    return {"accession": accession, "cik": cik, "company": company, "ticker": "MMM", "form": form,
            "period_end": period, "filing_date": filed, "accepted_at": filed + "T06:00:00.000Z", "document": "x.htm"}


def test_form_base():
    assert form_base("10-K/A") == "10-K" and form_base("10-Q") == "10-Q"


def test_known_filings_are_not_added_twice():
    reg = Registry()
    assert [f["accession"] for f in reg.add_new([filing("a"), filing("b", form="10-Q", period="2026-03-31")])] == ["a", "b"]
    assert reg.add_new([filing("a"), filing("c", filed="2026-05-01", period="2026-03-31", form="10-Q")]) == [
        filing("c", filed="2026-05-01", period="2026-03-31", form="10-Q")]
    assert reg.counts() == {"discovered": 3} and reg.seen("a") and not reg.seen("zzz")


def test_pending_is_oldest_first_and_skips_finished_filings():
    reg = Registry()
    reg.add_new([filing("new", filed="2026-05-01", period="2026-03-31", form="10-Q"), filing("old")])
    assert [f["accession"] for f in reg.pending()] == ["old", "new"]
    reg.mark("old", "embedded", chunk_count=300, collection="live")
    assert [f["accession"] for f in reg.pending()] == ["new"]
    assert reg.get("old")["chunk_count"] == 300 and reg.get("old")["collection"] == "live"


def test_failures_are_retried_a_limited_number_of_times():
    reg = Registry()
    reg.add_new([filing("a")])
    for attempt in range(1, MAX_ATTEMPTS + 1):
        assert reg.pending()
        reg.mark("a", "failed", error=f"boom {attempt}")
    assert reg.pending() == []                                  # out of attempts
    assert reg.get("a")["attempts"] == MAX_ATTEMPTS and reg.get("a")["last_error"] == "boom 3"
    reg.mark("a", "embedded")
    assert reg.get("a")["last_error"] is None                   # a later success clears the error


def test_a_filing_stopped_half_way_is_picked_up_again():
    reg = Registry()
    reg.add_new([filing("a")])
    reg.mark("a", "parsed", chunk_count=10)
    assert [f["accession"] for f in reg.pending()] == ["a"]     # not finished: it must not be forgotten
    reg.mark("a", "skipped", error="no chunks")
    assert reg.pending() == [] and reg.get("a")["last_error"] == "no chunks"


def test_embedding_time_is_recorded():
    times = iter(["t0", "t1", "t2", "t3", "t4", "t5"])
    reg = Registry(clock=lambda: next(times))
    reg.add_new([filing("a")])
    assert reg.get("a")["embedded_at"] is None
    reg.mark("a", "embedded", chunk_count=5)
    assert reg.get("a")["embedded_at"] is not None


def test_an_old_registry_gains_the_new_column(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.sqlite")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE filings (accession TEXT PRIMARY KEY, cik INTEGER NOT NULL, company TEXT NOT NULL, "
               "ticker TEXT, form TEXT NOT NULL, form_base TEXT NOT NULL, is_amendment INTEGER NOT NULL, "
               "period_end TEXT, filing_date TEXT NOT NULL, accepted_at TEXT, document TEXT, amends TEXT, "
               "status TEXT NOT NULL DEFAULT 'discovered', attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, "
               "chunk_count INTEGER, collection TEXT, first_seen TEXT NOT NULL, updated_at TEXT NOT NULL)")
    db.commit(); db.close()
    reg = Registry(path)
    reg.add_new([filing("a")])
    reg.mark("a", "embedded")
    assert reg.get("a")["embedded_at"] is not None


def test_queue_and_start_times_are_recorded_and_can_be_reset():
    reg = Registry()
    reg.add_new([filing("a"), filing("b", form="10-Q", period="2026-03-31")])
    reg.mark_queued("a")
    reg.mark_started("a")
    reg.mark("a", "embedded", chunk_count=4, collection="live")
    row = reg.get("a")
    assert row["queued_at"] and row["started_at"] and row["embedded_at"]
    reg.reset(["a"])
    row = reg.get("a")
    assert row["status"] == "discovered" and row["queued_at"] is None and row["chunk_count"] is None
    assert reg.get("b")["status"] == "discovered"


def test_a_registry_file_can_be_opened_by_two_connections(tmp_path):
    path = str(tmp_path / "shared.sqlite")
    first, second = Registry(path), Registry(path)
    first.add_new([filing("a")])
    second.mark("a", "embedded")
    assert first.get("a")["status"] == "embedded"


def test_mark_rejects_unknown_status_and_filing():
    reg = Registry()
    reg.add_new([filing("a")])
    with pytest.raises(ValueError):
        reg.mark("a", "done")
    with pytest.raises(KeyError):
        reg.mark("nope", "embedded")


def test_an_amendment_points_at_its_original():
    reg = Registry()
    reg.add_new([filing("orig"), filing("amend", form="10-K/A", filed="2026-04-01")])
    assert reg.get("amend")["amends"] == "orig" and reg.get("orig")["amends"] is None
    assert [f["accession"] for f in reg.same_period("orig")] == ["amend"]


def test_an_amendment_that_arrives_first_is_linked_when_the_original_comes():
    reg = Registry()
    reg.add_new([filing("amend", form="10-K/A", filed="2026-04-01")])
    assert reg.get("amend")["amends"] is None
    reg.add_new([filing("orig")])
    assert reg.get("amend")["amends"] == "orig"


def test_a_different_period_or_company_is_not_an_original():
    reg = Registry()
    reg.add_new([filing("other_year", period="2024-12-31"), filing("other_co", cik=1, company="X"),
                 filing("amend", form="10-K/A", filed="2026-04-01")])
    assert reg.get("amend")["amends"] is None


def test_discover_keeps_wanted_forms_filed_since_the_cutoff():
    submissions = {"filings": {"recent": {
        "accessionNumber": ["a", "b", "c", "d"], "form": ["10-K", "8-K", "10-Q/A", "10-Q"],
        "filingDate": ["2026-02-03", "2026-02-04", "2026-05-01", "2025-05-01"],
        "reportDate": ["2025-12-31", "", "2026-03-31", "2025-03-31"], "primaryDocument": ["a.htm"] * 4,
        "acceptanceDateTime": ["t1", "t2", "t3", "t4"]}}}
    company = {"cik": "66740", "company": "3M", "ticker": "MMM"}
    rows = discover_filings(submissions, company, since="2026-01-01")
    assert [r["accession"] for r in rows] == ["a", "c"]          # no 8-K, nothing filed before 2026
    assert rows[0]["cik"] == 66740 and rows[0]["accepted_at"] == "t1"
    assert len(discover_filings(submissions, company)) == 3        # no cutoff: every 10-K and 10-Q
