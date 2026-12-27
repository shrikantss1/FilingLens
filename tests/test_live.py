from filinglens.live import run_cycle
from filinglens.registry import Registry

WATCH = [{"company": "AMD", "ticker": "AMD", "cik": "2488", "active": "yes"}]


class FakeEdgar:
    def __init__(self, submissions):
        self.submissions, self.asked = submissions, []

    def get_json(self, url, use_cache=True):
        self.asked.append((url, use_cache))
        return self.submissions


def submissions(*filings):
    keys = ["accessionNumber", "form", "filingDate", "reportDate", "primaryDocument", "acceptanceDateTime"]
    return {"filings": {"recent": {k: [f[i] for f in filings] for i, k in enumerate(keys)}}}


def test_a_cycle_finds_new_filings_and_processes_them_once():
    reg = Registry()
    edgar_client = FakeEdgar(submissions(("a", "10-K", "2026-02-03", "2025-12-27", "a.htm", "t"),
                                         ("b", "8-K", "2026-02-03", "", "b.htm", "t"),
                                         ("c", "10-Q", "2026-05-05", "2026-03-28", "c.htm", "t")))
    seen = []

    def ingest(filing):
        seen.append(filing["accession"])
        reg.mark(filing["accession"], "embedded", chunk_count=3)
        return {"status": "embedded"}

    first = run_cycle(reg, edgar_client, WATCH, "2026-01-01", ingest)
    assert [f["accession"] for f in first["new"]] == ["a", "c"] and first["embedded"] == 2
    assert seen == ["a", "c"]                                       # oldest first, no 8-K
    again = run_cycle(reg, edgar_client, WATCH, "2026-01-01", ingest)
    assert again["new"] == [] and again["processed"] == [] and seen == ["a", "c"]
    assert all(use_cache is False for _, use_cache in edgar_client.asked)  # a live check never reads the cache


def test_failures_are_counted_and_retried_next_cycle():
    reg = Registry()
    edgar_client = FakeEdgar(submissions(("a", "10-K", "2026-02-03", "2025-12-27", "a.htm", "t")))
    outcomes = iter(["failed", "embedded"])

    def ingest(filing):
        status = next(outcomes)
        reg.mark(filing["accession"], status, error="boom" if status == "failed" else None)
        return {"status": status}

    assert run_cycle(reg, edgar_client, WATCH, "2026-01-01", ingest)["failed"] == 1
    assert run_cycle(reg, edgar_client, WATCH, "2026-01-01", ingest)["embedded"] == 1


def test_limit_and_only_narrow_the_work():
    reg = Registry()
    edgar_client = FakeEdgar(submissions(("a", "10-K", "2026-02-03", "2025-12-27", "a.htm", "t"),
                                         ("c", "10-Q", "2026-05-05", "2026-03-28", "c.htm", "t")))
    done = run_cycle(reg, edgar_client, WATCH, "2026-01-01", lambda f: {"status": "skipped"}, only={"c"})
    assert [f["accession"] for f, _ in done["processed"]] == ["c"]
    done = run_cycle(reg, edgar_client, WATCH, "2026-01-01", lambda f: {"status": "skipped"}, limit=1)
    assert [f["accession"] for f, _ in done["processed"]] == ["a", "c"][:1]


def test_feed_entries_of_watched_companies_become_registry_rows():
    from filinglens.live import detect_from_feed

    reg = Registry()
    edgar_client = FakeEdgar(submissions(("a", "10-K", "2026-02-03", "2025-12-27", "a.htm", "t"),
                                         ("c", "10-Q", "2026-05-05", "2026-03-28", "c.htm", "t")))
    watch = {2488: {"cik": "2488", "company": "AMD", "ticker": "AMD"}}
    entries = [{"accession": "a", "cik": 2488, "form": "10-K"}, {"accession": "zzz", "cik": 99, "form": "10-Q"},
               {"accession": "late", "cik": 2488, "form": "10-Q"}]  # "late" is not in the submissions yet
    added = detect_from_feed(reg, edgar_client, watch, entries)
    assert [r["accession"] for r in added] == ["a"]                   # not company 99, and not the one not yet listed
    assert len(edgar_client.asked) == 1                              # one submissions request for the one company
    assert reg.seen("a") and not reg.seen("late")
    assert detect_from_feed(reg, edgar_client, watch, entries) == []         # "late" is tried again, and still is not listed
    assert len(edgar_client.asked) == 2
    assert detect_from_feed(reg, edgar_client, watch, [entries[0]]) == []   # already known: no request at all
    assert len(edgar_client.asked) == 2
