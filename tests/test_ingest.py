import pytest
from qdrant_client import QdrantClient, models

from filinglens.ingest import filing_payload, ingest_filing, items_in
from filinglens.query_filter import CURRENT_ONLY
from filinglens.registry import Registry
from filinglens.store import ensure_live_collection

COLLECTION = "live"


def filing(accession, form="10-K", filed="2026-02-03", period="2025-12-31", company="AMD", cik=2488):
    return {"accession": accession, "cik": cik, "company": company, "ticker": "AMD", "form": form,
            "period_end": period, "filing_date": filed, "accepted_at": filed + "T06:00:00.000Z", "document": "x.htm"}


def rows(*items):
    """One chunk per Item (None is a cover page)."""
    return [{"pages": [], "headings": [item or "cover"], "labels": ["text"], "tokens": 5,
             "text": f"text of {item} in {i}", "item": item} for i, item in enumerate(items)]


@pytest.fixture
def env():
    client = QdrantClient(":memory:")
    ensure_live_collection(client, COLLECTION, 4)
    return client, Registry()


def run(env, f, chunk_rows, fail=False):
    client, registry = env
    registry.add_new([f])

    def build(raw):
        if fail:
            raise RuntimeError("cannot parse")
        return [dict(r, text=r["text"] + f["accession"]) for r in chunk_rows]  # unique text per filing

    return ingest_filing(registry.get(f["accession"]), client=client, collection=COLLECTION, registry=registry,
                         download=lambda f: b"html", embed=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts),
                         build_rows=build)


def current(env, accession):
    client = env[0]
    flt = models.Filter(must=[models.FieldCondition(key="accession", match=models.MatchValue(value=accession))])
    points, _ = client.scroll(COLLECTION, scroll_filter=flt, limit=100, with_payload=["item", "is_current"])
    return {(p.payload["item"], p.payload["is_current"]) for p in points}


def test_chunks_get_the_filings_fields_and_the_registry_is_updated(env):
    result = run(env, filing("a"), rows("Item 1", "Item 7", None))
    assert result == {"status": "embedded", "chunks": 3, "older_chunks_hidden": 0, "own_chunks_hidden": 0}
    point = env[0].scroll(COLLECTION, limit=1, with_payload=True)[0][0].payload
    assert point["company"] == "AMD" and point["doc_type"] == "10k" and point["doc_period"] == 2025
    assert point["accession"] == "a" and point["is_current"] is True and point["source"] == "edgar-html"
    row = env[1].get("a")
    assert row["status"] == "embedded" and row["chunk_count"] == 3 and row["embedded_at"]


def test_chunks_with_identical_text_are_stored_once_and_counted_once(env):
    same = [{"pages": [], "headings": ["h"], "labels": ["text"], "tokens": 5, "text": "Running page header", "item": "Item 1"}] * 3
    client, registry = env
    registry.add_new([filing("a")])
    result = ingest_filing(registry.get("a"), client=client, collection=COLLECTION, registry=registry,
                           download=lambda f: b"html", embed=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts),
                           build_rows=lambda raw: same + rows("Item 7"))
    assert result["chunks"] == 2 and registry.get("a")["chunk_count"] == 2
    assert client.count(COLLECTION, exact=True).count == 2


def test_ingesting_a_filing_twice_does_not_duplicate_its_chunks(env):
    run(env, filing("a"), rows("Item 1", "Item 7"))
    run(env, filing("a"), rows("Item 1", "Item 7"))
    assert env[0].count(COLLECTION, exact=True).count == 2


def test_a_failure_is_recorded_and_can_be_retried(env):
    assert run(env, filing("a"), rows("Item 1"), fail=True)["status"] == "failed"
    row = env[1].get("a")
    assert row["status"] == "failed" and row["attempts"] == 1 and "cannot parse" in row["last_error"]
    assert run(env, filing("a"), rows("Item 1"))["status"] == "embedded"


def test_a_filing_with_no_chunks_is_skipped(env):
    assert run(env, filing("a"), [])["status"] == "skipped"
    assert env[1].get("a")["last_error"] == "the filing produced no chunks"


def test_an_amendment_hides_only_the_items_it_contains(env):
    run(env, filing("orig"), rows("Item 1", "Item 7", "Item 15", None))
    result = run(env, filing("amend", form="10-K/A", filed="2026-02-04"), rows("Item 7", "Item 15", None))
    assert result["older_chunks_hidden"] == 2
    assert current(env, "orig") == {("Item 1", True), ("Item 7", False), ("Item 15", False), (None, True)}
    assert current(env, "amend") == {("Item 7", True), ("Item 15", True), (None, True)}


def test_order_of_arrival_does_not_matter(env):
    run(env, filing("amend", form="10-K/A", filed="2026-02-04"), rows("Item 7", None))
    result = run(env, filing("orig"), rows("Item 1", "Item 7", None))
    assert result["own_chunks_hidden"] == 1
    assert current(env, "orig") == {("Item 1", True), ("Item 7", False), (None, True)}
    assert current(env, "amend") == {("Item 7", True), (None, True)}


def test_an_amendment_filed_the_same_day_still_outranks_the_original(env):
    run(env, filing("orig", filed="2026-02-04"), rows("Item 7"))
    run(env, filing("amend", form="10-K/A", filed="2026-02-04"), rows("Item 7"))
    assert current(env, "orig") == {("Item 7", False)} and current(env, "amend") == {("Item 7", True)}


def test_a_second_amendment_hides_the_first(env):
    run(env, filing("orig"), rows("Item 7"))
    run(env, filing("a1", form="10-K/A", filed="2026-03-01"), rows("Item 7"))
    run(env, filing("a2", form="10-K/A", filed="2026-04-01"), rows("Item 7"))
    assert [current(env, x) for x in ("orig", "a1", "a2")] == [{("Item 7", False)}, {("Item 7", False)}, {("Item 7", True)}]


def test_other_periods_and_companies_are_not_touched(env):
    run(env, filing("last_year", period="2024-12-31", filed="2025-02-03"), rows("Item 7"))
    run(env, filing("other_co", company="Intel", cik=1), rows("Item 7"))
    run(env, filing("orig"), rows("Item 7"))
    run(env, filing("amend", form="10-K/A", filed="2026-02-04"), rows("Item 7"))
    assert current(env, "last_year") == {("Item 7", True)} and current(env, "other_co") == {("Item 7", True)}


def test_a_search_for_current_chunks_skips_the_hidden_ones(env):
    run(env, filing("orig"), rows("Item 7"))
    run(env, filing("amend", form="10-K/A", filed="2026-02-04"), rows("Item 7"))
    hits = env[0].query_points(COLLECTION, query=[1.0, 0.0, 0.0, 0.0], limit=10, with_payload=["accession"],
                               query_filter=models.Filter(must=[CURRENT_ONLY])).points
    assert [h.payload["accession"] for h in hits] == ["amend"]


def test_doc_period_is_the_fiscal_year_the_filing_states(env):
    client, registry = env
    registry.add_new([filing("w", form="10-Q", period="2026-10-31", filed="2026-12-05", company="Walmart", cik=104169)])
    ingest_filing(registry.get("w"), client=client, collection=COLLECTION, registry=registry,
                  download=lambda f: b'<ix:nonNumeric name="dei:DocumentFiscalYearFocus">2027</ix:nonNumeric>'
                                     b'<ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">Q3</ix:nonNumeric>',
                  embed=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts), build_rows=lambda raw: rows("Item 2"))
    payload = client.scroll(COLLECTION, limit=1, with_payload=True)[0][0].payload
    assert payload["doc_period"] == 2027 and payload["fiscal_period"] == "Q3" and payload["period_end"] == "2026-10-31"


def test_items_in_and_payload_period_fallback(env):
    run(env, filing("a"), rows("Item 1", "Item 7", None))
    assert items_in(env[0], COLLECTION, env[1].get("a")) == {"Item 1", "Item 7"}
    assert filing_payload({**filing("x"), "period_end": "", "form_base": "10-Q"})["doc_period"] == 2026
