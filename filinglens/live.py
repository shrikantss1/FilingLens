"""One cycle of the live feed: look for new filings, then process what is pending."""
from filinglens import edgar
from filinglens.registry import discover_filings


def discover(registry, edgar_client, watch, since):
    """Ask EDGAR for each watched company's recent filings and record the ones not seen before."""
    new = []
    for row in watch:
        submissions = edgar_client.get_json(edgar.submissions_url(row["cik"]), use_cache=False)
        found = discover_filings(submissions, {"cik": row["cik"], "company": row["company"], "ticker": row["ticker"]}, since)
        new += registry.add_new(found)
    return new


def detect_from_feed(registry, edgar_client, watch_by_cik, entries):
    """Record the filings of watched companies among the EDGAR feed's entries that the registry has not seen.

    `watch_by_cik` maps a CIK (int) to {"cik", "company", "ticker"}. The feed lacks the document name and period,
    so each company with a new entry has its submissions record read once. An entry that is not in the submissions
    yet is left alone; the next poll sees it again. Returns the rows added.
    """
    wanted = [e for e in entries if e["cik"] in watch_by_cik and not registry.seen(e["accession"])]
    added = []
    for cik in sorted({e["cik"] for e in wanted}):
        accessions = {e["accession"] for e in wanted if e["cik"] == cik}
        submissions = edgar_client.get_json(edgar.submissions_url(cik), use_cache=False)
        rows = [r for r in discover_filings(submissions, watch_by_cik[cik]) if r["accession"] in accessions]
        added += registry.add_new(rows)
    return added


def run_cycle(registry, edgar_client, watch, since, ingest_one, limit=None, only=None):
    """Discover, then ingest pending filings (oldest first). `only` limits the work to some accessions."""
    new = discover(registry, edgar_client, watch, since)
    pending = [f for f in registry.pending() if not only or f["accession"] in only]
    if limit:
        pending = pending[:limit]
    done = [(f, ingest_one(f)) for f in pending]
    status = [result["status"] for _, result in done]
    return {"new": new, "processed": done, "embedded": status.count("embedded"),
            "failed": status.count("failed"), "skipped": status.count("skipped")}
