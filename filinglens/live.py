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
