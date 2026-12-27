"""What a worker does with one message from the queue. Kept free of Kafka and models so it can be tested."""
from filinglens.registry import MAX_ATTEMPTS


def process(registry, filing, ingest_one):
    """Handle one filing from the queue. Returns what to do with the message:

    "done"   the filing is embedded or was skipped (or already was): commit it
    "retry"  it failed but has attempts left: put it back on the queue, then commit
    "dead"   it failed for the last time: put it on the failed topic, then commit
    """
    accession = filing["accession"]
    if not registry.seen(accession):  # the message came from somewhere that did not record it
        registry.add_new([filing])
    if registry.get(accession)["status"] in ("embedded", "skipped"):
        return "done"  # delivered twice, or after a crash that came late: nothing to do
    registry.mark_started(accession)
    result = ingest_one(registry.get(accession))
    if result["status"] == "failed":
        return "retry" if registry.get(accession)["attempts"] < MAX_ATTEMPTS else "dead"
    return "done"
