"""Put an EDGAR filing into the live collection, and keep only the latest version current.

ingest_filing downloads and parses one filing, embeds its chunks, adds them to Qdrant and updates the
registry. The pieces that need the network or a model (download, embed, build_rows) are passed in,
so the logic can be tested without them.
"""
from qdrant_client import models

from filinglens.html_parse import fiscal_focus
from filinglens.store import point_id

DOC_TYPES = {"10-K": "10k", "10-Q": "10q"}  # the dataset's names for them, so one filter fits all collections
BATCH = 64


def filing_payload(filing, fiscal=(None, None)):
    """Fields every chunk of a filing carries. `fiscal` is (fiscal year, fiscal period) from the filing.

    doc_period is the fiscal year, as in the dataset's filing names; it falls back to the year of the
    period end when the filing does not state one.
    """
    period = filing.get("period_end") or filing["filing_date"]
    year, quarter = fiscal
    return {
        "company": filing["company"], "doc_type": DOC_TYPES[filing["form_base"]], "doc_period": year or int(period[:4]),
        "fiscal_period": quarter or "",
        "accession": filing["accession"], "form": filing["form"], "form_base": filing["form_base"],
        "period_end": filing.get("period_end") or "", "filing_date": filing["filing_date"],
        "accepted_at": filing.get("accepted_at") or "", "source": "edgar-html", "is_current": True,
    }


def _same_period(filing, *conditions):
    """A filter on one company, form and period, plus extra conditions. Never empty: a filter with no
    conditions would match every point."""
    base = [models.FieldCondition(key=key, match=models.MatchValue(value=filing[key]))
            for key in ("company", "form_base", "period_end")]
    if not all(filing.get(key) for key in ("company", "form_base", "period_end")):
        raise ValueError("a filing needs company, form and period before its chunks can be matched")
    return models.Filter(must=base + list(conditions))


def _match(key, *values):
    return models.FieldCondition(key=key, match=models.MatchAny(any=sorted(values)))


def items_in(client, collection, filing):
    """The Items that this filing has chunks for in the collection."""
    found, offset = set(), None
    flt = _same_period(filing, models.FieldCondition(key="accession", match=models.MatchValue(value=filing["accession"])))
    while True:
        points, offset = client.scroll(collection, scroll_filter=flt, limit=256, offset=offset,
                                       with_payload=["item"], with_vectors=False)
        found.update(p.payload["item"] for p in points if p.payload.get("item"))
        if offset is None:
            return found


def _order(row):
    """Later filings sort higher; on the same day an amendment outranks the original."""
    return (row["filing_date"], row["is_amendment"], row["accession"])


def apply_current_flags(client, collection, registry, filing, items):
    """For each Item, only the latest filing of a company, form and period stays current.

    The filing's chunks are already in the collection. Chunks of older filings for the Items this filing
    contains are flagged is_current = false (not deleted), and if an even later filing already holds an
    Item, this filing's chunks for it are flagged instead, so the order of arrival does not matter.
    Chunks with no Item (cover pages) are never touched.
    """
    result = {"older_chunks_hidden": 0, "own_chunks_hidden": 0}
    if not items or not filing.get("period_end"):
        return result
    mine = registry.get(filing["accession"])
    for other in registry.same_period(filing["accession"]):
        if _order(mine) > _order(other):
            flt = _same_period(filing, models.FieldCondition(key="accession", match=models.MatchValue(value=other["accession"])),
                               _match("item", *items), models.FieldCondition(key="is_current", match=models.MatchValue(value=True)))
            hidden_by_me = client.count(collection, count_filter=flt, exact=True).count
            if hidden_by_me:
                client.set_payload(collection, {"is_current": False}, points=flt)
            result["older_chunks_hidden"] += hidden_by_me
        else:
            both = items & items_in(client, collection, other)
            if both:
                flt = _same_period(filing, models.FieldCondition(key="accession", match=models.MatchValue(value=filing["accession"])),
                                   _match("item", *both), models.FieldCondition(key="is_current", match=models.MatchValue(value=True)))
                result["own_chunks_hidden"] += client.count(collection, count_filter=flt, exact=True).count
                client.set_payload(collection, {"is_current": False}, points=flt)
    return result


def ingest_filing(filing, *, client, collection, registry, download, embed, build_rows):
    """Download, parse, embed and store one filing. Returns what happened; never raises.

    A failure is written to the registry (with its message) so a later cycle can retry it.
    """
    accession = filing["accession"]
    try:
        raw = download(filing)
        fiscal = fiscal_focus(raw)
        rows = build_rows(raw)
        if not rows:
            registry.mark(accession, "skipped", error="the filing produced no chunks")
            return {"status": "skipped"}
        registry.mark(accession, "parsed", chunk_count=len(rows))
        vectors = embed([row["text"] for row in rows])
        base = filing_payload(filing, fiscal)
        points = {}
        for row, vector in zip(rows, vectors):  # chunks with identical text share an id: keep one
            pid = point_id(accession, row)
            points.setdefault(pid, models.PointStruct(id=pid, vector=[float(x) for x in vector], payload={**base, **row}))
        points = list(points.values())
        for start in range(0, len(points), BATCH):
            client.upsert(collection, points[start:start + BATCH], wait=True)
        flags = apply_current_flags(client, collection, registry, filing, {row["item"] for row in rows if row.get("item")})
        registry.mark(accession, "embedded", chunk_count=len(points), collection=collection)
        return {"status": "embedded", "chunks": len(points), **flags}
    except Exception as exc:  # noqa: BLE001 - any failure is recorded and retried later
        registry.mark(accession, "failed", error=f"{type(exc).__name__}: {exc}")
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
