"""The filing registry: which EDGAR filings the live feed has seen, and what happened to each.

One row per filing, keyed by its accession number, which EDGAR guarantees to be unique. The
registry lets the watcher skip filings it already knows, retry failures, link an amendment
(10-K/A) to its original, and later measure how long a filing took to become searchable
(accepted_at to the time it was embedded). It stores no chunks; those live in Qdrant.
SQLite is enough for one worker; a database server would take its place with several.
"""
import datetime
import sqlite3

WANTED_FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A")
MAX_ATTEMPTS = 3
STATUSES = ("discovered", "parsed", "embedded", "failed", "skipped")

SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
    accession   TEXT PRIMARY KEY,
    cik         INTEGER NOT NULL,
    company     TEXT NOT NULL,
    ticker      TEXT,
    form        TEXT NOT NULL,
    form_base   TEXT NOT NULL,
    is_amendment INTEGER NOT NULL,
    period_end  TEXT,
    filing_date TEXT NOT NULL,
    accepted_at TEXT,
    document    TEXT,
    amends      TEXT,
    status      TEXT NOT NULL DEFAULT 'discovered',
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    chunk_count INTEGER,
    collection  TEXT,
    first_seen  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    embedded_at TEXT,
    queued_at   TEXT,
    started_at  TEXT
);
CREATE INDEX IF NOT EXISTS filings_period ON filings (cik, form_base, period_end);
CREATE INDEX IF NOT EXISTS filings_status ON filings (status);
"""


def form_base(form):
    """10-K for both 10-K and 10-K/A."""
    return form[:-2] if form.endswith("/A") else form


def discover_filings(submissions, company, since="0000-00-00"):
    """The wanted filings (10-K and 10-Q, with amendments) filed on or after `since`.

    `submissions` is a company's EDGAR submissions JSON; `company` is a dict with cik, name
    and ticker. Returns rows ready for Registry.add_new.
    """
    from filinglens import edgar

    return [
        {"accession": f["accession"], "cik": int(company["cik"]), "company": company["company"],
         "ticker": company.get("ticker", ""), "form": f["form"], "period_end": f["report_date"],
         "filing_date": f["filing_date"], "accepted_at": f["accepted_at"], "document": f["document"]}
        for f in edgar.recent_filings(submissions)
        if f["form"] in WANTED_FORMS and f["filing_date"] >= since
    ]


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class Registry:
    def __init__(self, path=":memory:", clock=_now):
        if path != ":memory:":
            import pathlib
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if path != ":memory:":  # several worker processes write short updates to the same file
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA busy_timeout=30000")
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(filings)")}
        for column in ("embedded_at", "queued_at", "started_at"):  # a registry made before these columns existed
            if column not in columns:
                self.db.execute(f"ALTER TABLE filings ADD COLUMN {column} TEXT")
        self.clock = clock

    def add_new(self, filings):
        """Add filings not seen before; return only those that were new."""
        new, now = [], self.clock()
        for f in filings:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO filings (accession, cik, company, ticker, form, form_base, is_amendment,"
                " period_end, filing_date, accepted_at, document, first_seen, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f["accession"], f["cik"], f["company"], f.get("ticker"), f["form"], form_base(f["form"]),
                 int(f["form"].endswith("/A")), f.get("period_end"), f["filing_date"], f.get("accepted_at"),
                 f.get("document"), now, now))
            if cursor.rowcount:
                new.append(f)
        self._link_amendments()
        self.db.commit()
        return new

    def _link_amendments(self):
        """Point each amendment at the original filing for the same company, form and period.

        Run after every add, so it also works when the original arrives after its amendment.
        """
        self.db.execute(
            "UPDATE filings SET amends = (SELECT o.accession FROM filings o"
            " WHERE o.cik = filings.cik AND o.form_base = filings.form_base AND o.period_end = filings.period_end"
            " AND o.is_amendment = 0 ORDER BY o.filing_date LIMIT 1)"
            " WHERE is_amendment = 1 AND amends IS NULL AND period_end IS NOT NULL")

    def get(self, accession):
        row = self.db.execute("SELECT * FROM filings WHERE accession = ?", (accession,)).fetchone()
        return dict(row) if row else None

    def seen(self, accession):
        return self.get(accession) is not None

    def pending(self, limit=None):
        """Filings still to process, oldest first: newly found, stopped half way (parsed), or failed with
        attempts left. Only embedded and skipped filings are finished."""
        sql = ("SELECT * FROM filings WHERE status IN ('discovered', 'parsed', 'failed') AND attempts < ?"
               " ORDER BY filing_date, accession" + (f" LIMIT {int(limit)}" if limit else ""))
        return [dict(r) for r in self.db.execute(sql, (MAX_ATTEMPTS,))]

    def mark(self, accession, status, error=None, chunk_count=None, collection=None):
        """Record progress. `error` is kept for failed and skipped filings (why), cleared otherwise.
        The time a filing is marked embedded is stored, to measure freshness lag."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        if not self.seen(accession):
            raise KeyError(accession)
        self.db.execute(
            "UPDATE filings SET status = ?, attempts = attempts + ?, last_error = ?,"
            " chunk_count = COALESCE(?, chunk_count), collection = COALESCE(?, collection), updated_at = ?,"
            " embedded_at = COALESCE(?, embedded_at) WHERE accession = ?",
            (status, int(status == "failed"), error if status in ("failed", "skipped") else None,
             chunk_count, collection, self.clock(), self.clock() if status == "embedded" else None, accession))
        self.db.commit()

    def mark_queued(self, accession):
        """Record when the filing was put on the queue."""
        self.db.execute("UPDATE filings SET queued_at = ?, updated_at = ? WHERE accession = ?",
                        (self.clock(), self.clock(), accession))
        self.db.commit()

    def mark_started(self, accession):
        """Record when a worker began on the filing (the last start wins if it is redelivered)."""
        self.db.execute("UPDATE filings SET started_at = ?, updated_at = ? WHERE accession = ?",
                        (self.clock(), self.clock(), accession))
        self.db.commit()

    def reset(self, accessions=None):
        """Put filings back to 'discovered' with no attempts or times (for repeating a test run)."""
        where, args = ("", ()) if accessions is None else (
            f" WHERE accession IN ({','.join('?' * len(accessions))})", tuple(accessions))
        self.db.execute("UPDATE filings SET status = 'discovered', attempts = 0, last_error = NULL, chunk_count = NULL,"
                        " collection = NULL, embedded_at = NULL, queued_at = NULL, started_at = NULL" + where, args)
        self.db.commit()

    def counts(self):
        return {r["status"]: r["n"] for r in self.db.execute(
            "SELECT status, COUNT(*) AS n FROM filings GROUP BY status")}

    def same_period(self, accession):
        """The other filings for the same company, form and period (originals and amendments)."""
        row = self.get(accession)
        rows = self.db.execute(
            "SELECT * FROM filings WHERE cik = ? AND form_base = ? AND period_end = ? AND accession != ?"
            " ORDER BY filing_date", (row["cik"], row["form_base"], row["period_end"], accession))
        return [dict(r) for r in rows]
