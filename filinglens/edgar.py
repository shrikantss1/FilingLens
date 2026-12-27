"""A small client for SEC EDGAR that follows its fair access rules.

- Every request carries a User-Agent that says who is asking, with a contact email. EDGAR blocks
  requests without one. It is read from the EDGAR_USER_AGENT environment variable or from an
  untracked .env file in the repo root, and is never written to the repo.
- At most 10 requests a second are allowed; this client keeps well below that.
- Responses are cached in artifacts/edgar/, so a rerun does not ask EDGAR again.
"""
import hashlib
import json
import os
import re
import time
import urllib.request

from filinglens import config

CACHE_DIR = config.ROOT / "artifacts" / "edgar"
MIN_INTERVAL = 0.2  # seconds between requests: 5 a second, half of what EDGAR allows
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")


class EdgarConfigError(RuntimeError):
    pass


def read_env_file(path=None):
    """KEY=VALUE lines of a .env file as a dict. Quotes around values are removed."""
    path = path or config.ROOT / ".env"
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return values


def user_agent(env=None):
    """The identification EDGAR requires, e.g. "FilingLens research Jane Doe jane@example.com"."""
    value = (env if env is not None else {**read_env_file(), **os.environ}).get("EDGAR_USER_AGENT", "")
    if "@" not in value:
        raise EdgarConfigError(
            "EDGAR requires a User-Agent with a contact email. Put a line like\n"
            '  EDGAR_USER_AGENT="FilingLens research Your Name you@example.com"\n'
            "in the untracked .env file in the repo root.")
    return value


def accession_with_dashes(accession):
    """0001558370-19-000470 from either 0001558370-19-000470 or 000155837019000470."""
    digits = accession.replace("-", "")
    return f"{digits[:10]}-{digits[10:12]}-{digits[12:]}"


def find_accession(text):
    """The accession number inside a URL or text, or None."""
    match = ACCESSION.search(text or "")
    return match.group(0) if match else None


def submissions_url(cik):
    return f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"


def filing_url(cik, accession, document):
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession.replace('-', '')}/{document}")


def recent_filings(submissions):
    """Rows (accession, form, filing_date, report_date, accepted_at, document) from a submissions JSON."""
    recent = submissions["filings"]["recent"]
    accepted = recent.get("acceptanceDateTime") or [""] * len(recent["accessionNumber"])
    return [
        {"accession": accession, "form": form, "filing_date": filed, "report_date": reported,
         "accepted_at": when, "document": doc}
        for accession, form, filed, reported, doc, when in zip(
            recent["accessionNumber"], recent["form"], recent["filingDate"],
            recent["reportDate"], recent["primaryDocument"], accepted)
    ]


class Client:
    def __init__(self, agent=None, clock=time.monotonic, sleep=time.sleep):
        self.agent = agent or user_agent()
        self.clock, self.sleep = clock, sleep
        self.last_request = None
        self.requests_made = 0

    def _wait(self):
        if self.last_request is not None:
            gap = MIN_INTERVAL - (self.clock() - self.last_request)
            if gap > 0:
                self.sleep(gap)
        self.last_request = self.clock()

    def get_bytes(self, url, use_cache=True):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached = CACHE_DIR / hashlib.sha1(url.encode()).hexdigest()
        if use_cache and cached.exists():
            return cached.read_bytes()
        self._wait()
        request = urllib.request.Request(url, headers={"User-Agent": self.agent, "Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        self.requests_made += 1
        cached.write_bytes(data)
        return data

    def get_json(self, url, use_cache=True):
        return json.loads(self.get_bytes(url, use_cache))
