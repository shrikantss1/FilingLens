"""Find new filings from EDGAR's "latest filings" Atom feed, which lists the newest filings of all companies.

One request returns up to 100 filings of a form type, each with its company's CIK and its accession number, so
watching hundreds of companies costs the same as watching one: filter the entries by CIK. The feed for a form type
also includes its amendments (the 10-Q feed has 10-Q/A). The feed has no document name or period, so for the filings
we care about, the company's submissions record is read for the rest (see feed_watcher.py).
"""
import re

from filinglens import edgar

FEED_URL = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type={form}&company=&dateb=&owner=include"
            "&start={start}&count=100&output=atom")
FORMS = ("10-K", "10-Q")


def parse_feed(text):
    """The entries of an Atom feed as dicts: accession, cik, form, name, updated. Entries without them are skipped."""
    entries = []
    for body in re.findall(r"<entry>(.*?)</entry>", text, re.S):
        title = re.search(r"<title>(.*?)</title>", body, re.S)
        link = re.search(r'<link[^>]*href="(.*?)"', body)
        updated = re.search(r"<updated>(.*?)</updated>", body)
        accession = edgar.find_accession(link.group(1)) if link else None
        match = re.match(r"\s*(.+?) - (.*?) \((\d{10})\) \(", title.group(1)) if title else None
        if accession and match:
            entries.append({"accession": accession, "cik": int(match.group(3)), "form": match.group(1),
                            "name": match.group(2), "updated": updated.group(1) if updated else ""})
    return entries


def latest(client, forms=FORMS):
    """The newest entries for each form type (the first page of each feed), without using the cache."""
    found = []
    for form in forms:
        found += parse_feed(client.get_bytes(FEED_URL.format(form=form, start=0), use_cache=False).decode("utf-8", "replace"))
    return found
