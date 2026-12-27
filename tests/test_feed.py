from filinglens.feed import parse_feed

SAMPLE = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>Latest Filings</title>
<entry><title>10-Q - SPARTA COMMERCIAL SERVICES, INC. (0000318299) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/318299/000149315226058237/0001493152-26-058237-index.htm"/>
<summary type="html">Filed: 2026-12-23</summary><updated>2026-12-23T17:31:12-05:00</updated></entry>
<entry><title>10-Q/A - Karman Holdings Inc. (0002040127) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/2040127/000119312526508825/0001193125-26-508825-index.htm"/>
<updated>2026-12-23T17:20:16-05:00</updated></entry>
<entry><title>an entry with no accession</title><link href="https://example.com/x"/><updated>2026-12-23T17:00:00-05:00</updated></entry>
</feed>"""


def test_entries_give_accession_cik_form_and_time():
    entries = parse_feed(SAMPLE)
    assert [e["accession"] for e in entries] == ["0001493152-26-058237", "0001193125-26-508825"]
    assert entries[0] == {"accession": "0001493152-26-058237", "cik": 318299, "form": "10-Q",
                          "name": "SPARTA COMMERCIAL SERVICES, INC.", "updated": "2026-12-23T17:31:12-05:00"}
    assert entries[1]["form"] == "10-Q/A" and entries[1]["cik"] == 2040127


def test_empty_or_odd_feeds_give_no_entries():
    assert parse_feed("") == [] and parse_feed("<feed></feed>") == []
