import pytest

from filinglens import edgar


def test_user_agent_needs_a_contact_email():
    with pytest.raises(edgar.EdgarConfigError, match="contact email"):
        edgar.user_agent({})
    with pytest.raises(edgar.EdgarConfigError):
        edgar.user_agent({"EDGAR_USER_AGENT": "FilingLens research"})
    assert edgar.user_agent({"EDGAR_USER_AGENT": "FilingLens a@b.com"}) == "FilingLens a@b.com"


def test_read_env_file_strips_quotes_and_comments(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# note\nEDGAR_USER_AGENT="Name a@b.com"\nOTHER=1\n')
    assert edgar.read_env_file(path) == {"EDGAR_USER_AGENT": "Name a@b.com", "OTHER": "1"}
    assert edgar.read_env_file(tmp_path / "missing") == {}


def test_accession_numbers():
    assert edgar.accession_with_dashes("000155837019000470") == "0001558370-19-000470"
    assert edgar.accession_with_dashes("0001558370-19-000470") == "0001558370-19-000470"
    link = "https://investors.3m.com/financials/sec-filings/content/0001558370-19-000470/0001558370-19-000470.pdf"
    assert edgar.find_accession(link) == "0001558370-19-000470"
    assert edgar.find_accession("https://example.com/static-files/abc") is None


def test_urls():
    assert edgar.submissions_url(66740) == "https://data.sec.gov/submissions/CIK0000066740.json"
    assert edgar.filing_url("0000066740", "0001558370-19-000470", "mmm-20181231x10k.htm") == (
        "https://www.sec.gov/Archives/edgar/data/66740/000155837019000470/mmm-20181231x10k.htm")


def test_recent_filings_reads_the_column_layout():
    data = {"filings": {"recent": {
        "accessionNumber": ["a", "b"], "form": ["10-K", "8-K"], "filingDate": ["2019-02-07", "2019-03-01"],
        "reportDate": ["2018-12-31", ""], "primaryDocument": ["x.htm", "y.htm"],
        "acceptanceDateTime": ["2019-02-07T06:15:34.000Z", "2019-03-01T12:00:00.000Z"]}}}
    rows = edgar.recent_filings(data)
    assert rows[0] == {"accession": "a", "form": "10-K", "filing_date": "2019-02-07",
                       "report_date": "2018-12-31", "accepted_at": "2019-02-07T06:15:34.000Z", "document": "x.htm"}
    assert [r["form"] for r in rows] == ["10-K", "8-K"]


def test_requests_are_spaced_out():
    now, slept = [0.0], []
    client = edgar.Client("FilingLens a@b.com", clock=lambda: now[0], sleep=lambda s: slept.append(s))
    client._wait()          # first request: no wait
    now[0] += 0.05
    client._wait()          # 0.05 s after the last one: waits the rest of the interval
    now[0] += 1.0
    client._wait()          # long after: no wait
    assert slept == [pytest.approx(edgar.MIN_INTERVAL - 0.05)]
