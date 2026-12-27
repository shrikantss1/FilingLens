"""Build config/watchlist.csv: the companies the live feed watches, with their EDGAR CIK.

usage (from the repo root): build_watchlist.py
Starts from the 40 companies of the dataset. A CIK comes from the dataset's links where they contain
one ("CIK-0000320193"), otherwise from EDGAR's ticker list by company name, otherwise from
OVERRIDES below. Every CIK is then checked against EDGAR's own name for it and its latest 10-K
or 10-Q, so a wrong match shows up in the printed table. Review that table before trusting the file.
Makes about 40 requests to EDGAR (cached afterwards).
"""
import csv
import datetime
import re

from filinglens import config, edgar
from filinglens.registry import WANTED_FORMS

# For companies whose dataset links carry no CIK and which are no longer in EDGAR's ticker list.
# These are checked like all the others: the printed EDGAR name must match.
# AMD's CIK, 2488, is the first part of the accession numbers in the dataset's own AMD links (0000002488-...).
OVERRIDES = {"Activision Blizzard": 718877, "Foot Locker": 850209, "AMD": 2488}
EDGAR_NAMES = {"AMD": "Advanced Micro Devices"}  # EDGAR's name where it differs from the dataset's
STOP = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "the", "holdings", "group", "and"}


def words(name):
    return [w for w in re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("&", " and ")).split() if w not in STOP]


CUTOFF = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()  # no 10-K or 10-Q since: inactive
client = edgar.Client()
tickers = list(client.get_json("https://www.sec.gov/files/company_tickers.json").values())

links = {}
for row in config.documents().values():
    match = re.search(r"CIK-(\d{10})", row["doc_link"])
    if match:
        links.setdefault(row["company"], set()).add(int(match.group(1)))

rows = []
for company in sorted({r["company"] for r in config.documents().values()}):
    source = ""
    if len(links.get(company, ())) == 1:
        cik, source = next(iter(links[company])), "dataset link"
    elif company in OVERRIDES:
        cik, source = OVERRIDES[company], "override"
    else:
        wanted = words(company)
        hits = [t for t in tickers if words(t["title"])[:len(wanted)] == wanted]
        cik, source = (min(hits, key=lambda t: len(t["title"]))["cik_str"], "ticker list") if hits else (None, "")
    if cik is None:
        rows.append({"company": company, "ticker": "", "cik": "", "edgar_name": "NOT FOUND", "source": "",
                     "latest_filing": "", "name_ok": False, "active": "no"})
        continue
    subs = client.get_json(edgar.submissions_url(cik))
    filings = [f for f in edgar.recent_filings(subs) if f["form"] in WANTED_FORMS]
    latest = max((f["filing_date"] for f in filings), default="")
    expected = set(words(EDGAR_NAMES.get(company, company)))
    ok = expected <= set(words(subs["name"])) or set(words(subs["name"])) <= expected
    rows.append({"company": company, "ticker": (subs.get("tickers") or [""])[0], "cik": cik,
                 "edgar_name": subs["name"], "source": source, "latest_filing": latest, "name_ok": ok,
                 "active": "yes" if latest >= CUTOFF else "no"})

print(f"{'company':<22}{'ticker':<7}{'cik':>9}  {'EDGAR name':<34}{'source':<13}{'latest 10-K/Q':<14}active")
for r in rows:
    flag = "" if r["name_ok"] else "   <-- CHECK NAME"
    print(f"{r['company']:<22}{r['ticker']:<7}{str(r['cik']):>9}  {r['edgar_name'][:33]:<34}{r['source']:<13}{r['latest_filing']:<14}{r['active']}{flag}")

with open(config.ROOT / "config" / "watchlist.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["company", "ticker", "cik", "edgar_name", "latest_filing", "active"])
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r[k] for k in writer.fieldnames})
print(f"\nwrote config/watchlist.csv: {sum(r['active'] == 'yes' for r in rows)} active of {len(rows)} companies "
      f"(active = a 10-K or 10-Q filed since {CUTOFF}); {client.requests_made} requests to EDGAR")
