"""Read the company, year and filing type out of a question, and turn them into
a Qdrant filter. Plain text rules, no LLM.

A question that names "3M" and "FY2018" gets a filter: company is 3M and doc_period
is 2018. A part the question doesn't mention is left open. Matching is strict: if
a rule picks the wrong company or year, the right filing is excluded, so the
evaluation reports how often the evidence filing survives the filter.
"""
import re

from qdrant_client import models

from filinglens import config

# Other ways questions refer to a company. Keys are company names in the data.
NICKNAMES = {
    "American Express": ["amex"],
    "Johnson & Johnson": ["jnj", "j&j", "johnson and johnson"],
    "JPMorgan": ["jp morgan", "jpm", "chase"],
    "MGM Resorts": ["mgm"],
    "Ulta Beauty": ["ulta"],
    "Coca-Cola": ["coke"],
    "Activision Blizzard": ["activision"],
    "Lockheed Martin": ["lockheed"],
    "American Water Works": ["american water"],
    "AES Corporation": ["aes"],
    "CVS Health": ["cvs"],
    "PG&E Corporation": ["pg&e", "pge"],
    "PepsiCo": ["pepsi"],
    "Walmart": ["wal mart"],
    "Paypal": ["pay pal"],
}
CASE_SENSITIVE = {"Block"}  # "block" is also an ordinary word
SUFFIX = re.compile(r"\s+(corporation|corp\.?|inc\.?)$", re.I)

DOC_TYPES = [  # (pattern in the question, doc_type values in the data)
    (r"\b10-?k\b|annual report", ["10k", "10k_annualreport"]),
    (r"\b10-?q\b", ["10q"]),
    (r"\b8-?k\b", ["8k"]),
    (r"\bearnings (release|report|call)\b|\bearnings\b", ["Earnings"]),
]


def _plain(text, lower=True):
    """Drop apostrophes, turn hyphens into spaces, so McDonald's and Coca-Cola match."""
    text = re.sub(r"[’']", "", text).replace("-", " ")
    return text.lower() if lower else text


def _company_pattern(company):
    names = [SUFFIX.sub("", company)] + NICKNAMES.get(company, [])
    body = "|".join(re.escape(_plain(n, lower=company not in CASE_SENSITIVE)) for n in names)
    flags = 0 if company in CASE_SENSITIVE else re.I
    return re.compile(rf"(?<![A-Za-z0-9])(?:{body})s?(?![A-Za-z0-9])", flags)


def parse_question(question, companies=None):
    """Return {"companies", "years", "doc_types"}; each is a set, or None if not mentioned."""
    companies = companies if companies is not None else sorted(
        {row["company"] for row in config.documents().values()})
    found = {c for c in companies
             if _company_pattern(c).search(_plain(question, lower=c not in CASE_SENSITIVE))}

    years = {int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", question)}
    years |= {2000 + int(y) for y in re.findall(r"\bFY\s?'?(\d\d)\b", question, re.I)}

    types = set()
    for pattern, values in DOC_TYPES:
        if re.search(pattern, question, re.I):
            types.update(values)

    return {"companies": found or None, "years": years or None, "doc_types": types or None}


def allows(spec, filing):
    """Would this filing (a row from documents()) pass the filter?"""
    return ((spec["companies"] is None or filing["company"] in spec["companies"])
            and (spec["years"] is None or filing["doc_period"] in spec["years"])
            and (spec["doc_types"] is None or filing["doc_type"] in spec["doc_types"]))


CURRENT_ONLY = models.FieldCondition(key="is_current", match=models.MatchValue(value=True))


def to_qdrant_filter(spec, current_only=False):
    """The Qdrant filter for a parsed question, or None if it names nothing.

    current_only adds "is_current is true", which hides chunks of filings that a later amendment
    superseded. Only the live collection has that field.
    """
    conditions = [
        models.FieldCondition(key=key, match=models.MatchAny(any=sorted(values)))
        for key, values in [("company", spec["companies"]), ("doc_period", spec["years"]),
                            ("doc_type", spec["doc_types"])] if values
    ]
    if current_only:
        conditions.append(CURRENT_ONLY)
    return models.Filter(must=conditions) if conditions else None
