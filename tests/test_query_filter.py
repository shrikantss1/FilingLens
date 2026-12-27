from filinglens.query_filter import allows, parse_question, to_qdrant_filter

COMPANIES = ["3M", "Block", "Coca-Cola", "Johnson & Johnson", "McDonalds", "Best Buy", "AES Corporation"]


def parse(question):
    return parse_question(question, COMPANIES)


def test_company_and_year():
    spec = parse("What is the FY2018 capital expenditure amount for 3M?")
    assert spec == {"companies": {"3M"}, "years": {2018}, "doc_types": None}


def test_nicknames_spacing_and_possessives():
    assert parse("Are JnJ's FY2022 financials growing?")["companies"] == {"Johnson & Johnson"}
    assert parse("What is Coca Cola's FY2021 margin?")["companies"] == {"Coca-Cola"}
    assert parse("McDonald's revenue in 2022")["companies"] == {"McDonalds"}
    assert parse("Was Best Buy's cash lower in FY 2023 than Q2 of FY2024?")["years"] == {2023, 2024}


def test_company_name_inside_another_word_is_ignored():
    assert parse("What is the total cost of 3Mx products?")["companies"] is None
    assert parse("Which aesthetic changed?")["companies"] is None


def test_block_needs_capital_letter():
    assert parse("Did Block grow in 2021?")["companies"] == {"Block"}
    assert parse("Why did they block the sale in 2021?")["companies"] is None


def test_years_two_digit_ranges_and_dates():
    assert parse("average of FY17 - FY19")["years"] == {2017, 2019}
    assert parse("from FY2017 to FY2019")["years"] == {2017, 2019}
    assert parse("effective August 30, 2023")["years"] == {2023}
    assert parse("a total of $12,345 million")["years"] is None


def test_filing_types():
    assert parse("in the 10-K for 3M")["doc_types"] == {"10k", "10k_annualreport"}
    assert parse("the 8-K dated 2023")["doc_types"] == {"8k"}
    assert parse("the earnings release of Q2")["doc_types"] == {"Earnings"}
    assert parse("What is the revenue?")["doc_types"] is None


def test_nothing_mentioned_gives_no_filter():
    assert to_qdrant_filter(parse("What is the revenue?")) is None


def test_qdrant_filter_has_one_condition_per_part():
    flt = to_qdrant_filter(parse("3M FY2018 10-K"))
    assert [c.key for c in flt.must] == ["company", "doc_period", "doc_type"]


def test_current_only_adds_the_is_current_condition():
    assert [c.key for c in to_qdrant_filter(parse("3M FY2018"), current_only=True).must] == [
        "company", "doc_period", "is_current"]
    assert [c.key for c in to_qdrant_filter(parse("What is the revenue?"), current_only=True).must] == ["is_current"]
    assert to_qdrant_filter(parse("What is the revenue?")) is None


def test_allows():
    spec = parse("3M FY2018")
    assert allows(spec, {"company": "3M", "doc_period": 2018, "doc_type": "10k"})
    assert not allows(spec, {"company": "3M", "doc_period": 2019, "doc_type": "10k"})
    assert not allows(spec, {"company": "Block", "doc_period": 2018, "doc_type": "10k"})
