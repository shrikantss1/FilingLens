from filinglens.sparse import document_vector, query_vector, term_id, tokenize


def test_tokenize_keeps_words_and_figures_and_drops_stopwords():
    assert tokenize("Purchases of property, plant and equipment (1,577)") == [
        "purchases", "property", "plant", "equipment", "1,577"]
    assert tokenize("FY2018 revenue was $5,363.2 million.") == ["fy", "2018", "revenue", "5,363.2", "million"]


def test_term_id_is_stable():
    assert term_id("revenue") == term_id("revenue")
    assert term_id("revenue") != term_id("income")


def test_query_vector_has_weight_one_per_distinct_word():
    indices, values = query_vector("revenue revenue growth")
    assert len(indices) == 2 and values == [1.0, 1.0]
    assert indices == sorted(indices)


def test_repeated_words_weigh_more_but_saturate():
    once = dict(zip(*document_vector("revenue grew", 2)))[term_id("revenue")]
    thrice = dict(zip(*document_vector("revenue revenue revenue grew", 4)))[term_id("revenue")]
    assert once < thrice < 3 * once


def test_longer_chunks_weigh_each_word_less():
    short = dict(zip(*document_vector("revenue grew", 10)))[term_id("revenue")]
    long_ = dict(zip(*document_vector("revenue grew " + "filler " * 30, 10)))[term_id("revenue")]
    assert long_ < short


def test_empty_text_gives_empty_vector():
    assert document_vector("the of and", 10) == ([], [])
