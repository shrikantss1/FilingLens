import pytest

from filinglens import config

needs_data = pytest.mark.skipif(
    not (config.DATA_DIR / "financebench_open_source.jsonl").exists(),
    reason="data/ is not in the repo",
)


@needs_data
def test_filing_metadata():
    assert config.filing_metadata("3M_2018_10K") == {
        "doc_name": "3M_2018_10K",
        "company": "3M",
        "doc_type": "10k",
        "doc_period": 2018,
    }


@needs_data
def test_unknown_document_fails_clearly():
    with pytest.raises(KeyError, match="NOPE_2020_10K"):
        config.filing_metadata("NOPE_2020_10K")


@needs_data
def test_every_evaluation_document_has_metadata():
    for name in config.eval_doc_names():
        meta = config.filing_metadata(name)
        assert meta["company"] and meta["doc_type"] and isinstance(meta["doc_period"], int)
