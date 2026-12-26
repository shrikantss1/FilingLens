from filinglens.store import point_id

ROW = {"pages": [1], "text": "hello"}


def test_point_id_is_stable_and_valid():
    assert point_id("A", ROW) == point_id("A", dict(ROW))
    assert len(point_id("A", ROW)) == 36


def test_point_id_changes_with_document_pages_or_text():
    ids = {point_id("A", ROW), point_id("B", ROW),
           point_id("A", {**ROW, "pages": [2]}), point_id("A", {**ROW, "text": "bye"})}
    assert len(ids) == 4
