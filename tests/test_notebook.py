"""Unit tests: the edge notebook keeps each engine's full flight history."""
from edge.notebook import Notebook


def test_each_engine_has_its_own_page():
    nb = Notebook()
    nb.add({"engine_id": 7, "flight": 1})
    nb.add({"engine_id": 7, "flight": 2})
    page = nb.add({"engine_id": 9, "flight": 1})

    assert len(nb.pages[7]) == 2
    assert len(page) == 1
    assert nb.engines() == 2


def test_page_is_ordered_oldest_first():
    nb = Notebook()
    for flight in (1, 2, 3):
        page = nb.add({"engine_id": 7, "flight": flight})

    assert [m["flight"] for m in page] == [1, 2, 3]


def test_page_respects_the_safety_limit():
    nb = Notebook(max_flights=5)
    for flight in range(1, 9):
        page = nb.add({"engine_id": 7, "flight": flight})

    assert [m["flight"] for m in page] == [4, 5, 6, 7, 8]
