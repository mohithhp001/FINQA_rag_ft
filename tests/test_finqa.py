import pytest

from finqa import Index, Segment, answer, load_segments
from finqa.evaluate import run
from finqa.index import clean, years_in


@pytest.fixture(scope="session")
def index():
    return Index(load_segments())


@pytest.mark.parametrize("text,years", [
    ("in FY2023-24", {24}), ("FY25 profit", {25}), ("FY 2024–25", {25}), ("as on March 31, 2025", {25}),
    ("compare FY24 and FY25", {24, 25}), ("how many branches", set()), ("FY2018-19", {19}),
])
def test_years_in(text, years):
    assert years_in(text) == years


def test_clean_restores_the_rupee_sign():
    assert clean("Deposits H27,14,714.9 crore at  HDFC") == "Deposits ₹27,14,714.9 crore at HDFC"


def test_year_in_the_question_filters_results(index):
    assert {h.segment.year for h in index.search("total deposits in FY25", 10)} == {25}


def test_answer_quotes_the_figure_and_its_source(index):
    a = answer(index, "What were total deposits in FY2023-24?")
    assert a.answered and "23,79,786" in a.text
    assert "23,79,786" in a.evidence[0].segment.text and a.evidence[0].segment.year == 24


@pytest.mark.parametrize("q", ["What was net interest margin in FY2018-19?", "What is the recipe for sambar?", ""])
def test_declines_what_it_cannot_support(index, q):
    assert not answer(index, q).answered


def test_small_index_and_bad_mode():
    small = Index([Segment(f"a:{i}", 24, "", t) for i, t in enumerate(["net profit rose", "net profit fell", "branch count rose"])])
    assert "branch" in small.search("branch count", 1)[0].segment.text
    with pytest.raises(ValueError):
        small.search("x", mode="magic")


def test_benchmark_does_not_regress(index):
    r = run(index)
    assert r["retrieval"]["Hybrid + year"]["hit@5"] >= 0.9
    assert r["retrieval"]["Hybrid + year"]["hit@5"] > r["retrieval"]["BM25"]["hit@5"]
    assert r["answers"][0] >= 18
    assert r["declined"][0] == r["declined"][1]
