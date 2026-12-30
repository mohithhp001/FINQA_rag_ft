"""Benchmark. A passage is relevant if it is from the right year and states the metric with its true value."""

from __future__ import annotations

import json
import re

from .index import DATA, Index, Segment
from .qa import answer


def load_benchmark() -> dict:
    return json.loads((DATA / "benchmark.json").read_text(encoding="utf-8"))


def relevant(item: dict, s: Segment) -> bool:
    return (s.year == item["year"] and any(v in s.text for v in item["values"])
            and re.search(item["keywords"], s.text, re.I) is not None)


def retrieval(index: Index, items: list[dict], k: int = 10, **search) -> dict[str, float]:
    ranks = []
    for item in items:
        hits = index.search(item["question"], k, **search)
        ranks.append(next((r for r, h in enumerate(hits, 1) if relevant(item, h.segment)), None))
    n = len(items)
    return {"hit@1": sum(r == 1 for r in ranks) / n, "hit@5": sum(bool(r and r <= 5) for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def run(index: Index) -> dict:
    bench = load_benchmark()
    items = bench["answerable"]
    rows = {"BM25": retrieval(index, items, mode="bm25", use_year=False),
            "BM25 + year": retrieval(index, items, mode="bm25"),
            "Hybrid": retrieval(index, items, mode="hybrid", use_year=False),
            "Dense + year": retrieval(index, items, mode="dense"),
            "Hybrid + year": retrieval(index, items, mode="hybrid")}
    right, wrong = 0, []
    for item in items:
        a = answer(index, item["question"])
        ok = a.answered and any(v in a.text for v in item["values"])
        right += ok
        if not ok:
            wrong.append((item["question"], a.text))
    declined = sum(not answer(index, q).answered for q in bench["unanswerable"])
    return {"retrieval": rows, "answers": (right, len(items)), "declined": (declined, len(bench["unanswerable"])), "wrong": wrong}
