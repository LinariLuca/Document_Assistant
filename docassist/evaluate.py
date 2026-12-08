"""Measure how good the search is, with questions whose right answer is known: this is what tells a real system from a demo."""

from __future__ import annotations

import json
from typing import Dict, List

from .ingest import Chunk
from .retrieve import BM25


def evaluate(chunks: List[Chunk], questions: List[dict], stem: bool = True, k: int = 3) -> Dict[str, object]:
    """For each question the right chunk is the one containing `must_contain`.

    hit@1 / hit@k: share of questions whose right chunk is first / among the first k.
    MRR: average of 1/position of the right chunk (1 = always first, 0 = never found).
    """
    search = BM25(chunks, stem=stem)
    positions, failures = [], []
    for item in questions:
        found = [c.text.lower() for c, _ in search.search(item["question"], k=len(chunks))]
        position = next((i + 1 for i, text in enumerate(found) if item["must_contain"].lower() in text), None)
        positions.append(position)
        if position is None or position > k:
            failures.append({"question": item["question"], "position": position})
    n = len(questions)
    return {
        "questions": n,
        "hit@1": sum(p == 1 for p in positions) / n,
        f"hit@{k}": sum(p is not None and p <= k for p in positions) / n,
        "mrr": sum(1 / p for p in positions if p) / n,
        "failures": failures,
    }


def load_questions(path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
