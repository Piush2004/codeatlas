"""Retrieval metrics. A gold span counts as found when a retrieved chunk overlaps it (same file, lines intersect)."""

from __future__ import annotations

import statistics
from typing import Protocol


class Span(Protocol):
    path: str
    start_line: int
    end_line: int


def overlaps(chunk: Span, gold: Span) -> bool:
    return chunk.path == gold.path and chunk.start_line <= gold.end_line and gold.start_line <= chunk.end_line


def _found(ranked: list[Span], gold: list[Span], k: int) -> list[bool]:
    top = ranked[:k]
    return [any(overlaps(c, g) for c in top) for g in gold]


def recall_at_k(ranked: list[Span], gold: list[Span], k: int) -> float:
    """Fraction of gold spans found in the top k."""
    return sum(_found(ranked, gold, k)) / len(gold) if gold else 0.0


def all_gold_at_k(ranked: list[Span], gold: list[Span], k: int) -> float:
    """1.0 only if every gold span is in the top k (the multi-hop metric)."""
    return 1.0 if gold and all(_found(ranked, gold, k)) else 0.0


def mrr_at_k(ranked: list[Span], gold: list[Span], k: int) -> float:
    for i, c in enumerate(ranked[:k], start=1):
        if any(overlaps(c, g) for g in gold):
            return 1.0 / i
    return 0.0


def first_rank(ranked: list[Span], gold: list[Span]) -> int | None:
    for i, c in enumerate(ranked, start=1):
        if any(overlaps(c, g) for g in gold):
            return i
    return None


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]
