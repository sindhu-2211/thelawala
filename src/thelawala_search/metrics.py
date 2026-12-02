"""Precision, recall, and NDCG for a hand-checked query set."""

from __future__ import annotations

import math


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    window = retrieved[:k]
    if not window:
        return 0.0 if relevant else 1.0
    return sum(1 for sku in window if sku in relevant) / len(window)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 1.0
    found = sum(1 for sku in retrieved[:k] if sku in relevant)
    return found / len(relevant)


def _dcg(grades: list[float]) -> float:
    total = 0.0
    for index, grade in enumerate(grades):
        total += (2.0 ** grade - 1.0) / math.log2(index + 2.0)
    return total


def ndcg_at_k(retrieved: list[str], grades: dict[str, float], k: int = 10) -> float:
    actual = [float(grades.get(sku, 0.0)) for sku in retrieved[:k]]
    ideal = sorted((float(grade) for grade in grades.values()), reverse=True)[:k]
    ideal_dcg = _dcg(ideal)
    if ideal_dcg == 0.0:
        return 1.0 if not any(actual) else 0.0
    return _dcg(actual) / ideal_dcg
