"""Transparent evaluation helpers; no paper result is hard-coded here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def macro_kihr(per_dimension_hits: Mapping[str, Sequence[bool]]) -> float:
    """Average dimension-level hit rates with equal dimension weights."""

    if not per_dimension_hits:
        raise ValueError("At least one dimension is required.")
    rates = []
    for dimension, hits in per_dimension_hits.items():
        if not hits:
            raise ValueError(f"Dimension '{dimension}' has no evaluated cases.")
        rates.append(sum(bool(hit) for hit in hits) / len(hits))
    return sum(rates) / len(rates)


def micro_kihr(per_dimension_hits: Mapping[str, Sequence[bool]]) -> float:
    """Pool all hits and evaluated cases before calculating the ratio."""

    hits = sum(sum(bool(hit) for hit in values) for values in per_dimension_hits.values())
    total = sum(len(values) for values in per_dimension_hits.values())
    if total == 0:
        raise ValueError("Micro KIHR requires at least one evaluated case.")
    return hits / total


def overall_kihr(simple_kihr: float, complex_kihr: float) -> float:
    """Mean of simple and complex KIHR; never label this value as complex KIHR."""

    return (simple_kihr + complex_kihr) / 2


def binary_precision(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute TP/(TP+FP), raising a clear error when no positive is predicted."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Precision requires at least one case.")
    true_positive = sum(bool(t) and bool(p) for t, p in zip(y_true, y_pred))
    predicted_positive = sum(bool(p) for p in y_pred)
    if predicted_positive == 0:
        raise ValueError("Precision is undefined when no positive case is predicted.")
    return true_positive / predicted_positive
