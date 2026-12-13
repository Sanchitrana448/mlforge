"""
Feature drift: live request statistics vs the training distribution.

Two checks per feature, and either one flags drift:

- Mean shift: how far the live mean has moved, in training standard
  deviations. Cheap and easy to read, but it only sees the centre: a
  feature that splits into two groups either side of its old mean reads as
  perfectly stable.
- PSI (population stability index): training values are binned (quintiles for
  continuous features, one bin per value for discrete ones), and PSI sums
  (live% - train%) * ln(live% / train%) across the bins. It sees changes in
  shape, not just in the mean. 0.25 is the usual "significant shift" line.

PSI is biased upwards on small samples (roughly bins / n with no drift at
all), so it is only computed once there are PSI_MIN_SAMPLES live requests;
below that only the mean shift is used. Both thresholds were checked by
simulation in tests/test_drift_psi.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

DRIFT_Z_THRESHOLD = 2.5
PSI_THRESHOLD = 0.25
PSI_MIN_SAMPLES = 100
N_BINS = 5
MAX_DISCRETE_VALUES = 10
_EPS = 1e-4  # stands in for an empty bin so the log stays finite


@dataclass
class FeatureDriftReport:
    feature: str
    training_mean: float
    live_mean: float
    z_shift: float
    psi: Optional[float]
    drifted: bool


def reference_bins(values) -> dict:
    """Describe the training distribution of one feature, for PSI later."""
    v = np.asarray(values, dtype=float)
    uniques = np.unique(v)
    if len(uniques) <= MAX_DISCRETE_VALUES:
        counts = np.array([(v == u).sum() for u in uniques], dtype=float)
        return {"kind": "discrete", "values": uniques.tolist(), "expected": (counts / len(v)).tolist()}
    edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    counts = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1)
    return {"kind": "continuous", "edges": edges.tolist(), "expected": (counts / len(v)).tolist()}


def _live_proportions(ref: dict, values: np.ndarray) -> tuple[list, list]:
    """Live proportions per training bin, plus an 'unseen value' bin for discrete features."""
    expected = list(ref["expected"])
    if ref["kind"] == "discrete":
        known = ref["values"]
        counts = [float((values == k).sum()) for k in known]
        unseen = float(len(values) - sum(counts))
        counts.append(unseen)
        expected.append(0.0)
    else:
        counts = np.bincount(np.searchsorted(ref["edges"], values, side="right"), minlength=len(expected)).astype(float).tolist()
    actual = [c / len(values) for c in counts]
    return expected, actual


def psi(expected: List[float], actual: List[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual):
        e, a = max(e, _EPS), max(a, _EPS)
        total += (a - e) * math.log(a / e)
    return total


def compute_drift(
    training_stats: Dict[str, dict], live_samples: List[Dict[str, float]]
) -> List[FeatureDriftReport]:
    if not live_samples:
        return []
    reports = []
    for feature, stats in training_stats.items():
        values = [s[feature] for s in live_samples if feature in s]
        if not values:
            continue
        live_mean = sum(values) / len(values)
        std = stats["std"] or 1e-6
        z_shift = abs(live_mean - stats["mean"]) / std

        feature_psi = None
        # Models trained before PSI was added have no bins; they get the mean check only.
        if stats.get("bins") and len(values) >= PSI_MIN_SAMPLES:
            feature_psi = psi(*_live_proportions(stats["bins"], np.asarray(values, dtype=float)))

        reports.append(
            FeatureDriftReport(
                feature=feature,
                training_mean=round(stats["mean"], 3),
                live_mean=round(live_mean, 3),
                z_shift=round(z_shift, 3),
                psi=round(feature_psi, 3) if feature_psi is not None else None,
                drifted=z_shift > DRIFT_Z_THRESHOLD or (feature_psi is not None and feature_psi > PSI_THRESHOLD),
            )
        )
    return reports
