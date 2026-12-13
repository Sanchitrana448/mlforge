"""PSI drift detection: catches changes in shape that the mean check cannot see."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import drift, main, train
from app.data import FEATURE_COLUMNS, generate_dataset


@pytest.fixture(scope="module")
def stats():
    df = generate_dataset(5000, seed=42)
    return {
        c: {"mean": float(df[c].mean()), "std": float(df[c].std()), "bins": drift.reference_bins(df[c].values)}
        for c in FEATURE_COLUMNS
    }


def _report(stats, live_df, feature):
    return {r.feature: r for r in drift.compute_drift(stats, live_df.to_dict("records"))}[feature]


def test_reference_bins_use_values_for_discrete_and_quantiles_for_continuous(stats):
    assert stats["contract_type"]["bins"]["kind"] == "discrete"
    assert stats["contract_type"]["bins"]["values"] == [0.0, 1.0, 2.0]
    cont = stats["monthly_charge"]["bins"]
    assert cont["kind"] == "continuous" and len(cont["expected"]) == drift.N_BINS
    assert sum(cont["expected"]) == pytest.approx(1.0)


def test_in_distribution_traffic_is_not_flagged(stats):
    live = generate_dataset(200, seed=7)
    assert not any(r.drifted for r in drift.compute_drift(stats, live.to_dict("records")))


def test_split_around_the_same_mean_is_caught_by_psi_not_the_mean(stats):
    live = generate_dataset(100, seed=8)
    rng = np.random.default_rng(0)
    live["monthly_charge"] = 70 + rng.choice([-45, 45], len(live)) + rng.normal(0, 5, len(live))
    r = _report(stats, live, "monthly_charge")
    assert r.z_shift < drift.DRIFT_Z_THRESHOLD
    assert r.psi > drift.PSI_THRESHOLD and r.drifted


def test_psi_waits_for_enough_samples(stats):
    live = generate_dataset(drift.PSI_MIN_SAMPLES - 1, seed=9)
    assert all(r.psi is None for r in drift.compute_drift(stats, live.to_dict("records")))


def test_unseen_discrete_values_count_towards_psi(stats):
    live = generate_dataset(100, seed=10)
    live["num_support_tickets"] = 40  # never seen in training
    assert _report(stats, live, "num_support_tickets").psi > drift.PSI_THRESHOLD


def test_model_trained_before_psi_still_gets_the_mean_check():
    old_stats = {"tenure_months": {"mean": 30.0, "std": 5.0}}
    reports = drift.compute_drift(old_stats, [{"tenure_months": 80.0}] * 200)
    assert reports[0].psi is None and reports[0].drifted


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "REGISTRY_DIR", tmp_path)
    monkeypatch.setattr(main, "REGISTRY_DIR", tmp_path)
    with TestClient(main.app) as c:  # runs startup, which trains a fresh model with PSI bins
        c.post("/live/reset")
        yield c


def test_simulated_normal_traffic_reads_stable_and_drifted_traffic_does_not(client):
    client.post("/live/simulate?n=200")
    normal = client.get("/drift").json()
    assert normal["n_live_samples"] == 200
    assert all(f["psi"] is not None for f in normal["features"])
    assert not normal["any_drift_detected"]

    client.post("/live/reset")
    client.post("/live/simulate?n=100&drifted=true")
    assert client.get("/drift").json()["any_drift_detected"]


def test_simulate_size_is_capped(client):
    assert client.post("/live/simulate?n=0").status_code == 422
    assert client.post("/live/simulate?n=201").status_code == 422
