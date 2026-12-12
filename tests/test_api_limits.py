"""The public demo must not let a visitor replace or overload the served model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from app import main, train

RECORD = {
    "tenure_months": 12,
    "monthly_charge": 70,
    "total_charge": 840,
    "num_support_tickets": 1,
    "contract_type": 0,
    "has_internet_addon": 1,
    "avg_monthly_usage_gb": 150,
    "late_payments_last_year": 0,
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Keep test runs out of the repo's model registry.
    monkeypatch.setattr(train, "REGISTRY_DIR", tmp_path)
    monkeypatch.setattr(main, "REGISTRY_DIR", tmp_path)
    return TestClient(main.app)


def test_train_is_disabled_without_admin_token(client, monkeypatch):
    monkeypatch.setattr(main, "ADMIN_TOKEN", "")
    assert client.post("/train").status_code == 403


def test_train_rejects_missing_or_wrong_token(client, monkeypatch):
    monkeypatch.setattr(main, "ADMIN_TOKEN", "s3cret")
    assert client.post("/train").status_code == 401
    assert client.post("/train", headers={"X-Admin-Token": "wrong"}).status_code == 401


@pytest.mark.parametrize("n_rows", [-5, 10, 999, 20001, 1_000_000])
def test_train_rejects_out_of_range_n_rows(client, monkeypatch, n_rows):
    monkeypatch.setattr(main, "ADMIN_TOKEN", "s3cret")
    r = client.post(f"/train?n_rows={n_rows}", headers={"X-Admin-Token": "s3cret"})
    assert r.status_code == 422


def test_train_with_token_hot_swaps_the_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ADMIN_TOKEN", "s3cret")
    r = client.post("/train?n_rows=1000", headers={"X-Admin-Token": "s3cret"})
    assert r.status_code == 200
    assert main._STATE["metadata"]["version"] == r.json()["version"]
    assert (tmp_path / "current.json").exists()


def test_batch_predict_size_is_capped(client):
    assert client.post("/batch-predict", json={"records": []}).status_code == 422
    too_many = {"records": [RECORD] * (main.MAX_BATCH + 1)}
    assert client.post("/batch-predict", json=too_many).status_code == 422


def test_recent_predictions_limit_is_bounded(client):
    assert client.get("/predictions/recent?limit=0").status_code == 422
    assert client.get("/predictions/recent?limit=501").status_code == 422
