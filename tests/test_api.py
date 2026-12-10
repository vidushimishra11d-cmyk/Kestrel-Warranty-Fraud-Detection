
import sys
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import app

client = TestClient(app)


def valid_claim():
    return {
        "claim_id": "TEST001",
        "submitted_at": "2026-08-15",
        "partner_id": "SP3001",
        "sku": "KH-AF-01",
        "product_serial": "TESTSERIAL001",
        "days_since_purchase": 120,
        "claim_amount_inr": 4500,
        "photo_attached": "N",
        "partner_inspected": "N",
        "customer_prior_claims": 2,
        "product_family": "Air Fryer",
        "list_price_inr": 5199,
        "warranty_months": 12,
        "partner_city": "Pune",
        "partner_type": "authorised_service_centre",
        "partner_age_days": 500,
        "serial_previous_claim_count": 0
    }


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "active"


def test_valid_claim_prediction():
    response = client.post("/predict", json=valid_claim())

    assert response.status_code == 200
    assert response.json()["claim_id"] == "TEST001"
    assert 0 <= response.json()["fraud_score"] <= 1
    assert "review_signals" in response.json()


def test_negative_claim_amount_rejected():
    claim = valid_claim()
    claim["claim_amount_inr"] = -4500

    response = client.post("/predict", json=claim)

    assert response.status_code == 422


def test_invalid_photo_value_rejected():
    claim = valid_claim()
    claim["photo_attached"] = "MAYBE"

    response = client.post("/predict", json=claim)

    assert response.status_code == 422


def test_invalid_product_price_rejected():
    claim = valid_claim()
    claim["list_price_inr"] = 0

    response = client.post("/predict", json=claim)

    assert response.status_code == 422
