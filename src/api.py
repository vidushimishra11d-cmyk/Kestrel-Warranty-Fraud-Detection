
# ==========================================
# KESTREL HOME - FRAUD DETECTION API
# ==========================================

import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from joblib import load


# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_fraud_model.joblib"

model = load(MODEL_PATH)


# ==========================================
# 2. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Kestrel Home Warranty Fraud Detection API",
    description="API for scoring warranty claims and identifying review signals.",
    version="1.0.0"
)


# ==========================================
# 3. DEFINE INPUT JSON STRUCTURE
# ==========================================

class ClaimInput(BaseModel):

    claim_id: str = Field(min_length=1)
    submitted_at: str
    partner_id: str = Field(min_length=1)
    sku: str = Field(min_length=1)
    product_serial: str = Field(min_length=1)

    days_since_purchase: int = Field(ge=0)
    claim_amount_inr: float = Field(gt=0)

    photo_attached: str
    partner_inspected: str

    customer_prior_claims: int = Field(ge=0)

    # Reference information supplied with the request
    product_family: str = Field(min_length=1)
    list_price_inr: float = Field(gt=0)
    warranty_months: int = Field(gt=0)

    partner_city: str = "Unknown"
    partner_type: str = "Unknown"
    partner_age_days: int = Field(default=0, ge=0)

    # Historical serial information is unavailable without private history
    serial_previous_claim_count: int = Field(default=0, ge=0)

    @field_validator("photo_attached", "partner_inspected")
    @classmethod
    def validate_yes_no(cls, value):
        value = value.upper()

        if value not in ["Y", "N"]:
            raise ValueError("Value must be Y or N.")

        return value


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

def prepare_claim_features(claim):

    submitted_at = pd.to_datetime(
        claim.submitted_at,
        errors="coerce"
    )

    if pd.isna(submitted_at):
        raise HTTPException(
            status_code=400,
            detail="Invalid submitted_at date."
        )

    clean_serial = (
        claim.product_serial
        .upper()
        .strip()
        .replace("-", "")
        .replace(" ", "")
    )

    claim_price_ratio = (
        claim.claim_amount_inr / claim.list_price_inr
    )

    high_value_claim = int(
        claim.claim_amount_inr > 10000
    )

    multiple_prior_claims = int(
        claim.customer_prior_claims >= 2
    )

    is_after_policy_change = int(
        submitted_at >= pd.Timestamp("2026-05-01")
    )

    repeated_serial = int(
        claim.serial_previous_claim_count > 0
    )

    features = pd.DataFrame([{

        "days_since_purchase": claim.days_since_purchase,
        "claim_amount_inr": claim.claim_amount_inr,
        "customer_prior_claims": claim.customer_prior_claims,
        "claim_month": submitted_at.month,
        "claim_year": submitted_at.year,
        "claim_weekday": submitted_at.day_of_week,
        "is_after_policy_change": is_after_policy_change,
        "partner_age_days": claim.partner_age_days,
        "list_price_inr": claim.list_price_inr,
        "warranty_months": claim.warranty_months,
        "claim_price_ratio": claim_price_ratio,
        "high_value_claim": high_value_claim,
        "multiple_prior_claims": multiple_prior_claims,
        "serial_previous_claim_count": claim.serial_previous_claim_count,
        "repeated_serial": repeated_serial,
        "photo_attached": claim.photo_attached,
        "partner_inspected": claim.partner_inspected,
        "city": claim.partner_city,
        "partner_type": claim.partner_type,
        "family": claim.product_family

    }])

    return features, {
        "claim_price_ratio": claim_price_ratio,
        "high_value_claim": high_value_claim,
        "multiple_prior_claims": multiple_prior_claims,
        "serial_previous_claim_count": claim.serial_previous_claim_count,
        "partner_age_days": claim.partner_age_days
    }


# ==========================================
# 5. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict_fraud(claim: ClaimInput):

    features, details = prepare_claim_features(claim)

    fraud_score = float(
        model.predict_proba(features)[0][1]
    )

    reasons = []

    if claim.customer_prior_claims >= 2:
        reasons.append(
            "Customer has two or more previous claims."
        )

    if details["serial_previous_claim_count"] > 0:
        reasons.append(
            "The product serial number appears in historical claims."
        )

    if claim.partner_inspected == "N":
        reasons.append(
            "No partner inspection is recorded."
        )

    if claim.photo_attached == "N":
        reasons.append(
            "No claim photo is attached."
        )

    if details["claim_price_ratio"] > 1:
        reasons.append(
            "Claim amount exceeds the listed product price."
        )

    if details["high_value_claim"] == 1:
        reasons.append(
            "Claim amount exceeds Rs. 10,000."
        )

    if not reasons:
        reasons.append(
            "No predefined review signals were triggered."
        )

    return {
        "claim_id": claim.claim_id,
        "fraud_score": round(fraud_score, 4),
        "review_signals": reasons,
        "decision": "Human review required; score is not a fraud verdict."
    }


# ==========================================
# 6. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Kestrel Home Fraud Detection API is running.",
        "status": "active"
    }
