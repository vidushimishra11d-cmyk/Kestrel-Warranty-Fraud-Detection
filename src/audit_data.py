
import pandas as pd
import numpy as np

DATA_PATH = "data/"

# Load historical claims
df = pd.read_csv(DATA_PATH + "train.csv")
test_df = pd.read_csv(DATA_PATH + "test_unlabelled.csv")

print("\n========== 1. FRAUD LABEL DISTRIBUTION ==========")

print(df["is_fraud"].value_counts(dropna=False))

print("\nFraud labels by source:")
print(
    df.groupby(["source", "is_fraud"], dropna=False)
      .size()
      .to_string()
)

print("\n========== 2. DUPLICATE CLAIM IDs ==========")

duplicate_rows = df[df.duplicated("claim_id", keep=False)]

print("Rows belonging to duplicated claim IDs:",
      len(duplicate_rows))

print("Number of distinct duplicated claim IDs:",
      duplicate_rows["claim_id"].nunique())

print("\nExamples of duplicated claims:")
print(
    duplicate_rows[
        ["claim_id", "submitted_at", "source", "is_fraud"]
    ].head(15).to_string(index=False)
)

print("\n========== 3. DATE RANGE ==========")

df["submitted_at"] = pd.to_datetime(df["submitted_at"])

print("First claim:", df["submitted_at"].min())
print("Last claim:", df["submitted_at"].max())

print("\nClaims by source:")
print(df["source"].value_counts())

print("\n========== 4. FRAUD LABEL SUMMARY ==========")

labelled = df.dropna(subset=["is_fraud"])

print("Total labelled claims:", len(labelled))
print("Genuine claims:", (labelled["is_fraud"] == 0).sum())
print("Fraudulent claims:", (labelled["is_fraud"] == 1).sum())
print("Unlabelled claims:", df["is_fraud"].isna().sum())

print("\n========== AUDIT COMPLETE ==========")


print("\n========== 5. DUPLICATE CLAIM INVESTIGATION ==========")

duplicates = df[df.duplicated("claim_id", keep=False)]

# Check whether duplicate IDs have different fraud labels
label_conflicts = (
    duplicates.groupby("claim_id")["is_fraud"]
    .nunique(dropna=True)
)

print("Claim IDs with conflicting labels:",
      (label_conflicts > 1).sum())

# Check how many duplicate IDs have different submission dates
date_counts = duplicates.groupby("claim_id")["submitted_at"].nunique()

print("Claim IDs with multiple submission dates:",
      (date_counts > 1).sum())

# Inspect repeated claim examples
print("\nRepeated claim details:")

print(
    duplicates[
        ["claim_id", "submitted_at", "claim_amount_inr",
         "partner_id", "product_serial", "is_fraud"]
    ].head(20).to_string(index=False)
)

print("\n========== INVESTIGATION COMPLETE ==========")


print("\n========== 6. CHECKING REPEATED CLAIM DETAILS ==========")

# Compare all columns except submission date
comparison_cols = [
    col for col in df.columns
    if col not in ["claim_id", "submitted_at"]
]

duplicate_groups = df[
    df.duplicated("claim_id", keep=False)
].groupby("claim_id")

# Count how many repeated claims have differences
different_fields = duplicate_groups[comparison_cols].nunique(
    dropna=False
)

print("\nRepeated claim IDs with differences in other fields:")

for column in comparison_cols:
    count = (different_fields[column] > 1).sum()
    print(column, ":", count)

print("\nDistribution of submissions per claim:")
print(df.groupby("claim_id").size().value_counts().sort_index())


print("\n========== 7. CHECKING TEST DATA DUPLICATES ==========")

test = pd.read_csv(DATA_PATH + "test_unlabelled.csv")

print("Total test rows:", len(test))
print("Unique test claim IDs:", test["claim_id"].nunique())
print("Repeated test claim IDs:",
      test["claim_id"].duplicated().sum())

print("\n========== CHECK COMPLETE ==========")


print("\n========== 8. SERIAL NUMBER INVESTIGATION ==========")

serials = df["product_serial"].astype(str)

print("Total serial numbers:", len(serials))
print("Unique raw serial numbers:", serials.nunique())

# Standardise serial numbers for comparison
clean_serials = (
    serials
    .str.upper()
    .str.strip()
    .str.replace("-", "", regex=False)
    .str.replace(" ", "", regex=False)
)

print("Unique serials after standardisation:",
      clean_serials.nunique())

print("Serials affected by standardisation:",
      (serials != clean_serials).sum())

print("\nMost frequently occurring raw serial numbers:")
print(serials.value_counts().head(10))

print("\nMost frequently occurring standardised serial numbers:")
print(clean_serials.value_counts().head(10))

print("\n========== SERIAL INVESTIGATION COMPLETE ==========")

print("\n========== 9. REPEATED SERIAL FRAUD INVESTIGATION ==========")

serial_audit = df.copy()

# Standardise serial numbers
serial_audit["clean_serial"] = (
    serial_audit["product_serial"]
    .astype(str)
    .str.upper()
    .str.strip()
    .str.replace("-", "", regex=False)
    .str.replace(" ", "", regex=False)
)

# Remove repeated submissions of the same claim
serial_audit = serial_audit.drop_duplicates(
    subset="claim_id",
    keep="first"
)

# Exclude claims without known fraud labels
labelled = serial_audit.dropna(subset=["is_fraud"]).copy()

# Group claims by standardised serial number
serial_summary = labelled.groupby("clean_serial").agg(
    total_claims=("claim_id", "nunique"),
    fraud_cases=("is_fraud", "sum")
)

# Find serial numbers appearing in multiple claims
repeated_serials = serial_summary[
    serial_summary["total_claims"] > 1
]

print("Unique labelled serial numbers:", len(serial_summary))

print("Serial numbers appearing in multiple claims:",
      len(repeated_serials))

print("\nRepeated serials with fraud cases:")

print(
    repeated_serials[
        repeated_serials["fraud_cases"] > 0
    ].sort_values(
        "fraud_cases", ascending=False
    ).head(15)
)

print("\nRepeated serials with both genuine and fraud claims:")

print(
    repeated_serials[
        (repeated_serials["fraud_cases"] > 0) &
        (repeated_serials["fraud_cases"] < repeated_serials["total_claims"])
    ].head(15)
)

print("\n========== SERIAL FRAUD INVESTIGATION COMPLETE ==========")

print("\n========== 10. PARTNER FRAUD INVESTIGATION ==========")

# Load partner information
partners = pd.read_csv("data/partners.csv")

# Start with one record per claim
partner_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

# Exclude claims without known labels
partner_audit = partner_audit.dropna(
    subset=["is_fraud"]
)

# Calculate partner-level statistics
partner_summary = partner_audit.groupby("partner_id").agg(
    total_claims=("claim_id", "nunique"),
    fraud_cases=("is_fraud", "sum")
)

partner_summary["fraud_rate_percent"] = (
    partner_summary["fraud_cases"] /
    partner_summary["total_claims"] * 100
)

# Consider partner information
partner_summary = partner_summary.merge(
    partners,
    on="partner_id",
    how="left"
)

# Show partners with at least 20 labelled claims
reliable_volume = partner_summary[
    partner_summary["total_claims"] >= 20
]

print("\nPartners with highest fraud rates (minimum 20 claims):")

print(
    reliable_volume.sort_values(
        "fraud_rate_percent",
        ascending=False
    ).head(15)[
        ["partner_id", "total_claims", "fraud_cases",
         "fraud_rate_percent", "city", "partner_type"]
    ]
)

print("\nPartners with the highest number of fraud cases:")

print(
    partner_summary.sort_values(
        "fraud_cases",
        ascending=False
    ).head(15)[
        ["partner_id", "total_claims", "fraud_cases",
         "fraud_rate_percent", "city", "partner_type"]
    ]
)

print("\nFraud summary by partner type:")

print(
    partner_audit.merge(
        partners[["partner_id", "partner_type"]],
        on="partner_id",
        how="left"
    ).groupby("partner_type").agg(
        total_claims=("claim_id", "count"),
        fraud_cases=("is_fraud", "sum")
    ).assign(
        fraud_rate_percent=lambda x:
        x["fraud_cases"] / x["total_claims"] * 100
    )
)

print("\n========== PARTNER INVESTIGATION COMPLETE ==========")

print("\n========== FULL PARTNER RESULTS ==========")

print("\nHighest fraud rates (minimum 20 claims):")

print(
    reliable_volume.sort_values(
        "fraud_rate_percent",
        ascending=False
    ).head(15)[
        ["partner_id", "total_claims", "fraud_cases",
         "fraud_rate_percent", "city", "partner_type"]
    ].to_string(index=False)
)

print("\nHighest fraud case counts:")

print(
    partner_summary.sort_values(
        "fraud_cases",
        ascending=False
    ).head(15)[
        ["partner_id", "total_claims", "fraud_cases",
         "fraud_rate_percent", "city", "partner_type"]
    ].to_string(index=False)
)

print("\n========== FULL RESULTS COMPLETE ==========")

print("\n========== 11. PARTNER ONBOARDING INVESTIGATION ==========")

# Remove duplicate submissions
onboarding_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

# Keep only claims with known labels
onboarding_audit = onboarding_audit.dropna(
    subset=["is_fraud"]
)

# Convert dates into proper date format
onboarding_audit["submitted_at"] = pd.to_datetime(
    onboarding_audit["submitted_at"]
)

partners["onboarded_date"] = pd.to_datetime(
    partners["onboarded_date"]
)

# Attach partner onboarding information
onboarding_audit = onboarding_audit.merge(
    partners[["partner_id", "onboarded_date", "partner_type"]],
    on="partner_id",
    how="left"
)

# Calculate how many days the partner had been onboarded
onboarding_audit["partner_age_days"] = (
    onboarding_audit["submitted_at"] -
    onboarding_audit["onboarded_date"]
).dt.days

print("\nPartner onboarding date range:")
print("Earliest:", partners["onboarded_date"].min())
print("Latest:", partners["onboarded_date"].max())

print("\nPartner age statistics (days):")
print(onboarding_audit["partner_age_days"].describe())

# Divide partners into onboarding-age groups
onboarding_audit["partner_age_group"] = pd.cut(
    onboarding_audit["partner_age_days"],
    bins=[-1, 90, 180, 365, float("inf")],
    labels=["0-90 days", "91-180 days",
            "181-365 days", "Over 365 days"]
)

# Compare fraud rates across groups
age_summary = onboarding_audit.groupby(
    "partner_age_group",
    observed=False
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

age_summary["fraud_rate_percent"] = (
    age_summary["fraud_cases"] /
    age_summary["total_claims"] * 100
)

print("\nFraud rates by partner onboarding age:")
print(age_summary.to_string())

# Check for invalid negative partner ages
print("\nClaims submitted before partner onboarding:")
print(
    (onboarding_audit["partner_age_days"] < 0).sum()
)

print("\n========== ONBOARDING INVESTIGATION COMPLETE ==========")

print("\n========== 12. MAY 2026 POLICY CHANGE INVESTIGATION ==========")

policy_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

policy_audit = policy_audit.dropna(
    subset=["is_fraud"]
)

policy_audit["submitted_at"] = pd.to_datetime(
    policy_audit["submitted_at"]
)

# Separate claims before and after May 1, 2026
policy_audit["policy_period"] = np.where(
    policy_audit["submitted_at"] < "2026-05-01",
    "Before policy change",
    "After policy change"
)

# Identify claims below the ₹2,000 threshold
policy_audit["amount_group"] = np.where(
    policy_audit["claim_amount_inr"] < 2000,
    "Below ₹2,000",
    "₹2,000 or above"
)

# Summarise fraud by policy period
print("\nFraud rates before and after policy change:")

period_summary = policy_audit.groupby(
    "policy_period"
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

period_summary["fraud_rate_percent"] = (
    period_summary["fraud_cases"] /
    period_summary["total_claims"] * 100
)

print(period_summary.to_string())

# Examine amount groups across both periods
print("\nFraud rates by policy period and claim amount:")

amount_summary = policy_audit.groupby(
    ["policy_period", "amount_group"]
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

amount_summary["fraud_rate_percent"] = (
    amount_summary["fraud_cases"] /
    amount_summary["total_claims"] * 100
)

print(amount_summary.to_string())

# Check inspection patterns
print("\nInspection patterns before and after policy change:")

inspection_summary = policy_audit.groupby(
    ["policy_period", "amount_group", "partner_inspected"]
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

print(inspection_summary.to_string())

print("\n========== POLICY INVESTIGATION COMPLETE ==========")


print("\n========== 13. MONTHLY FRAUD TREND INVESTIGATION ==========")

monthly_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

monthly_audit = monthly_audit.dropna(
    subset=["is_fraud"]
)

monthly_audit["submitted_at"] = pd.to_datetime(
    monthly_audit["submitted_at"]
)

monthly_audit["month"] = (
    monthly_audit["submitted_at"].dt.to_period("M")
)

monthly_summary = monthly_audit.groupby(
    "month"
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

monthly_summary["fraud_rate_percent"] = (
    monthly_summary["fraud_cases"] /
    monthly_summary["total_claims"] * 100
)

print("\nMonthly fraud rates:")

print(monthly_summary.to_string())

print("\n========== MONTHLY TREND INVESTIGATION COMPLETE ==========")



print("\n========== 14. TRAINING VS TEST DATA COMPARISON ==========")

train_compare = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

test_compare = test_df.copy()

numeric_columns = [
    "days_since_purchase",
    "claim_amount_inr",
    "customer_prior_claims"
]

print("\nNUMERIC FEATURE COMPARISON:")

for column in numeric_columns:
    print(f"\n{column}")

    comparison = pd.DataFrame({
        "Train": train_compare[column].describe(),
        "Test": test_compare[column].describe()
    })

    print(comparison.to_string())

categorical_columns = [
    "photo_attached",
    "partner_inspected",
    "source"
]

print("\nCATEGORICAL FEATURE COMPARISON:")

for column in categorical_columns:
    print(f"\n{column}")

    print("\nTRAIN DISTRIBUTION (%):")
    print(
        train_compare[column]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
        .to_string()
    )

    print("\nTEST DISTRIBUTION (%):")
    print(
        test_compare[column]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
        .to_string()
    )

print("\nMISSING INSPECTOR NOTES:")

print(
    "Train missing:",
    train_compare["inspector_note"].isna().sum(),
    "out of",
    len(train_compare)
)

print(
    "Test missing:",
    test_compare["inspector_note"].isna().sum(),
    "out of",
    len(test_compare)
)

print("\n========== TRAIN VS TEST COMPARISON COMPLETE ==========")


print("\n========== 15. TEST DATA POLICY EXPOSURE INVESTIGATION ==========")

test_policy = test_df.copy()

# Categorise claims based on the ₹2,000 policy threshold
test_policy["amount_group"] = np.where(
    test_policy["claim_amount_inr"] < 2000,
    "Below ₹2,000",
    "₹2,000 or above"
)

print("\nClaim distribution by amount:")

print(
    test_policy["amount_group"]
    .value_counts()
    .to_string()
)

print("\nClaim distribution by inspection status:")

print(
    test_policy["partner_inspected"]
    .value_counts()
    .to_string()
)

print("\nAmount group vs inspection status:")

exposure = pd.crosstab(
    test_policy["amount_group"],
    test_policy["partner_inspected"],
    margins=True
)

print(exposure.to_string())

print("\nPercentage of claims by amount and inspection status:")

exposure_percent = pd.crosstab(
    test_policy["amount_group"],
    test_policy["partner_inspected"],
    normalize="index"
) * 100

print(exposure_percent.round(2).to_string())

print("\n========== TEST POLICY EXPOSURE COMPLETE ==========")


print("\n========== 16. TEST DATA PARTNER INVESTIGATION ==========")

# Load partner information
partners = pd.read_csv(DATA_PATH + "partners.csv")

# Count claims submitted by each partner
partner_test_summary = test_df.groupby(
    "partner_id"
).agg(
    total_claims=("claim_id", "count"),
    average_claim_amount=("claim_amount_inr", "mean")
).reset_index()

# Attach partner information
partner_test_summary = partner_test_summary.merge(
    partners,
    on="partner_id",
    how="left"
)

# Calculate partner tenure at the time of the test claims
test_with_partner = test_df.merge(
    partners[["partner_id", "onboarded_date"]],
    on="partner_id",
    how="left"
)

test_with_partner["submitted_at"] = pd.to_datetime(
    test_with_partner["submitted_at"]
)

test_with_partner["onboarded_date"] = pd.to_datetime(
    test_with_partner["onboarded_date"]
)

test_with_partner["partner_age_days"] = (
    test_with_partner["submitted_at"] -
    test_with_partner["onboarded_date"]
).dt.days

partner_test_summary["claim_share_percent"] = (
    partner_test_summary["total_claims"] /
    len(test_df) * 100
)

print("\nTotal unique partners in test data:")
print(test_df["partner_id"].nunique())

print("\nTotal test claims:")
print(len(test_df))

print("\nTop 15 partners by claim volume:")

print(
    partner_test_summary
    .sort_values("total_claims", ascending=False)
    .head(15)
    .to_string(index=False)
)

print("\nPartner type distribution:")

print(
    partner_test_summary.groupby("partner_type").agg(
        unique_partners=("partner_id", "nunique"),
        total_claims=("total_claims", "sum")
    ).to_string()
)

print("\nPartner onboarding age distribution:")

print(
    test_with_partner["partner_age_days"]
    .describe()
    .to_string()
)

print("\nNew partners onboarded within the last 365 days:")

print(
    (
        test_with_partner["partner_age_days"] <= 365
    ).sum()
)

print("\n========== TEST PARTNER INVESTIGATION COMPLETE ==========")


print("\n========== 17. HISTORICAL PARTNER INFORMATION CHECK ==========")

# Prepare historical training records
partner_history = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).dropna(
    subset=["is_fraud"]
).copy()

# Calculate historical claims and fraud cases for each partner
partner_history_summary = partner_history.groupby(
    "partner_id"
).agg(
    historical_claims=("claim_id", "count"),
    historical_fraud_cases=("is_fraud", "sum")
).reset_index()

partner_history_summary["historical_fraud_rate"] = (
    partner_history_summary["historical_fraud_cases"] /
    partner_history_summary["historical_claims"]
)

# Attach historical information to test claims
test_partner_history = test_df[
    ["claim_id", "partner_id"]
].merge(
    partner_history_summary,
    on="partner_id",
    how="left"
)

# Identify partners with and without historical records
test_partner_history["has_history"] = (
    test_partner_history["historical_claims"].notna()
)

print("\nTest claims with historical partner information:")

print(
    test_partner_history["has_history"]
    .value_counts()
    .to_string()
)

print("\nPercentage of test claims with historical information:")

print(
    (
        test_partner_history["has_history"]
        .mean() * 100
    )
)

print("\nUnique test partners with historical information:")

print(
    test_partner_history.loc[
        test_partner_history["has_history"],
        "partner_id"
    ].nunique()
)

print("\nUnique test partners without historical information:")

print(
    test_partner_history.loc[
        ~test_partner_history["has_history"],
        "partner_id"
    ].nunique()
)

print("\nHistorical partner fraud-rate summary:")

print(
    partner_history_summary["historical_fraud_rate"]
    .describe()
    .to_string()
)

print("\n========== HISTORICAL PARTNER CHECK COMPLETE ==========")


print("\n========== 18. PRODUCT-LEVEL FRAUD INVESTIGATION ==========")

# Prepare labelled historical claims
product_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).dropna(
    subset=["is_fraud"]
).copy()

# Load product information
products = pd.read_csv(DATA_PATH + "products.csv")

# Attach product details to claims
product_audit = product_audit.merge(
    products,
    on="sku",
    how="left"
)

print("\nFraud rates by product family:")

family_summary = product_audit.groupby(
    "family"
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

family_summary["fraud_rate_percent"] = (
    family_summary["fraud_cases"] /
    family_summary["total_claims"] * 100
)

print(
    family_summary
    .sort_values("fraud_rate_percent", ascending=False)
    .to_string()
)

print("\nFraud rates by SKU (minimum 30 claims):")

sku_summary = product_audit.groupby(
    "sku"
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

sku_summary["fraud_rate_percent"] = (
    sku_summary["fraud_cases"] /
    sku_summary["total_claims"] * 100
)

sku_summary = sku_summary[
    sku_summary["total_claims"] >= 30
]

print(
    sku_summary
    .sort_values("fraud_rate_percent", ascending=False)
    .to_string()
)

print("\n========== PRODUCT INVESTIGATION COMPLETE ==========")


print("\n========== 19. CLAIM AMOUNT FRAUD INVESTIGATION ==========")

amount_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).dropna(
    subset=["is_fraud"]
).copy()

# Divide claims into amount ranges
amount_audit["amount_band"] = pd.cut(
    amount_audit["claim_amount_inr"],
    bins=[0, 500, 1000, 2000, 5000, 10000, float("inf")],
    labels=[
        "₹0–500",
        "₹501–1,000",
        "₹1,001–2,000",
        "₹2,001–5,000",
        "₹5,001–10,000",
        "Above ₹10,000"
    ]
)

amount_summary = amount_audit.groupby(
    "amount_band",
    observed=False
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum"),
    average_claim_amount=("claim_amount_inr", "mean")
)

amount_summary["fraud_rate_percent"] = (
    amount_summary["fraud_cases"] /
    amount_summary["total_claims"] * 100
)

print("\nFraud rates by claim amount range:")

print(amount_summary.to_string())

print("\nFraud vs genuine average claim amount:")

print(
    amount_audit.groupby("is_fraud")[
        "claim_amount_inr"
    ].agg(["count", "mean", "median", "min", "max"]).to_string()
)

print("\n========== CLAIM AMOUNT INVESTIGATION COMPLETE ==========")


print("\n========== 20. CUSTOMER CLAIM HISTORY INVESTIGATION ==========")

customer_audit = df.drop_duplicates(
    subset="claim_id",
    keep="first"
).dropna(
    subset=["is_fraud"]
).copy()

customer_summary = customer_audit.groupby(
    "customer_prior_claims"
).agg(
    total_claims=("claim_id", "count"),
    fraud_cases=("is_fraud", "sum")
)

customer_summary["fraud_rate_percent"] = (
    customer_summary["fraud_cases"] /
    customer_summary["total_claims"] * 100
)

print("\nFraud rates by previous customer claims:")

print(customer_summary.to_string())

print("\nGenuine vs fraudulent customer claim history:")

print(
    customer_audit.groupby("is_fraud")[
        "customer_prior_claims"
    ].agg(["count", "mean", "median", "min", "max"]).to_string()
)

print("\n========== CUSTOMER HISTORY INVESTIGATION COMPLETE ==========")
