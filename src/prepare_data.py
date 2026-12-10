
# ==========================================
# STEP 1: IMPORT LIBRARIES AND LOAD DATA
# ==========================================

import pandas as pd
import numpy as np

# Location of our data files
DATA_PATH = "data/"

# Load the datasets
train_df = pd.read_csv(DATA_PATH + "train.csv")
test_df = pd.read_csv(DATA_PATH + "test_unlabelled.csv")
products_df = pd.read_csv(DATA_PATH + "products.csv")
partners_df = pd.read_csv(DATA_PATH + "partners.csv")

# Check whether the files loaded correctly
print("\n========== DATASETS LOADED SUCCESSFULLY ==========")

print("\nTraining data:", train_df.shape)
print("Test data:", test_df.shape)
print("Products data:", products_df.shape)
print("Partners data:", partners_df.shape)

print("\n========== STEP 1 COMPLETE ==========")


# ==========================================
# STEP 2: REMOVE DUPLICATE CLAIMS
# ==========================================

print("\n========== STEP 2: DUPLICATE REMOVAL ==========")

# Count rows before removing duplicates
before_deduplication = len(train_df)

# Keep only the first occurrence of each claim ID
train_df = train_df.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

# Count rows after removing duplicates
after_deduplication = len(train_df)

# Calculate how many rows were removed
duplicates_removed = before_deduplication - after_deduplication

print("Rows before cleaning:", before_deduplication)
print("Rows after cleaning:", after_deduplication)
print("Duplicate rows removed:", duplicates_removed)

print("\nUnique claim IDs:", train_df["claim_id"].nunique())

print("\n========== STEP 2 COMPLETE ==========")


# ==========================================
# STEP 3: REMOVE CLAIMS WITH UNKNOWN LABELS
# ==========================================

print("\n========== STEP 3: MISSING LABEL HANDLING ==========")

# Count missing fraud labels
missing_labels = train_df["is_fraud"].isna().sum()

print("Claims with missing fraud labels:", missing_labels)

# Remove claims whose fraud outcome is unknown
train_df = train_df.dropna(
    subset=["is_fraud"]
).copy()

# Convert fraud labels to integers (0 and 1)
train_df["is_fraud"] = train_df["is_fraud"].astype(int)

print("Training rows after removing missing labels:", len(train_df))

print("\nFraud label distribution:")
print(train_df["is_fraud"].value_counts())

print("\nUnique fraud labels:", sorted(train_df["is_fraud"].unique()))

print("\n========== STEP 3 COMPLETE ==========")


# ==========================================
# STEP 4: DATE CONVERSION
# ==========================================

print("\n========== STEP 4: DATE CONVERSION ==========")

# Convert claim submission dates into datetime format
train_df["submitted_at"] = pd.to_datetime(
    train_df["submitted_at"]
)

test_df["submitted_at"] = pd.to_datetime(
    test_df["submitted_at"]
)

# Convert partner onboarding dates
partners_df["onboarded_date"] = pd.to_datetime(
    partners_df["onboarded_date"]
)

# Display the date ranges
print("\nTraining claim date range:")
print("Earliest:", train_df["submitted_at"].min())
print("Latest:", train_df["submitted_at"].max())

print("\nTest claim date range:")
print("Earliest:", test_df["submitted_at"].min())
print("Latest:", test_df["submitted_at"].max())

print("\nPartner onboarding date range:")
print("Earliest:", partners_df["onboarded_date"].min())
print("Latest:", partners_df["onboarded_date"].max())

print("\n========== STEP 4 COMPLETE ==========")


# ==========================================
# STEP 5: CREATE DATE-BASED FEATURES
# ==========================================

print("\n========== STEP 5: DATE FEATURES ==========")

def create_date_features(data):

    # Extract month
    data["claim_month"] = data["submitted_at"].dt.month

    # Extract year
    data["claim_year"] = data["submitted_at"].dt.year

    # Extract day of month
    data["claim_day"] = data["submitted_at"].dt.day

    # Extract day of week (Monday = 0, Sunday = 6)
    data["claim_weekday"] = data["submitted_at"].dt.day_of_week

    # Identify claims submitted after the May 1, 2026 policy change
    policy_change_date = pd.Timestamp("2026-05-01")

    data["is_after_policy_change"] = (
        data["submitted_at"] >= policy_change_date
    ).astype(int)

    return data


# Apply the function to training and test data
train_df = create_date_features(train_df)
test_df = create_date_features(test_df)


# Display a few examples
print("\nSample date features:")

print(
    train_df[
        [
            "submitted_at",
            "claim_month",
            "claim_year",
            "claim_day",
            "claim_weekday",
            "is_after_policy_change"
        ]
    ].head().to_string(index=False)
)

print("\nClaims after policy change:")

print("Training:", train_df["is_after_policy_change"].sum())
print("Test:", test_df["is_after_policy_change"].sum())

print("\n========== STEP 5 COMPLETE ==========")


# ==========================================
# STEP 6: MERGE PARTNER INFORMATION
# ==========================================

print("\n========== STEP 6: PARTNER INFORMATION ==========")

# Merge partner details into training claims
train_df = train_df.merge(
    partners_df,
    on="partner_id",
    how="left"
)

# Merge partner details into test claims
test_df = test_df.merge(
    partners_df,
    on="partner_id",
    how="left"
)

# Calculate partner age when each claim was submitted
train_df["partner_age_days"] = (
    train_df["submitted_at"] - train_df["onboarded_date"]
).dt.days

test_df["partner_age_days"] = (
    test_df["submitted_at"] - test_df["onboarded_date"]
).dt.days

# Display the merged information
print("\nSample training claims with partner details:")

print(
    train_df[
        [
            "claim_id",
            "partner_id",
            "city",
            "partner_type",
            "partner_age_days"
        ]
    ].head().to_string(index=False)
)

# Check whether any partner information is missing
print("\nMissing partner information:")

print("Training:", train_df["city"].isna().sum())
print("Test:", test_df["city"].isna().sum())

print("\nPartner age statistics in training data:")
print(train_df["partner_age_days"].describe())

print("\n========== STEP 6 COMPLETE ==========")


# ==========================================
# STEP 7: MERGE PRODUCT INFORMATION
# ==========================================

print("\n========== STEP 7: PRODUCT INFORMATION ==========")

# Merge product details into training claims
train_df = train_df.merge(
    products_df,
    on="sku",
    how="left"
)

# Merge product details into test claims
test_df = test_df.merge(
    products_df,
    on="sku",
    how="left"
)

# Display sample claims with product information
print("\nSample training claims with product details:")

print(
    train_df[
        [
            "claim_id",
            "sku",
            "family",
            "list_price_inr",
            "warranty_months"
        ]
    ].head().to_string(index=False)
)

# Check for missing product information
print("\nMissing product information:")

print("Training:", train_df["family"].isna().sum())
print("Test:", test_df["family"].isna().sum())

print("\nProduct family distribution in training data:")

print(train_df["family"].value_counts())

print("\n========== STEP 7 COMPLETE ==========")


# ==========================================
# STEP 8: CREATE CLAIM-RELATED FEATURES
# ==========================================

print("\n========== STEP 8: CLAIM FEATURES ==========")

def create_claim_features(data):

    # Compare claim amount with original product price
    data["claim_price_ratio"] = (
        data["claim_amount_inr"] / data["list_price_inr"]
    )

    # Flag claims above Rs. 10,000
    data["high_value_claim"] = (
        data["claim_amount_inr"] > 10000
    ).astype(int)

    # Check whether the claim was submitted within warranty
    data["within_warranty"] = (
        data["days_since_purchase"] <=
        data["warranty_months"] * 30
    ).astype(int)

    return data


# Apply features to both datasets
train_df = create_claim_features(train_df)
test_df = create_claim_features(test_df)


# Display sample results
print("\nSample claim-related features:")

print(
    train_df[
        [
            "claim_amount_inr",
            "list_price_inr",
            "claim_price_ratio",
            "high_value_claim",
            "days_since_purchase",
            "warranty_months",
            "within_warranty"
        ]
    ].head().to_string(index=False)
)

print("\nHigh-value claims:")
print("Training:", train_df["high_value_claim"].sum())
print("Test:", test_df["high_value_claim"].sum())

print("\nClaims within warranty:")
print("Training:", train_df["within_warranty"].sum())
print("Test:", test_df["within_warranty"].sum())

print("\n========== STEP 8 COMPLETE ==========")


# ==========================================
# STEP 9: CUSTOMER AND SERIAL FEATURES
# ==========================================

print("\n========== STEP 9: CUSTOMER AND SERIAL FEATURES ==========")

# A. Customer claim history

train_df["multiple_prior_claims"] = (
    train_df["customer_prior_claims"] >= 2
).astype(int)

test_df["multiple_prior_claims"] = (
    test_df["customer_prior_claims"] >= 2
).astype(int)


# B. Standardise product serial numbers

def clean_serial(data):

    return (
        data["product_serial"]
        .astype(str)
        .str.upper()
        .str.strip()
        .str.replace("-", "", regex=False)
        .str.replace(" ", "", regex=False)
    )


train_df["clean_serial"] = clean_serial(train_df)
test_df["clean_serial"] = clean_serial(test_df)


# Count historical claims for each serial number
serial_history = train_df["clean_serial"].value_counts()


# Apply historical serial counts to training and test data
train_df["serial_previous_claim_count"] = (
    train_df["clean_serial"].map(serial_history)
)

test_df["serial_previous_claim_count"] = (
    test_df["clean_serial"].map(serial_history)
)

# Identify serial numbers appearing more than once historically
train_df["repeated_serial"] = (
    train_df["serial_previous_claim_count"] > 1
).astype(int)

test_df["repeated_serial"] = (
    test_df["serial_previous_claim_count"] > 1
).astype(int)


# Display results
print("\nCustomers with at least 2 previous claims:")
print("Training:", train_df["multiple_prior_claims"].sum())
print("Test:", test_df["multiple_prior_claims"].sum())

print("\nClaims with historically repeated serial numbers:")
print("Training:", train_df["repeated_serial"].sum())
print("Test:", test_df["repeated_serial"].sum())

print("\nSample serial features:")

print(
    train_df[
        [
            "product_serial",
            "clean_serial",
            "serial_previous_claim_count",
            "repeated_serial"
        ]
    ].head().to_string(index=False)
)

print("\n========== STEP 9 COMPLETE ==========")


# ==========================================
# STEP 10: FINAL DATA QUALITY CHECK
# ==========================================

print("\n========== STEP 10: FINAL DATA QUALITY CHECK ==========")

print("\nFinal dataset shapes:")
print("Training:", train_df.shape)
print("Test:", test_df.shape)

# Check for missing values
print("\nMissing values in training data:")
print(train_df.isnull().sum().to_string())

print("\nMissing values in test data:")
print(test_df.isnull().sum().to_string())

# Check claim ID uniqueness
print("\nUnique claim IDs:")
print("Training:", train_df["claim_id"].nunique())
print("Test:", test_df["claim_id"].nunique())

# Check fraud label distribution
print("\nTraining fraud label distribution:")
print(train_df["is_fraud"].value_counts().to_string())

# List newly created features
new_features = [
    "claim_month",
    "claim_year",
    "claim_day",
    "claim_weekday",
    "is_after_policy_change",
    "partner_age_days",
    "claim_price_ratio",
    "high_value_claim",
    "within_warranty",
    "multiple_prior_claims",
    "serial_previous_claim_count",
    "repeated_serial"
]

print("\nCreated features:")
for feature in new_features:
    print(feature, ":", feature in train_df.columns)

print("\n========== STEP 10 COMPLETE ==========")


# ==========================================
# STEP 11: HANDLE MISSING SERIAL HISTORY
# ==========================================

print("\n========== STEP 11: SERIAL HISTORY CLEANING ==========")

# Count missing values before cleaning
missing_before = test_df["serial_previous_claim_count"].isna().sum()

print("Missing serial history before cleaning:", missing_before)

# Replace missing historical counts with zero
train_df["serial_previous_claim_count"] = (
    train_df["serial_previous_claim_count"].fillna(0)
)

test_df["serial_previous_claim_count"] = (
    test_df["serial_previous_claim_count"].fillna(0)
)

# Verify the result
print(
    "\nMissing serial history after cleaning:",
    test_df["serial_previous_claim_count"].isna().sum()
)

print(
    "Test claims with no historical serial match:",
    (test_df["serial_previous_claim_count"] == 0).sum()
)

print("\n========== STEP 11 COMPLETE ==========")


# ==========================================
# STEP 12: CREATE TIME-AWARE SERIAL HISTORY
# ==========================================

print("\n========== STEP 12: TIME-AWARE SERIAL HISTORY ==========")

# Sort training claims by submission date
train_sorted = train_df.sort_values(
    "submitted_at"
).copy()

# Count how many times each serial appeared BEFORE the current claim
train_sorted["serial_previous_claim_count"] = (
    train_sorted.groupby("clean_serial").cumcount()
)

# Transfer the corrected counts back to the training dataset
train_df["serial_previous_claim_count"] = (
    train_sorted["serial_previous_claim_count"]
)

# Recalculate repeated serial indicator
train_df["repeated_serial"] = (
    train_df["serial_previous_claim_count"] > 0
).astype(int)


# For test claims, all training claims occurred before the test period.
# Therefore, we can use the complete labelled training serial history.

serial_history = train_df["clean_serial"].value_counts()

test_df["serial_previous_claim_count"] = (
    test_df["clean_serial"].map(serial_history).fillna(0)
)

test_df["repeated_serial"] = (
    test_df["serial_previous_claim_count"] > 0
).astype(int)


# Display verification
print("\nTraining serial history examples:")

print(
    train_sorted[
        [
            "submitted_at",
            "clean_serial",
            "serial_previous_claim_count"
        ]
    ].head(10).to_string(index=False)
)

print("\nClaims with previously seen serial numbers:")

print(
    "Training:",
    train_df["repeated_serial"].sum()
)

print(
    "Test:",
    test_df["repeated_serial"].sum()
)

print("\nMissing serial history values:")
print("Training:", train_df["serial_previous_claim_count"].isna().sum())
print("Test:", test_df["serial_previous_claim_count"].isna().sum())

print("\n========== STEP 12 COMPLETE ==========")


# ==========================================
# STEP 13: CHRONOLOGICAL TRAIN-VALIDATION SPLIT
# ==========================================

print("\n========== STEP 13: CHRONOLOGICAL SPLIT ==========")

# Define the validation starting date
validation_start = pd.Timestamp("2026-04-01")

# Training period: before April 2026
model_train_df = train_df[
    train_df["submitted_at"] < validation_start
].copy()

# Validation period: April to June 2026
validation_df = train_df[
    train_df["submitted_at"] >= validation_start
].copy()

# Sort both datasets by date
model_train_df = model_train_df.sort_values(
    "submitted_at"
)

validation_df = validation_df.sort_values(
    "submitted_at"
)

# Display dataset sizes
print("\nTraining period:")
print("Rows:", len(model_train_df))
print("Start:", model_train_df["submitted_at"].min())
print("End:", model_train_df["submitted_at"].max())

print("\nValidation period:")
print("Rows:", len(validation_df))
print("Start:", validation_df["submitted_at"].min())
print("End:", validation_df["submitted_at"].max())

# Display fraud distribution
print("\nFraud distribution in model training data:")
print(model_train_df["is_fraud"].value_counts())

print("\nFraud distribution in validation data:")
print(validation_df["is_fraud"].value_counts())

# Calculate fraud percentages
print("\nFraud percentage:")

print(
    "Training:",
    round(model_train_df["is_fraud"].mean() * 100, 2),
    "%"
)

print(
    "Validation:",
    round(validation_df["is_fraud"].mean() * 100, 2),
    "%"
)

print("\n========== STEP 13 COMPLETE ==========")


# ==========================================
# STEP 14: SELECT MODEL FEATURES
# ==========================================

print("\n========== STEP 14: MODEL FEATURE SELECTION ==========")

# Numerical features
numeric_features = [
    "days_since_purchase",
    "claim_amount_inr",
    "customer_prior_claims",
    "claim_month",
    "claim_year",
    "claim_weekday",
    "is_after_policy_change",
    "partner_age_days",
    "list_price_inr",
    "warranty_months",
    "claim_price_ratio",
    "high_value_claim",
    "multiple_prior_claims",
    "serial_previous_claim_count",
    "repeated_serial"
]

# Categorical features
categorical_features = [
    "photo_attached",
    "partner_inspected",
    "city",
    "partner_type",
    "family"
]

# Combine all selected features
feature_columns = numeric_features + categorical_features

# Create model input datasets
X_train = model_train_df[feature_columns].copy()
X_val = validation_df[feature_columns].copy()
X_test = test_df[feature_columns].copy()

# Separate target labels
y_train = model_train_df["is_fraud"].copy()
y_val = validation_df["is_fraud"].copy()

# Display results
print("\nNumber of numerical features:", len(numeric_features))
print("Number of categorical features:", len(categorical_features))
print("Total selected features:", len(feature_columns))

print("\nModel dataset shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("\nTarget dataset shapes:")
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)

# Check missing values in selected features
print("\nMissing values in model training features:")
print(X_train.isnull().sum().sum())

print("\nMissing values in validation features:")
print(X_val.isnull().sum().sum())

print("\nMissing values in test features:")
print(X_test.isnull().sum().sum())

print("\nSelected features:")
for feature in feature_columns:
    print("-", feature)

print("\n========== STEP 14 COMPLETE ==========")


# ==========================================
# STEP 15: ENCODE CATEGORICAL FEATURES
# ==========================================

print("\n========== STEP 15: CATEGORICAL ENCODING ==========")

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Create an encoder for categorical columns
categorical_encoder = OneHotEncoder(
    handle_unknown="ignore"
)

# Create a preprocessing system
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            categorical_encoder,
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numeric_features
        )
    ]
)

# Learn categories using ONLY the model training data
X_train_encoded = preprocessor.fit_transform(X_train)

# Apply the same transformations to validation and test data
X_val_encoded = preprocessor.transform(X_val)
X_test_encoded = preprocessor.transform(X_test)

# Display results
print("\nOriginal feature counts:")
print("Numerical:", len(numeric_features))
print("Categorical:", len(categorical_features))

print("\nEncoded dataset shapes:")
print("Training:", X_train_encoded.shape)
print("Validation:", X_val_encoded.shape)
print("Test:", X_test_encoded.shape)

print("\nEncoding method: One-Hot Encoding")
print("Unknown categories: Ignored safely")

print("\n========== STEP 15 COMPLETE ==========")


# ==========================================
# STEP 16: TRAIN FIRST FRAUD DETECTION MODEL
# ==========================================

print("\n========== STEP 16: MODEL TRAINING ==========")

from sklearn.ensemble import RandomForestClassifier

# Create the Random Forest model
fraud_model = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nModel configuration:")
print("Algorithm: Random Forest")
print("Number of trees:", 400)
print("Minimum samples per leaf:", 3)
print("Class balancing: Enabled")

print("\nTraining model...")

# Train using only the training dataset
fraud_model.fit(X_train_encoded, y_train)

print("\nModel training completed successfully!")

# Generate fraud probabilities for validation data
validation_scores = fraud_model.predict_proba(X_val_encoded)[:, 1]

print("\nValidation predictions generated.")
print("Number of validation predictions:", len(validation_scores))

print("\nFirst 10 predicted fraud probabilities:")
print(validation_scores[:10])

print("\n========== STEP 16 COMPLETE ==========")


# ==========================================
# STEP 17: EVALUATE MODEL PERFORMANCE
# ==========================================

print("\n========== STEP 17: MODEL EVALUATION ==========")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Convert probabilities into fraud/genuine predictions.
# For now, use 0.5 as the initial threshold.
validation_predictions = (
    validation_scores >= 0.5
).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(y_val, validation_predictions)

precision = precision_score(
    y_val, validation_predictions, zero_division=0
)

recall = recall_score(
    y_val, validation_predictions, zero_division=0
)

f1 = f1_score(
    y_val, validation_predictions, zero_division=0
)

roc_auc = roc_auc_score(
    y_val, validation_scores
)

pr_auc = average_precision_score(
    y_val, validation_scores
)

# Display metrics
print("\nMODEL PERFORMANCE:")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

# Confusion matrix
matrix = confusion_matrix(
    y_val, validation_predictions
)

print("\nCONFUSION MATRIX:")
print(matrix)

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        validation_predictions,
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)

print("\n========== STEP 17 COMPLETE ==========")


# ==========================================
# STEP 18: THRESHOLD AND SCORE INVESTIGATION
# ==========================================

print("\n========== STEP 18: SCORE INVESTIGATION ==========")

# Create a table containing actual labels and predicted scores
score_analysis = pd.DataFrame({
    "actual_fraud": y_val.to_numpy(),
    "fraud_score": validation_scores
})

# 1. Compare scores for genuine and fraudulent claims
print("\n1. SCORE DISTRIBUTION BY ACTUAL CLASS:")

for label, name in [(0, "GENUINE"), (1, "FRAUD")]:
    scores = score_analysis.loc[
        score_analysis["actual_fraud"] == label,
        "fraud_score"
    ]

    print(f"\n{name} claims:")
    print("Count:", len(scores))
    print("Average score:", round(scores.mean(), 4))
    print("Median score:", round(scores.median(), 4))
    print("Maximum score:", round(scores.max(), 4))
    print("75th percentile:", round(scores.quantile(0.75), 4))

# 2. Test multiple decision thresholds
print("\n\n2. THRESHOLD COMPARISON:")

thresholds = [
    0.01, 0.02, 0.03, 0.05,
    0.075, 0.10, 0.15, 0.20,
    0.30, 0.50
]

for threshold in thresholds:

    predictions = (
        validation_scores >= threshold
    ).astype(int)

    tp = ((predictions == 1) & (y_val.to_numpy() == 1)).sum()
    fp = ((predictions == 1) & (y_val.to_numpy() == 0)).sum()
    fn = ((predictions == 0) & (y_val.to_numpy() == 1)).sum()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.3f} | "
        f"Flagged: {predictions.sum():4d} | "
        f"TP: {tp:3d} | "
        f"FP: {fp:3d} | "
        f"Missed: {fn:3d} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )

# 3. Check whether reversing the scores improves ranking
reversed_auc = roc_auc_score(
    y_val, 1 - validation_scores
)

print("\n\n3. SCORE DIRECTION CHECK:")
print("Original ROC-AUC:", round(roc_auc, 4))
print("Reversed ROC-AUC:", round(reversed_auc, 4))

print("\n========== STEP 18 COMPLETE ==========")


# ==========================================
# STEP 19: INVESTIGATE MODEL BEHAVIOUR
# ==========================================

print("\n========== STEP 19: MODEL INVESTIGATION ==========")

# 1. Check class mapping
print("\n1. MODEL CLASS MAPPING:")
print("Model classes:", fraud_model.classes_)
print("Probability column for fraud (class 1):",
      list(fraud_model.classes_).index(1))

# 2. Compare training and validation performance
print("\n2. TRAINING VS VALIDATION PERFORMANCE:")

train_scores = fraud_model.predict_proba(X_train_encoded)[:, 1]

train_auc = roc_auc_score(y_train, train_scores)
validation_auc = roc_auc_score(y_val, validation_scores)

print("Training ROC-AUC:", round(train_auc, 4))
print("Validation ROC-AUC:", round(validation_auc, 4))

print("Training average fraud score:",
      round(train_scores.mean(), 4))

print("Validation average fraud score:",
      round(validation_scores.mean(), 4))

# 3. Examine the most important features
print("\n3. TOP 15 MOST IMPORTANT FEATURES:")

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": fraud_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print(importance_df.head(15).to_string(index=False))

# 4. Check whether the model has learned a useful signal
print("\n4. TRAINING AND VALIDATION CLASS DISTRIBUTION:")

print("\nTraining labels:")
print(y_train.value_counts())

print("\nValidation labels:")
print(y_val.value_counts())

print("\n========== STEP 19 COMPLETE ==========")


# ==========================================
# STEP 20: LOGISTIC REGRESSION MODEL
# ==========================================

print("\n========== STEP 20: LOGISTIC REGRESSION ==========")

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Create a new preprocessing system
logistic_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numeric_features
        )
    ]
)

# Create Logistic Regression model
logistic_model = Pipeline(
    steps=[
        ("preprocessing", logistic_preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        )
    ]
)

print("\nModel configuration:")
print("Algorithm: Logistic Regression")
print("Class balancing: Enabled")
print("Regularisation strength (C): 0.1")
print("Maximum iterations: 2000")

# Train the model
print("\nTraining Logistic Regression model...")

logistic_model.fit(X_train, y_train)

print("\nTraining completed successfully!")

# Generate probabilities
logistic_train_scores = logistic_model.predict_proba(X_train)[:, 1]
logistic_validation_scores = logistic_model.predict_proba(X_val)[:, 1]

# Evaluate ranking performance
logistic_train_auc = roc_auc_score(
    y_train, logistic_train_scores
)

logistic_validation_auc = roc_auc_score(
    y_val, logistic_validation_scores
)

logistic_validation_pr_auc = average_precision_score(
    y_val, logistic_validation_scores
)

print("\nLOGISTIC REGRESSION RESULTS:")
print("Training ROC-AUC:", round(logistic_train_auc, 4))
print("Validation ROC-AUC:", round(logistic_validation_auc, 4))
print("Validation PR-AUC:", round(logistic_validation_pr_auc, 4))

print("\nFirst 10 validation fraud probabilities:")
print(logistic_validation_scores[:10])

print("\n========== STEP 20 COMPLETE ==========")


# ==========================================
# STEP 21: LOGISTIC REGRESSION EVALUATION
# ==========================================

print("\n========== STEP 21: LOGISTIC REGRESSION EVALUATION ==========")

# Test different thresholds
thresholds = [
    0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50
]

print("\nTHRESHOLD COMPARISON:")

for threshold in thresholds:

    predictions = (
        logistic_validation_scores >= threshold
    ).astype(int)

    tp = (
        (predictions == 1) &
        (y_val.to_numpy() == 1)
    ).sum()

    fp = (
        (predictions == 1) &
        (y_val.to_numpy() == 0)
    ).sum()

    fn = (
        (predictions == 0) &
        (y_val.to_numpy() == 1)
    ).sum()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Flagged: {predictions.sum():4d} | "
        f"TP: {tp:3d} | "
        f"FP: {fp:3d} | "
        f"Missed: {fn:3d} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )

# Examine probability distributions
print("\nSCORE DISTRIBUTION:")

for label, name in [(0, "GENUINE"), (1, "FRAUD")]:

    scores = logistic_validation_scores[
        y_val.to_numpy() == label
    ]

    print(f"\n{name}:")
    print("Mean:", round(np.mean(scores), 4))
    print("Median:", round(np.median(scores), 4))
    print("Maximum:", round(np.max(scores), 4))

print("\n========== STEP 21 COMPLETE ==========")


# ==========================================
# STEP 22: INVESTIGATION CAPACITY EVALUATION
# ==========================================

print("\n========== STEP 22: INVESTIGATION CAPACITY ==========")

# Create a comparison dataset
capacity_df = pd.DataFrame({
    "submitted_at": validation_df["submitted_at"].to_numpy(),
    "actual_fraud": y_val.to_numpy(),
    "random_forest": validation_scores,
    "random_forest_reversed": 1 - validation_scores,
    "logistic_regression": logistic_validation_scores
})

# Extract validation month
capacity_df["month"] = (
    pd.to_datetime(capacity_df["submitted_at"])
    .dt.to_period("M")
)

models_to_compare = [
    "random_forest",
    "random_forest_reversed",
    "logistic_regression"
]

monthly_capacity = 40

for model_name in models_to_compare:

    print(f"\nMODEL: {model_name.upper()}")
    total_flagged = 0
    total_fraud_caught = 0
    total_genuine_flagged = 0

    for month in sorted(capacity_df["month"].unique()):

        month_df = capacity_df[
            capacity_df["month"] == month
        ].copy()

        # Select the 40 highest-scoring claims
        selected = month_df.nlargest(
            monthly_capacity,
            model_name
        )

        flagged = len(selected)

        fraud_caught = int(
            selected["actual_fraud"].sum()
        )

        genuine_flagged = (
            flagged - fraud_caught
        )

        total_flagged += flagged
        total_fraud_caught += fraud_caught
        total_genuine_flagged += genuine_flagged

        print(
            f"\nMonth: {month} | "
            f"Claims investigated: {flagged} | "
            f"Fraud caught: {fraud_caught} | "
            f"Genuine claims flagged: {genuine_flagged}"
        )

    print("\nTOTAL FOR VALIDATION PERIOD:")
    print("Claims investigated:", total_flagged)
    print("Fraud caught:", total_fraud_caught)
    print("Genuine claims flagged:", total_genuine_flagged)

    print(
        "Investigation precision:",
        round(total_fraud_caught / total_flagged, 4)
    )

# Random-selection benchmark
fraud_rate = capacity_df["actual_fraud"].mean()

expected_random_catches = (
    monthly_capacity *
    len(capacity_df["month"].unique()) *
    fraud_rate
)

print("\nRANDOM SELECTION BENCHMARK:")
print("Overall validation fraud rate:", round(fraud_rate, 4))
print(
    "Expected fraud caught by random selection:",
    round(expected_random_catches, 2)
)

print("\n========== STEP 22 COMPLETE ==========")


# ==========================================
# STEP 23: RECENT-DATA MODEL EXPERIMENT
# ==========================================

print("\n========== STEP 23: RECENT-DATA EXPERIMENT ==========")

# 1. Create a newer chronological split
june_start = pd.Timestamp("2026-06-01")

recent_train_df = train_df[
    train_df["submitted_at"] < june_start
].copy()

june_validation_df = train_df[
    train_df["submitted_at"] >= june_start
].copy()

# Sort chronologically
recent_train_df = recent_train_df.sort_values("submitted_at")
june_validation_df = june_validation_df.sort_values("submitted_at")

print("\nDataset sizes:")
print("New training dataset:", len(recent_train_df))
print("June validation dataset:", len(june_validation_df))

print("\nNew training fraud distribution:")
print(recent_train_df["is_fraud"].value_counts())

print("\nJune validation fraud distribution:")
print(june_validation_df["is_fraud"].value_counts())

# 2. Prepare features and labels
X_recent_train = recent_train_df[feature_columns]
y_recent_train = recent_train_df["is_fraud"]

X_june = june_validation_df[feature_columns]
y_june = june_validation_df["is_fraud"]

# 3. Create a fresh Logistic Regression pipeline
recent_logistic_model = Pipeline(
    steps=[
        ("preprocessing", logistic_preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        )
    ]
)

# 4. Train the new model
print("\nTraining using newer historical data...")

recent_logistic_model.fit(
    X_recent_train,
    y_recent_train
)

print("Recent-data model training completed!")

# 5. Generate June predictions
june_scores = recent_logistic_model.predict_proba(
    X_june
)[:, 1]

# 6. Evaluate ranking performance
june_auc = roc_auc_score(
    y_june, june_scores
)

june_pr_auc = average_precision_score(
    y_june, june_scores
)

print("\nJUNE MODEL PERFORMANCE:")
print("ROC-AUC:", round(june_auc, 4))
print("PR-AUC:", round(june_pr_auc, 4))

# 7. Select the 40 highest-scoring June claims
june_results = pd.DataFrame({
    "actual_fraud": y_june.to_numpy(),
    "fraud_score": june_scores
})

june_top_40 = june_results.nlargest(
    40, "fraud_score"
)

fraud_caught = int(june_top_40["actual_fraud"].sum())
genuine_flagged = 40 - fraud_caught

print("\nJUNE INVESTIGATION CAPACITY:")
print("Claims investigated:", len(june_top_40))
print("Fraud caught:", fraud_caught)
print("Genuine claims flagged:", genuine_flagged)
print(
    "Investigation precision:",
    round(fraud_caught / 40, 4)
)

print("\n========== STEP 23 COMPLETE ==========")


# ==========================================
# STEP 24: FAIR JUNE MODEL COMPARISON
# ==========================================

print("\n========== STEP 24: JUNE MODEL COMPARISON ==========")

# 1. Match the original model scores to June claims
rf_score_series = pd.Series(
    validation_scores,
    index=X_val.index
)

logistic_score_series = pd.Series(
    logistic_validation_scores,
    index=X_val.index
)

june_rf_scores = rf_score_series.reindex(
    june_validation_df.index
)

june_logistic_scores = logistic_score_series.reindex(
    june_validation_df.index
)

# 2. Create a common comparison dataset
june_comparison = pd.DataFrame({
    "actual_fraud": june_validation_df["is_fraud"],
    "claim_amount_inr": june_validation_df["claim_amount_inr"],
    "random_forest": june_rf_scores,
    "original_logistic": june_logistic_scores,
    "recent_logistic": june_scores
})

# 3. Check that all scores are available
print("\nMissing scores:")
print(june_comparison.isnull().sum())

# 4. Evaluate each model using the same 40-claim capacity
model_columns = [
    "random_forest",
    "original_logistic",
    "recent_logistic"
]

print("\nTOP 40 JUNE INVESTIGATION RESULTS:")

comparison_results = []

for model_name in model_columns:

    selected_claims = june_comparison.nlargest(
        40,
        model_name
    )

    fraud_caught = int(
        selected_claims["actual_fraud"].sum()
    )

    genuine_flagged = 40 - fraud_caught

    precision = fraud_caught / 40

    comparison_results.append({
        "model": model_name,
        "claims_investigated": 40,
        "fraud_caught": fraud_caught,
        "genuine_flagged": genuine_flagged,
        "precision_percent": round(precision * 100, 2)
    })

comparison_table = pd.DataFrame(comparison_results)

print(comparison_table.to_string(index=False))

print("\n========== STEP 24 COMPLETE ==========")


# ==========================================
# STEP 25: FINANCIAL IMPACT ANALYSIS
# ==========================================

print("\n========== STEP 25: FINANCIAL IMPACT ==========")

# Cost assumptions from the business brief
GOODWILL_COST = 380
CONTACT_COST = 260
MONTHLY_CAPACITY = 40

# Baseline: pay every fraudulent June claim
total_fraud_payout = june_comparison.loc[
    june_comparison["actual_fraud"] == 1,
    "claim_amount_inr"
].sum()

print(
    "\nTotal fraudulent claim value in June:",
    f"Rs. {total_fraud_payout:,.2f}"
)

financial_results = []

for model_name in model_columns:

    selected_claims = june_comparison.nlargest(
        MONTHLY_CAPACITY,
        model_name
    )

    # Fraudulent claims successfully selected for investigation
    caught_fraud = selected_claims[
        selected_claims["actual_fraud"] == 1
    ]

    # Genuine claims unnecessarily held
    genuine_flagged = selected_claims[
        selected_claims["actual_fraud"] == 0
    ]

    # Value of fraudulent payouts potentially prevented
    prevented_payout = caught_fraud[
        "claim_amount_inr"
    ].sum()

    # Cost of holding genuine claims
    goodwill_expense = len(genuine_flagged) * GOODWILL_COST

    # Contact cost for all investigated claims
    contact_expense = len(selected_claims) * CONTACT_COST

    # Net estimated savings compared with paying all fraud claims
    net_savings = (
        prevented_payout
        - goodwill_expense
        - contact_expense
    )

    financial_results.append({
        "model": model_name,
        "fraud_payout_prevented": round(prevented_payout, 2),
        "goodwill_cost": goodwill_expense,
        "contact_cost": contact_expense,
        "estimated_net_savings": round(net_savings, 2)
    })

financial_table = pd.DataFrame(financial_results)

print("\nFINANCIAL COMPARISON:")
print(financial_table.to_string(index=False))

print("\n========== STEP 25 COMPLETE ==========")


# ==========================================
# STEP 26: OPTIMAL INVESTIGATION CAPACITY
# ==========================================

print("\n========== STEP 26: OPTIMAL INVESTIGATION CAPACITY ==========")

# Use the recent-data Logistic Regression model
ranked_june = june_comparison.sort_values(
    "recent_logistic",
    ascending=False
).copy()

# Calculate cumulative financial impact
ranked_june["fraud_payout_prevented"] = (
    ranked_june["claim_amount_inr"]
    * ranked_june["actual_fraud"]
).cumsum()

ranked_june["genuine_flagged"] = (
    ranked_june["actual_fraud"] == 0
).cumsum()

ranked_june["claims_investigated"] = range(
    1, len(ranked_june) + 1
)

ranked_june["goodwill_cost"] = (
    ranked_june["genuine_flagged"] * GOODWILL_COST
)

ranked_june["contact_cost"] = (
    ranked_june["claims_investigated"] * CONTACT_COST
)

ranked_june["net_savings"] = (
    ranked_june["fraud_payout_prevented"]
    - ranked_june["goodwill_cost"]
    - ranked_june["contact_cost"]
)

# Examine investigation limits from 1 to 40
capacity_results = ranked_june.head(40)[[
    "claims_investigated",
    "actual_fraud",
    "fraud_payout_prevented",
    "goodwill_cost",
    "contact_cost",
    "net_savings"
]].copy()

print("\nFINANCIAL RESULTS FOR DIFFERENT INVESTIGATION LIMITS:")
print(capacity_results.to_string(index=False))

# Find the best investigation limit
best_index = capacity_results["net_savings"].idxmax()
best_result = capacity_results.loc[best_index]

print("\nBEST INVESTIGATION LIMIT:")
print("Claims investigated:", int(best_result["claims_investigated"]))
print("Fraud payout prevented: Rs.", round(best_result["fraud_payout_prevented"], 2))
print("Estimated net savings: Rs.", round(best_result["net_savings"], 2))

print("\n========== STEP 26 COMPLETE ==========")


# ==========================================
# STEP 27: FINAL MODEL TRAINING
# ==========================================

print("\n========== STEP 27: FINAL MODEL TRAINING ==========")

from joblib import dump

# 1. Prepare all labelled historical data
X_final = train_df[feature_columns].copy()
y_final = train_df["is_fraud"].copy()

print("\nFinal training dataset:", X_final.shape)
print("Genuine claims:", int((y_final == 0).sum()))
print("Fraudulent claims:", int((y_final == 1).sum()))

# 2. Create a fresh preprocessing pipeline
final_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numeric_features
        )
    ]
)

# 3. Build the final Logistic Regression pipeline
final_model = Pipeline(
    steps=[
        ("preprocessing", final_preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        )
    ]
)

# 4. Train using all labelled historical data
print("\nTraining final model...")

final_model.fit(X_final, y_final)

print("Final model training completed!")

# 5. Generate scores for the test dataset
final_test_scores = final_model.predict_proba(
    X_test
)[:, 1]

print("\nTest predictions generated:", len(final_test_scores))
print("Minimum score:", round(float(final_test_scores.min()), 4))
print("Maximum score:", round(float(final_test_scores.max()), 4))
print("Average score:", round(float(final_test_scores.mean()), 4))

# 6. Create the required submission file
predictions_df = pd.DataFrame({
    "claim_id": test_df["claim_id"].values,
    "score": final_test_scores
})

predictions_df.to_csv(
    "predictions.csv",
    index=False
)

# 7. Save the trained model
dump(
    final_model,
    "models/final_fraud_model.joblib"
)

print("\nSaved files:")
print("predictions.csv")
print("models/final_fraud_model.joblib")

print("\n========== STEP 27 COMPLETE ==========")


# ==========================================
# STEP 28: VERIFY SUBMISSION FILE
# ==========================================

print("\n========== STEP 28: SUBMISSION VERIFICATION ==========")

# Read the saved CSV file
saved_predictions = pd.read_csv("predictions.csv")

# Check dimensions
print("\nFile shape:", saved_predictions.shape)

# Check column names
print("Column names:", saved_predictions.columns.tolist())

# Check missing values
print("\nMissing values:")
print(saved_predictions.isnull().sum())

# Check duplicate claim IDs
print(
    "\nDuplicate claim IDs:",
    saved_predictions["claim_id"].duplicated().sum()
)

# Check score range
print("\nScore range:")
print("Minimum:", saved_predictions["score"].min())
print("Maximum:", saved_predictions["score"].max())

# Display first five predictions
print("\nFirst five predictions:")
print(saved_predictions.head().to_string(index=False))

# Final checks
assert len(saved_predictions) == len(test_df)
assert saved_predictions.columns.tolist() == ["claim_id", "score"]
assert saved_predictions["claim_id"].is_unique
assert saved_predictions["score"].notna().all()
assert saved_predictions["score"].between(0, 1).all()

print("\nALL SUBMISSION CHECKS PASSED!")

print("\n========== STEP 28 COMPLETE ==========")
