# Kestrel Home – Warranty Claim Fraud Detection

## Project Overview

This project develops a machine-learning-based fraud risk scoring system for warranty claims at Kestrel Home Appliances.

The solution analyses historical warranty claims, generates fraud risk scores for unlabelled claims, and provides a FastAPI service that returns a prediction along with review signals to support human investigation.

The model is intended to prioritise claims for manual review, not automatically reject claims.

## Technologies Used

- Python
- pandas and NumPy
- scikit-learn
- FastAPI and Pydantic
- Joblib
- pytest
- OBS Studio

## Project Structure

```text
Kestrel-Warranty-Fraud-Detection/
├── src/
│   ├── inspect_data.py
│   ├── audit_data.py
│   ├── prepare_data.py
│   └── api.py
├── models/
│   └── final_fraud_model.joblib
├── tests/
│   └── test_api.py
├── predictions.csv
├── api_test_results.txt
├── inspection_output.txt
├── Kestrel_Decision_Memo.docx
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The original dataset and supporting business files are not included in this public repository because they contain project data that must remain confidential. The data audit and model preparation scripts require the original data pack to run.

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/vidushimishra11d-cmyk/Kestrel-Warranty-Fraud-Detection.git
cd Kestrel-Warranty-Fraud-Detection
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the API

From the project root:

```bash
uvicorn src.api:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

The `/predict` endpoint accepts an individual warranty claim as JSON and returns:

- A fraud risk score
- Review signals
- A human-review recommendation

The API loads the saved machine-learning model and does not require the original dataset at runtime.

The request must include the claim details and the relevant product and partner information, such as product family, list price, warranty duration, partner city, partner type and partner age.

Serial history can also be supplied through `serial_previous_claim_count`. If unavailable, the API uses its default value of zero.

**Important:** Product and partner details are supplied by the API caller; they are not independently verified against the original private catalogues.

## Running Tests

```bash
pytest -v
```

Five automated test cases cover:

- API availability
- Successful claim prediction
- Rejection of negative claim amounts
- Validation of photo-attached values
- Validation of product price

## Model Evaluation

The recent-data Logistic Regression model achieved:

- ROC-AUC: 0.7161
- PR-AUC: 0.0865
- June validation sample: 713 claims, including 22 fraud cases
- Fraudulent claims ranked in the top 40: 3

The model's scores are ranking scores and should not be interpreted as calibrated fraud probabilities.

## Limitations

- Fraud cases are rare in the available labelled dataset.
- Training and test data differ in inspection records and data sources.
- The API's review signals are rule-based indicators, not explanations of the model's internal prediction.
- Product and partner details supplied to the API are not independently checked against the original catalogues.
- The model is not intended for automatic claim rejection.
- Human review and further monitoring are necessary before production deployment.

## AI Assistance

ChatGPT was used as a development assistant for troubleshooting, API debugging and understanding model evaluation. No paid API calls or external LLMs are required to run the application.
