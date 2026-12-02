# DiaLens — Explainable Diabetes Risk & Risk-Factor Analyzer

A portfolio-ready educational ML prototype with a simple Streamlit dashboard, a FastAPI prediction service, model comparison, SHAP explanations (when installed), what-if analysis, CSV evaluation, and PDF report export.

> **Medical safety:** DiaLens is not a medical device, diagnostic tool, or substitute for professional care. Its public-demo fallback uses synthetic data and is for demonstrating software functionality only. Do not interpret synthetic-demo scores as health information. The Pima dataset is historically limited and is not representative of every population.

## Features

- Professional multi-page Streamlit UI
- Robust CSV validation and target-column detection (`Outcome`, `outcome`, `target`, `class`, etc.)
- Converts target labels such as `"0"` / `"1"` to numeric safely; rejects ambiguous target labels
- Trains and compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting
- Stratified holdout evaluation, cross-validation summary, ROC-AUC, PR-AUC, sensitivity, specificity, precision, recall, F1, confusion matrix, ROC and precision-recall curves
- SHAP local explanations when available, with a permutation/feature-importance fallback
- Hypothetical what-if comparisons
- Input-quality warnings for Pima-style zero values
- PDF summary export
- FastAPI endpoints: `/health`, `/model-info`, `/predict`, `/explain`, `/what-if`
- Unit tests and Dockerfile

## Quick start on Windows

1. Extract the ZIP.
2. Open PowerShell in the extracted `dialens` folder.
3. Create a virtual environment and install packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Download the **Pima Indians Diabetes Database** CSV from:
   https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

   Save the CSV as `data/diabetes.csv`. The expected target column is usually `Outcome`.
   You can also try the included downloader:

```powershell
python download_dataset.py
```

If Kaggle blocks direct download, download the CSV manually from the Kaggle page and place it at `data/diabetes.csv`.

5. Launch the dashboard:

```powershell
streamlit run app/dashboard.py
```

The app trains models on first launch if no trained model exists. Model artifacts and metrics are saved under `models/`. You can retrain from the sidebar.

### Demo mode

If the real dataset is missing, the app can launch with a clearly labelled **synthetic demo dataset** so that you can explore the interface and workflows. Synthetic demo outputs and metrics are not medically meaningful. To train a meaningful educational model, add the actual Pima CSV and click **Train / refresh models**.

## Start the API (optional)

Open a second PowerShell window, activate the same virtual environment, then run:

```powershell
uvicorn api.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

Example prediction:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d "{\"Pregnancies\":1,\"Glucose\":120,\"BloodPressure\":72,\"SkinThickness\":25,\"Insulin\":80,\"BMI\":28.5,\"DiabetesPedigreeFunction\":0.45,\"Age\":35}"
```

API endpoints:
- `GET /health`
- `GET /model-info`
- `POST /predict`
- `POST /explain`
- `POST /what-if`

## Dataset troubleshooting

DiaLens accepts common target column names (`Outcome`, `outcome`, `target`, `class`, `diabetes`, `label`). It normalizes `"0"` and `"1"` strings safely. If the target is named differently, use the dashboard's dataset setup help or rename the target column to `Outcome`. It will **not** guess the meaning of arbitrary labels.

Expected Pima columns:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

Pima-style zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` may encode missing measurements in this dataset. DiaLens treats zero values in these fields as missing before imputation. Review this assumption if using a different dataset.

## Project structure

```text
dialens/
├── app/dashboard.py
├── app/pages/
├── api/main.py
├── ml/data.py
├── ml/train.py
├── ml/inference.py
├── tests/
├── data/
├── models/
├── reports/
├── download_dataset.py
├── requirements.txt
└── Dockerfile
```

## Responsible use

- Educational prototype only; not validated for clinical use.
- The model's probability is a model estimate, not a calibrated real-world disease probability unless calibration is separately validated.
- SHAP explains model behavior, not causality.
- The what-if page is hypothetical, not medical advice.
- Avoid uploading personally identifiable health information.
