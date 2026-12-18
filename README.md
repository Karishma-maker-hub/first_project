# Airline Passenger Satisfaction — End-to-End ML & React App

An end-to-end machine learning project that explores **129,880** airline passenger survey records, compares four classification models with generalization checks, and serves the winning **XGBoost** classifier (`96.59%` test accuracy, `0.9956` ROC-AUC) through a **FastAPI** backend and an interactive **React (Vite)** web application.

## Project Structure

```text
Airline_website/
├── data/
│   └── airline_passenger_satisfaction.csv
├── notebooks/
│   └── ml_pipeline.py          # Steps 1–11 in Jupyter-style (# %%) cells
├── eda_charts/                 # Saved PNGs from EDA, evaluation, and feature importance
├── models/
│   ├── best_model.joblib       # Persisted XGBClassifier
│   ├── scaler.joblib           # StandardScaler fitted on training split only
│   ├── encoders.joblib         # LabelEncoders + OneHotEncoder bundle
│   ├── feature_columns.joblib  # Exact ordered list of 24 model features
│   └── model_metadata.json     # Model metrics & top feature importances
├── backend/
│   ├── main.py                 # FastAPI inference API (/health, /predict)
│   └── requirements.txt
├── frontend/                   # React + Vite interactive UI
├── requirements.txt            # All Python dependencies with pinned versions
└── README.md
```

## Setup & Installation (Windows)

### 1. Python Environment

A local virtual environment is already set up at `.venv/`. To recreate or install dependencies manually:

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (Optional — Artifacts Already Saved)

```powershell
.\.venv\Scripts\python.exe notebooks\ml_pipeline.py
```

### 3. Run the FastAPI Backend (Port 8000)

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Endpoints:
- `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- `POST http://localhost:8000/predict` → `{"prediction": "satisfied", "probability_satisfied": 0.9995}`

### 4. Run the React Frontend (Port 5173)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Then open `http://localhost:5173` in your browser.

---

## Model Comparison Results (80/20 Stratified Split, Test Set n = 25,976)

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1 Score | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | 0.9752 | **0.9659** | +0.0093 | **0.9757** | **0.9451** | **0.9601** | **0.9956** |
| Random Forest | 0.9756 | 0.9598 | +0.0158 | 0.9651 | 0.9414 | 0.9531 | 0.9936 |
| Decision Tree | 0.9642 | 0.9557 | +0.0086 | 0.9663 | 0.9304 | 0.9480 | 0.9875 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0036 | 0.8717 | 0.8414 | 0.8563 | 0.9295 |

All four models show a train-to-test accuracy gap below `1.6%`, confirming strong generalization without overfitting or underfitting. **XGBoost** wins across every test metric (`96.59%` accuracy, `0.9601` F1, `0.9956` ROC-AUC).

---

## Top Satisfaction Drivers (Step 11 Summary)

Across both the winning **XGBoost** model and **Random Forest**, digital boarding and cabin context dominate passenger satisfaction. **Online Boarding** is the single strongest driver (`0.2698` XGBoost importance, `0.1815` Random Forest importance), reflecting that a smooth pre-flight digital boarding experience strongly separates satisfied flyers from dissatisfied ones. **Cabin Class (`Class_Business`)** (`0.1605` XGBoost) and **Type of Travel** (`0.1165` XGBoost) follow closely, matching EDA findings where Business-class travelers (`69.44%` satisfied) and Business travelers (`58.37%` satisfied) report far higher satisfaction than Economy (`18.77%`) and Personal (`10.13%`) travelers. **In-flight Wifi Service** (`0.1351` XGBoost, `0.1553` Random Forest) is another major factor, capturing both strong positive ratings (`4–5`) and the distinct `0` ("Not Applicable") segment (`99.7%` satisfied). **Customer Type** (`0.0615` XGBoost, returning vs. first-time) and **In-flight Entertainment** (`0.0487` XGBoost, `0.0588` Random Forest) round out the top predictors, ahead of physical seat comfort, cleanliness, and flight delays.
