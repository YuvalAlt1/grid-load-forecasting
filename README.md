# Probabilistic Grid Load Forecasting & Drift Detection Service

An end-to-end machine learning microservice for 24-hour ahead regional electricity demand forecasting with uncertainty intervals (**P10 / P50 / P90**), real-time anomaly detection, and automated data-drift monitoring.

## 🎯 Key Highlights

* **Leakage-Free Feature Pipeline:** Deterministic cyclical calendar encodings, thermal response features (Heating/Cooling Degree Hours), and strictly backward-looking rolling/lag statistics verified via automated `pytest` leakage tests.
* **Probabilistic Modeling & Walk-Forward Validation:** Benchmarks LightGBM Quantile Regressors against weekly and daily seasonal naive baselines across expanding-window `TimeSeriesSplit` folds using MAE, sMAPE, Pinball Loss, and 80% Prediction Interval Coverage Probability (PICP).
* **Production Serving & Observability:** Containerized FastAPI inference service providing quantile predictions, residual-based anomaly flags, SHAP feature attributions, and Evidently AI distribution drift reports.

---

## 🏗️ System Architecture

```mermaid
graph LR
    A["Historical Load + Weather<br/>(GEFCom2014 / Synthetic)"]
    B["Data Loader<br/>(data_loader.py)"]
    C["Feature Engineering<br/>(features.py)"]
    D["Walk-Forward Training<br/>(train.py)"]
    E["Quantile LightGBM Models<br/>+ Reference Features"]
    
    F["Incoming Hourly Batch"]
    G["Feature Pipeline"]
    H["Inference & Anomaly<br/>(predict.py)"]
    I["SHAP Explanations"]
    
    J["Drift Detection<br/>(monitor.py)"]
    K["Drift Report"]
    
    L["FastAPI Service<br/>(api.py)"]
    M["Uvicorn Server<br/>:8000"]
    
    A --> B --> C --> D --> E
    E --> H
    F --> G --> H
    H --> I
    E --> J
    F --> J
    J --> K
    E --> L
    H --> L
    K --> L
    L --> M
```

---

## 📊 Model Performance (Walk-Forward CV on GEFCom2014)

Tested on 360 days (Jan 6, 2011 – Jan 1, 2012) in 12 folds of 30 days, so every season is covered.

| Metric | Naive (same hour, 7 days before) | Naive (same hour, 1 day before) | LightGBM P50 |
|--------|------|------|------|
| MAE | 26.29 | 16.49 | **7.63** |
| MAPE (%) | 19.88 | 12.59 | **6.47** |

| Interval metric | Value |
|--------|------|
| Pinball loss (P10 / P50 / P90) | 2.09 / 3.81 / 1.84 |
| 80% interval coverage (PICP) | 0.75 |

**Key observations:**
- MAE is 71% lower than the weekly baseline and 54% lower than the daily baseline.
- The 80% intervals are slightly too narrow: they cover 75% of hours. Conformal calibration would be the next step.
- The median absolute percentage error is 3.8%. The mean is pulled up by Aug 27–28, 2011, when load fell far below normal levels.
- 24 input features; 61,152 training rows.

**Limitation: perfect weather forecast.** The temperature features use the *observed* temperature at the target hour, so these results assume a perfect weather forecast. Using only the current temperature instead, MAE rises to 14.07 (MAPE 10.95%). With real weather forecasts, expect results between the two.

The load files do not state a unit; `load_mw` is this project's naming.

---

## 📁 Repository Structure

```
grid-load-forecasting/
├── src/
│   ├── data_loader.py          # GEFCom2014 CSV parser + synthetic fallback
│   ├── features.py             # Leakage-free feature engineering
│   ├── train.py                # Walk-forward validation & model training
│   ├── predict.py              # Inference + anomaly detection + SHAP
│   ├── monitor.py              # Drift detection (Evidently + KS/PSI)
│   └── api.py                  # FastAPI microservice
├── tests/
│   ├── test_features.py        # Leakage verification
│   ├── test_api.py             # Endpoint tests
│   ├── test_data_and_baseline.py  # Parser and baseline tests
│   └── test_pipeline.py        # End-to-end pipeline tests
├── models/
│   ├── quantile_lgbm_bundle.joblib    # Trained models + feature schema
│   ├── reference_features.parquet     # Reference distribution for drift
│   └── metrics.json                   # Training metrics
├── data/
│   ├── gefcom2014_load.parquet       # Cached training data
│   └── GEFCom2014 Data/              # Raw CSV files (see Quick Start)
├── Dockerfile                   # Multi-stage containerization
├── .github/workflows/ci.yml     # GitHub Actions CI/CD
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## 🚀 Quick Start

### 1. **Install Dependencies**

```bash
pip install -r requirements.txt
```

### 2. **Add the Data and Train Models**

Download GEFCom2014 and extract it so that `data/GEFCom2014 Data/GEFCom2014-L_V2/Load/` exists.
Without it, training runs on synthetic data: `metrics.json` then says `"data_source": "synthetic"`, and those numbers should not be reported.

```bash
python -m src.train
```

This generates:
- `models/quantile_lgbm_bundle.joblib` (trained models)
- `models/reference_features.parquet` (reference distribution for drift monitoring)
- `models/metrics.json` (cross-validation performance report)

### 3. **Run Tests**

```bash
pytest tests/ -v
ruff check src/ tests/
```

### 4. **Start the FastAPI Service**

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Then access:
- **API Docs:** http://localhost:8000/docs
- **OpenAPI Schema:** http://localhost:8000/openapi.json

---

## 🐳 Docker Usage

### Build

```bash
docker build -t grid-load-forecasting:latest .
```

### Run

```bash
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  grid-load-forecasting:latest
```

---

## 📡 API Endpoints

### **GET /health**
Returns model metadata and service status.

```bash
curl -X GET http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "metadata": {
    "cv_metrics": {...},
    "num_training_rows": 17328,
    "num_features": 24
  }
}
```

---

### **POST /predict**
Generate P10/P50/P90 forecasts with optional anomaly detection and SHAP explanations.

Send at least 193 consecutive hourly records (168h of lag history, the current hour and the 24h horizon). Leave out `load_mw` for future hours and use the weather forecast for their temperatures. Each forecast's `timestamp` is the hour being forecast. Hours with an observed load are also checked for anomalies.

**Request** (shortened; the values are illustrative):
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "timestamp": "2025-01-15T12:00:00",
        "load_mw": 1250.5,
        "temp_c": 8.5,
        "temp_min_c": 5.2,
        "temp_max_c": 11.8
      },
      {
        "timestamp": "2025-01-15T13:00:00",
        "load_mw": 1280.0,
        "temp_c": 9.0,
        "temp_min_c": 5.7,
        "temp_max_c": 12.3
      }
      // ... at least 193 records in total
    ],
    "explain": true
  }'
```

**Response:**
```json
{
  "forecasts": [
    {
      "timestamp": "2025-01-15T12:00:00",
      "p10": 1150.2,
      "p50": 1240.5,
      "p90": 1330.8,
      "actual_load_mw": 1250.5,
      "is_anomaly": false,
      "anomaly_severity": 0.0,
      "top_shap_features": [
        ["hour_sin", 45.3],
        ["hdd_18", -32.1],
        ["load_lag_24h", 28.7]
      ]
    }
  ],
  "summary": {
    "num_forecasts": 1,
    "num_anomalies": 0
  }
}
```

---

### **POST /drift-check**
Detect distribution shift in feature batch against training reference.

**Request:**
```bash
curl -X POST http://localhost:8000/drift-check \
  -H "Content-Type: application/json" \
  -d '{
    "records": [...],
    "report_format": "json"
  }'
```

**Response:**
```json
{
  "drift_detected": false,
  "num_drifted_features": 0,
  "drifted_features": [],
  "summary": {
    "num_reference_rows": 1440,
    "num_current_rows": 24,
    "feature_statistics": {
      "hdd_18": {
        "ks_statistic": 0.08,
        "ks_pvalue": 0.42,
        "psi": 0.05,
        "is_drifted": false
      }
    }
  }
}
```

---

## 🔍 Design Decisions & Trade-offs

### **1. Quantile Regression over Gaussian Assumptions**
- **Why:** Electricity demand exhibits heteroscedastic uncertainty (wider intervals during high-variability periods).
- **Trade-off:** More complex hyperparameter tuning (3 separate models) vs. richer uncertainty estimates.

### **2. 24-Hour Ahead Horizon**
- **Why:** Standard operational planning window for grid operators; avoids very-short-term noise while keeping forecast horizon tractable.
- **Trade-off:** Longer horizon = more uncertainty, but better alignment with real-world use cases.

### **3. Leakage-Free Lags & Rolling Stats**
- **Why:** Prevents look-ahead bias during both training and inference.
- **Implementation:** All lag features (lag_0h to lag_168h) use strictly past load values; calendar features shift by +24h to match target horizon.
- **Verification:** Unit test corrupts future values and confirms early rows remain unaffected.

### **4. Walk-Forward Validation**
- **Why:** Time-series data violates i.i.d. assumptions; expanding-window (non-overlapping test folds) prevents leakage.
- **Result:** 12 folds of 30 days covering a full year, with a 24-hour gap so no training target falls inside a test fold.

### **5. SHAP for Model Interpretability**
- **Why:** Tree-model SHAP values provide local feature attributions for each prediction.
- **Trade-off:** ~50ms overhead per 24-hour batch (acceptable for async operations).

### **6. Evidently AI + KS/PSI for Drift**
- **Why:** Dual approach catches different drift patterns (distribution tests + binned stability).
- **Implementation:** Optional Evidently HTML reports; default statistical tests are lightweight.

---

## 🧪 Testing Strategy

### **Unit Tests**
- `test_features.py::test_no_future_load_leakage` — Verifies no future data leaks into past feature rows.
- `test_pipeline.py` — End-to-end data generation, feature engineering, non-crossing quantiles, anomaly detection.

### **Integration Tests**
- `test_api.py` — FastAPI endpoints, Pydantic validation, anomaly detection workflow.
- Tests covering happy paths, edge cases, and error handling.

### **Code Quality**
- `ruff check` — Linting, import sorting, type hints.
- All code passes strict linting rules (no broad exception catches, explicit types).

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **pandas** | ≥2.0.0, <2.2.0 | Data manipulation |
| **numpy** | ≥1.26.0 | Numerical operations |
| **scikit-learn** | ≥1.4.0 | TimeSeriesSplit, metrics |
| **lightgbm** | ≥4.3.0 | Quantile regression |
| **fastapi** | ≥0.110.0 | REST API framework |
| **uvicorn** | ≥0.29.0 | ASGI server |
| **pydantic** | ≥2.6.0 | Request validation |
| **shap** | ≥0.45.0 | Feature attribution |
| **evidently** | ≥0.4.20 | Drift detection & reports |
| **scipy** | (via dependencies) | KS test, PSI |
| **pytest** | ≥8.0.0 | Testing framework |
| **ruff** | ≥0.3.0 | Linting & formatting |

---

## 🛠️ Development Workflow

### 1. **Local Setup**
```bash
git clone <repo>
cd grid-load-forecasting
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
```

### 2. **Training & Evaluation**
```bash
python -m src.train
pytest tests/ -v
ruff check src/
```

### 3. **API Development**
```bash
python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
# Then test with curl or Swagger UI at http://localhost:8000/docs
```

### 4. **Docker Build & Push**
```bash
docker build -t my-registry/grid-load-forecasting:latest .
docker push my-registry/grid-load-forecasting:latest
```

---

## 🚨 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Model not found (500 error)** | Run `python -m src.train` to generate `models/quantile_lgbm_bundle.joblib` |
| **Drift detection hangs** | Evidently can be slow on large batches; skip HTML reports if performance critical |
| **Import errors** | Ensure all dependencies installed: `pip install -r requirements.txt` |
| **Tests skip (FileNotFoundError)** | A few pipeline tests need a trained model; the API tests train their own small one |

---

## 📄 License

MIT License — See LICENSE file for details.

---

## 🤝 Contributing

Pull requests welcome! Please:
1. Run `pytest tests/ -v` to ensure all tests pass.
2. Run `ruff check src/ tests/` to ensure code quality.
3. Add unit tests for new features.
4. Update this README if adding new endpoints or design decisions.

---

## 📧 Contact

For questions or feature requests, open an issue on GitHub or reach out to the development team.