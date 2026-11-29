# Probabilistic Grid Load Forecasting & Drift Detection Service

An end-to-end machine learning microservice for 24-hour ahead regional electricity demand forecasting with calibrated uncertainty intervals (**P10 / P50 / P90**), real-time anomaly detection, and automated data-drift monitoring.

### Key Highlights
* **Leakage-Free Feature Pipeline:** Deterministic cyclical calendar encodings, thermal response features (Heating/Cooling Degree Hours), and strictly backward-looking rolling/lag statistics verified via automated `pytest` leakage tests.
* **Probabilistic Modeling & Walk-Forward Validation:** Benchmarks LightGBM Quantile Regressors against a Seasonal Naive baseline across expanding-window `TimeSeriesSplit` folds using MAE, sMAPE, Pinball Loss, and 80% Prediction Interval Coverage Probability (PICP).
* **Production Serving & Observability:** Containerized FastAPI inference service providing quantile predictions, residual-based anomaly flags, SHAP feature attributions, and Evidently AI distribution drift reports.