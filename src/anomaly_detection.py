# src/anomaly_detection.py
import joblib
import yaml
import numpy as np
import os

CONFIG_PATH = "configs/config.yaml"
config = yaml.safe_load(open(CONFIG_PATH))

def load_components():
    model = joblib.load(config["model_path"])
    scaler = joblib.load(config.get("scaler_path", "models/scaler.joblib"))
    threshold = joblib.load(config.get("threshold_path", "models/threshold.joblib"))
    return model, scaler, threshold

def detect_anomalies_from_df(df):
    """
    df: pandas DataFrame or numpy array of shape (n_samples, n_features)
    Returns list of 'Normal'/'Anomaly', and numeric anomaly scores.
    """
    model, scaler, threshold = load_components()

    # convert to numpy (avoid DataFrame feature-name warning)
    X = df.values if hasattr(df, "values") else np.asarray(df)
    X_scaled = scaler.transform(X)

    # get anomaly score: invert decision_function so higher = more anomalous
    scores = -model.decision_function(X_scaled)  # numpy array (n_samples,)

    labels = ["Anomaly" if s >= threshold else "Normal" for s in scores]
    return labels, scores.tolist()

# convenience wrapper used by monitor.py
def detect_anomalies(df):
    labels, _ = detect_anomalies_from_df(df)
    return labels
