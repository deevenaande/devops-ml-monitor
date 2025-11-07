# src/model_training.py
import os
import joblib
import yaml
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

CONFIG_PATH = "configs/config.yaml"
config = yaml.safe_load(open(CONFIG_PATH))

def load_data():
    path = os.path.join(config["processed_path"], "clean_logs.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run preprocessing first.")
    df = pd.read_csv(path)
    return df

def train_and_save():
    df = load_data()
    X = df.values  # numpy array of shape (n_samples, n_features)

    # scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # split for calibration
    X_train, X_val = train_test_split(X_scaled, test_size=config["training"]["test_size"], random_state=config["training"]["random_state"])

    # train
    clf = IsolationForest(n_estimators=200,
                          contamination=config["training"]["contamination"],
                          random_state=config["training"]["random_state"])
    clf.fit(X_train)

    # compute anomaly scores on validation set and pick a threshold
    # scikit's decision_function: larger -> more normal (for IF), so invert
    val_scores = -clf.decision_function(X_val)  # higher means more anomalous
    # choose threshold at percentile matching contamination
    thresh = np.percentile(val_scores, 100 * (1 - config["training"]["contamination"]))
    # NOTE: alternative is to use the model.predict, but thresholding decision_function gives control

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, config["model_path"])
    joblib.dump(scaler, config.get("scaler_path", "models/scaler.joblib"))
    # save threshold
    joblib.dump(thresh, config.get("threshold_path", "models/threshold.joblib"))

    print(f"✅ Model saved to {config['model_path']}")
    print(f"✅ Scaler saved to models/scaler.joblib")
    print(f"✅ Threshold (anomaly score) saved: {thresh:.6f}")

if __name__ == "__main__":
    train_and_save()
