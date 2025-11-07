import pandas as pd
import numpy as np
import os

def load_logs(log_dir):
    """Simulate reading raw log files (or parse real ones)."""
    logs = []
    for file in os.listdir(log_dir):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(log_dir, file))
            logs.append(df)
    return pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()

def preprocess_data(df):
    """Clean and convert logs into numeric features."""
    if df.empty:
        return df
    # Example transformation
    df = df.fillna(0)
    df["error_ratio"] = df["error_count"] / (df["build_steps"] + 1)
    return df[["build_duration", "error_ratio"]]

if __name__ == "__main__":
    data = load_logs("data/raw_logs")
    clean = preprocess_data(data)
    os.makedirs("data/processed", exist_ok=True)
    clean.to_csv("data/processed/clean_logs.csv", index=False)
    print("✅ Preprocessed data saved.")
