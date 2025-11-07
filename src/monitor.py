# src/monitor.py
import time
import os
import shutil
import pandas as pd
import pandas.errors as pd_errors
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# local project imports - ensure package import works (run with `python -m src.monitor`)
from src.data_preprocessing import preprocess_data
from src.anomaly_detection import detect_anomalies_from_df

# --- configuration / constants ---
WATCH_DIR = "data/raw_logs"
BAD_DIR = os.path.join(WATCH_DIR, "bad")
LOGS_DIR = "logs"
DETECTIONS_CSV = os.path.join(LOGS_DIR, "detections.csv")

# debounce window in seconds: ignore duplicate events for same path arriving within this window
DEBOUNCE_SECONDS = 3

# how long to keep entries in recent_files before pruning (seconds)
RECENT_FILES_PRUNE_AGE = 3600  # 1 hour

# create necessary dirs
os.makedirs(WATCH_DIR, exist_ok=True)
os.makedirs(BAD_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


def safe_read_csv(path, retries=8, delay=0.4):
    """
    Try to read a CSV file robustly:
      - wait until file exists and has non-zero size
      - retry on pandas EmptyDataError or ParserError
    Raises the final exception if all retries fail.
    """
    for attempt in range(1, retries + 1):
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} not found")
            # ensure file is non-empty
            if os.path.getsize(path) == 0:
                raise pd_errors.EmptyDataError("File empty")
            df = pd.read_csv(path)
            if df.shape[1] == 0 or df.shape[0] == 0:
                # either no columns or no rows
                raise pd_errors.EmptyDataError("No columns or rows found")
            return df
        except (pd_errors.EmptyDataError, pd_errors.ParserError, FileNotFoundError) as e:
            # retry a few times while writer finishes
            if attempt < retries:
                time.sleep(delay)
            else:
                # raise on final attempt
                raise
        except Exception:
            # unexpected error -> re-raise
            raise


def append_detection_log(build_rows: pd.DataFrame, scores, labels, source_file):
    """
    Append detection records to logs/detections.csv.
    Each appended row contains: timestamp, source_file, row_index, score, label, + original columns.
    """
    rows = []
    timestamp = int(time.time())
    for idx, (row, score, label) in enumerate(zip(build_rows.to_dict("records"), scores, labels)):
        entry = {
            "timestamp": timestamp,
            "source_file": source_file,
            "row_index": idx,
            "score": float(score),
            "label": label,
            **row
        }
        rows.append(entry)
    df = pd.DataFrame(rows)
    # if file doesn't exist, write header; else append without header
    if not os.path.exists(DETECTIONS_CSV):
        df.to_csv(DETECTIONS_CSV, index=False)
    else:
        df.to_csv(DETECTIONS_CSV, mode="a", header=False, index=False)


class LogHandler(FileSystemEventHandler):
    def __init__(self):
        super().__init__()
        # map: filepath -> last processed timestamp
        self.recent_files = {}

    def _prune_recent_files(self):
        """Remove entries older than RECENT_FILES_PRUNE_AGE to keep memory bounded."""
        now = time.time()
        to_delete = [p for p, t in self.recent_files.items() if (now - t) > RECENT_FILES_PRUNE_AGE]
        for p in to_delete:
            del self.recent_files[p]

    def on_created(self, event):
        # ignore directories
        if event.is_directory:
            return

        src_path = event.src_path
        now = time.time()

        # Debounce: if the file was processed recently, ignore duplicate event
        last = self.recent_files.get(src_path)
        if last is not None and (now - last) < DEBOUNCE_SECONDS:
            # ignore duplicate quick event
            return

        # record processing time
        self.recent_files[src_path] = now
        # also prune map occasionally
        if len(self.recent_files) % 100 == 0:
            self._prune_recent_files()

        print(f"📁 New log detected: {src_path}")

        # Try to read the file safely (retries inside)
        try:
            df = safe_read_csv(src_path, retries=8, delay=0.4)
        except Exception as e:
            # Move problematic file to bad/ and log error
            try:
                basename = os.path.basename(src_path)
                bad_path = os.path.join(BAD_DIR, basename)
                shutil.move(src_path, bad_path)
                print(f"⚠️ Failed to read {src_path} after retries — moved to {bad_path}. Error: {e}")
            except Exception as me:
                print(f"⚠️ Failed to move bad file {src_path}: {me}")
            return

        # Preprocess and detect anomalies
        try:
            processed = preprocess_data(df)
            labels, scores = detect_anomalies_from_df(processed)

            total = len(labels)
            anomalies = sum(1 for l in labels if l == "Anomaly")
            print(f"🚨 Results: {labels}  (anomalies: {anomalies}/{total})")

            # Print details for anomalous rows
            for i, (lab, sc) in enumerate(zip(labels, scores)):
                if lab == "Anomaly":
                    raw_row = df.iloc[i].to_dict()
                    print(f"   ↳ ⚠️ Anomaly at row {i}: score={sc:.6f}, row={raw_row}")

            # Persist detections
            append_detection_log(df, scores, labels, src_path)

            # (Optional) implement alerting here: Slack, PagerDuty, email, etc.
        except Exception as e:
            print(f"⚠️ Error during processing/detection for {src_path}: {e}")


if __name__ == "__main__":
    path = WATCH_DIR
    event_handler = LogHandler()
    observer = Observer()
    observer.schedule(event_handler, path, recursive=False)
    observer.start()
    print("👀 Monitoring for new build logs...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
