import pandas as pd
import numpy as np
import time
import os

def generate_fake_build():
    """Generate one fake build log with random data."""
    build_id = np.random.randint(200, 999)
    duration = np.random.normal(50, 10)  # normal build ~50s
    errors = np.random.poisson(1)        # usually few errors
    steps = np.random.randint(8, 12)

    # introduce anomalies sometimes
    if np.random.rand() < 0.2:
        duration *= np.random.randint(4, 7)  # huge duration spike
        errors += np.random.randint(5, 10)   # more errors

    return {"build_id": build_id, "build_duration": duration, "error_count": errors, "build_steps": steps}

def simulate_builds(n=5, delay=5):
    os.makedirs("data/raw_logs", exist_ok=True)
    for i in range(n):
        data = [generate_fake_build() for _ in range(10)]
        df = pd.DataFrame(data)
        file_path = f"data/raw_logs/build_sim_{int(time.time())}.csv"
        df.to_csv(file_path, index=False)
        print(f"📄 Generated {file_path}")
        time.sleep(delay)

if __name__ == "__main__":
    simulate_builds(n=5, delay=5)
