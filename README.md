 Real-Time Anomaly Detection in Build Pipelines

This project detects anomalies in CI/CD build pipelines using machine learning (Isolation Forest).

## Features
- Real-time log monitoring
- Preprocessing and model training
- Automated anomaly detection
- Extendable for Jenkins/GitHub Actions logs

## Steps to Run
1. `pip install -r requirements.txt`
2. Place sample `.csv` log files in `data/raw_logs/`
3. Run preprocessing: `python src/data_preprocessing.py`
4. Train the model: `python src/model_training.py`
5. Start monitoring: `python src/monitor.py`
