"""
start.py — Entry point for deployment.
Generates sample data and trains the model if model files are missing,
then starts the FastAPI server.
"""

import os
import subprocess
import sys

MODEL_PATH = "models/pipeline.joblib"
METADATA_PATH = "models/metadata.json"
DATA_PATH = "data/car.csv"

if not os.path.exists(DATA_PATH):
    print("Generating sample dataset...")
    subprocess.run([sys.executable, "generate_sample_data.py"], check=True)

if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
    print("Training models (first run)...")
    subprocess.run([sys.executable, "train_model.py"], check=True)

print("Starting AutoWorth server...")
os.execv(sys.executable, [sys.executable, "app.py"])
