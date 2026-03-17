"""
AutoWorth — FastAPI Application
Run with: python app.py
"""

import json
import os
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ── Check model files exist ─────────────────────────────────────────
MODEL_PATH = "models/pipeline.joblib"
METADATA_PATH = "models/metadata.json"
SHAP_PATH = "models/shap_explainer.joblib"

if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
    print("ERROR: Model files not found.")
    print("Run 'python train_model.py' first to train and export the model.")
    sys.exit(1)

# ── Load model, metadata, and SHAP explainer (once at startup) ──────
pipeline = joblib.load(MODEL_PATH)
with open(METADATA_PATH) as f:
    metadata = json.load(f)

shap_explainer = None
if os.path.exists(SHAP_PATH):
    try:
        shap_explainer = joblib.load(SHAP_PATH)
    except Exception:
        pass

# ── FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(title="AutoWorth", docs_url="/docs")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

DATABASE = "instance/autoworth.db"


# ── INR formatting filter ────────────────────────────────────────────
def inr_format(value):
    """Format number as Indian Rupees: ₹12,50,000"""
    s = str(int(round(value)))
    if len(s) <= 3:
        return f"\u20b9{s}"
    last3 = s[-3:]
    remaining = s[:-3]
    groups = []
    while remaining:
        groups.append(remaining[-2:] if len(remaining) >= 2 else remaining)
        remaining = remaining[:-2]
    groups.reverse()
    return f"\u20b9{','.join(groups)},{last3}"


templates.env.filters["inr"] = inr_format


# ── Database helpers ─────────────────────────────────────────────────
def get_db():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    return db


def init_db():
    os.makedirs("instance", exist_ok=True)
    db = sqlite3.connect(DATABASE)
    db.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_data TEXT NOT NULL,
            predicted_price REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    db.commit()
    db.close()


# ── Prediction helpers ───────────────────────────────────────────────
def compute_price_range(pipe, input_df):
    """Compute confidence interval using individual tree predictions or residual std."""
    model = pipe.named_steps["model"]
    preprocessed = pipe.named_steps["preprocessor"].transform(input_df)

    # For tree ensembles: use individual tree predictions
    if hasattr(model, "estimators_") and hasattr(model.estimators_[0], "predict"):
        tree_preds = np.array([
            tree.predict(preprocessed)[0]
            for tree in model.estimators_
        ])
        low = float(np.percentile(tree_preds, 10))
        high = float(np.percentile(tree_preds, 90))
        return {
            "low": round(max(0, low), 2),
            "high": round(high, 2),
            "confidence": 80,
        }

    # Fallback: use residual_std from training
    residual_std = metadata["metrics"].get("residual_std", 0)
    if residual_std > 0:
        pred = float(pipe.predict(input_df)[0])
        return {
            "low": round(max(0, pred - 1.28 * residual_std), 2),
            "high": round(pred + 1.28 * residual_std, 2),
            "confidence": 80,
        }

    # Final fallback: use MAE
    mae = metadata["metrics"]["mae"]
    pred = float(pipe.predict(input_df)[0])
    return {
        "low": round(max(0, pred - mae), 2),
        "high": round(pred + mae, 2),
        "confidence": 68,
    }


def compute_shap_explanation(pipe, input_df):
    """Compute SHAP values for a single prediction."""
    if shap_explainer is None:
        return []

    try:
        preprocessed = pipe.named_steps["preprocessor"].transform(input_df)
        shap_values = shap_explainer.shap_values(preprocessed)[0]
        feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()

        categorical_cols = [f["name"] for f in metadata["categorical_features"]]
        target_encoded_cols = [f["name"] for f in metadata.get("target_encoded_features", [])]

        # Group by parent feature
        grouped = {}
        for fname, sval in zip(feature_names, shap_values):
            parts = fname.split("__", 1)
            feature = parts[1] if len(parts) > 1 else parts[0]
            parent = feature
            for cat_col in categorical_cols + target_encoded_cols:
                if feature.startswith(cat_col):
                    parent = cat_col
                    break
            grouped[parent] = grouped.get(parent, 0) + float(sval)

        # Sort by absolute value, return top 8
        sorted_factors = sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)[:8]

        # Build label mapping
        label_map = {}
        for feat in metadata["numeric_features"]:
            label_map[feat["name"]] = feat["label"]
        for feat in metadata.get("boolean_features", []):
            label_map[feat["name"]] = feat["label"]
        for feat in metadata["categorical_features"]:
            label_map[feat["name"]] = feat["label"]
        for feat in metadata.get("target_encoded_features", []):
            label_map[feat["name"]] = feat["label"]

        return [
            {"feature": label_map.get(name, name), "impact": round(val, 2)}
            for name, val in sorted_factors
        ]
    except Exception:
        return []


def parse_input(source: dict):
    """Parse input features from a form or JSON dict."""
    input_dict = {}
    for feat in metadata["numeric_features"]:
        input_dict[feat["name"]] = float(source[feat["name"]])
    for feat in metadata.get("boolean_features", []):
        input_dict[feat["name"]] = int(source.get(feat["name"], 0))
    for feat in metadata["categorical_features"]:
        input_dict[feat["name"]] = str(source[feat["name"]])
    for feat in metadata.get("target_encoded_features", []):
        input_dict[feat["name"]] = str(source[feat["name"]])
    return input_dict


# ── Page Routes ──────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "metadata": metadata,
        "prediction": None,
        "input_data": None,
        "price_range": None,
        "shap_factors": None,
    })


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    form = await request.form()
    input_dict = parse_input(dict(form))
    input_df = pd.DataFrame([input_dict])
    predicted_price = float(pipeline.predict(input_df)[0])

    price_range = compute_price_range(pipeline, input_df)
    shap_factors = compute_shap_explanation(pipeline, input_df)

    # Save to database
    db = get_db()
    db.execute(
        "INSERT INTO predictions (input_data, predicted_price) VALUES (?, ?)",
        (json.dumps(input_dict), round(predicted_price, 2)),
    )
    db.commit()
    db.close()

    return templates.TemplateResponse("index.html", {
        "request": request,
        "metadata": metadata,
        "prediction": round(predicted_price, 2),
        "price_range": price_range,
        "shap_factors": shap_factors,
        "input_data": input_dict,
    })


@app.get("/history", response_class=HTMLResponse)
async def history(request: Request):
    db = get_db()
    rows = db.execute("SELECT * FROM predictions ORDER BY created_at DESC").fetchall()
    predictions = []
    for row in rows:
        predictions.append({
            "id": row["id"],
            "input_data": json.loads(row["input_data"]),
            "predicted_price": row["predicted_price"],
            "created_at": row["created_at"],
        })
    db.close()
    return templates.TemplateResponse("history.html", {
        "request": request,
        "predictions": predictions,
        "metadata": metadata,
    })


@app.post("/history/delete/{pred_id}")
async def delete_prediction(pred_id: int):
    db = get_db()
    db.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
    db.commit()
    db.close()
    return RedirectResponse(url="/history", status_code=303)


@app.post("/history/clear")
async def clear_history():
    db = get_db()
    db.execute("DELETE FROM predictions")
    db.commit()
    db.close()
    return RedirectResponse(url="/history", status_code=303)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "metadata": metadata,
    })


# ── API Routes ───────────────────────────────────────────────────────
@app.get("/api/metadata")
async def api_metadata():
    return metadata


@app.get("/api/brand-models")
async def api_brand_models(brand: str = Query("")):
    """Return models for a given brand."""
    models = metadata.get("brand_models", {}).get(brand, [])
    return models


@app.post("/api/predict")
async def api_predict(request: Request):
    """REST API for predictions. Accepts JSON, returns JSON."""
    data = await request.json()
    if not data:
        return {"error": "Request body must be JSON"}

    required_fields = (
        [f["name"] for f in metadata["numeric_features"]]
        + [f["name"] for f in metadata.get("boolean_features", [])]
        + [f["name"] for f in metadata["categorical_features"]]
        + [f["name"] for f in metadata.get("target_encoded_features", [])]
    )
    missing = [f for f in required_fields if f not in data]
    if missing:
        return {"error": f"Missing fields: {missing}"}

    try:
        input_dict = parse_input(data)
        input_df = pd.DataFrame([input_dict])
        predicted_price = float(pipeline.predict(input_df)[0])
        price_range = compute_price_range(pipeline, input_df)
        shap_factors = compute_shap_explanation(pipeline, input_df)

        # Save to history
        db = get_db()
        db.execute(
            "INSERT INTO predictions (input_data, predicted_price) VALUES (?, ?)",
            (json.dumps(input_dict), round(predicted_price, 2)),
        )
        db.commit()
        db.close()

        return {
            "predicted_price": round(predicted_price, 2),
            "price_range": price_range,
            "shap_factors": shap_factors,
            "model_used": metadata.get("best_model", "Unknown"),
        }
    except Exception as e:
        return {"error": str(e)}


# ── Main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    print(f"AutoWorth running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
