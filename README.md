---
title: AutoWorth
emoji: 🚗
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# AutoWorth — Used Car Price Prediction

**Academic Project | TY IT - Semester I | Machine Learning | 2025-26**

A full-stack machine learning web application that predicts used car selling prices in the Indian market. Compares 7 ML models, auto-selects the best, tunes hyperparameters, and explains every prediction with SHAP values.

**Run it:** `python app.py` → open `http://localhost:7860`

---

## What It Does

Enter vehicle specifications (age, mileage, engine, brand, fuel type, etc.) and get:

1. **Predicted selling price** in Indian Rupees
2. **80% confidence range** (low–high interval from individual tree predictions)
3. **SHAP explanation** — which features pushed the price up or down andby how much
4. **Full analytics dashboard** with 10 interactive charts and 8 model stats

---

## Features

| Feature | Description |
|---|---|
| Price Prediction | Enter car specs, get an instant INR valuation |
| Confidence Range | 80% prediction interval (low–high) using individual tree predictions |
| SHAP Explanations | Per-prediction breakdown: what factors affected the price and by how much |
| Multi-Model Comparison | Trains 7 models (Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, XGBoost), picks the best |
| Hyperparameter Tuning | RandomizedSearchCV optimization on the winning model |
| Brand-Model Dropdown | Cascading dropdown — selecting a brand filters the model list via API |
| Boolean Features | Yes/No radio buttons for accident history, service history, insurance validity |
| Prediction History | All past predictions stored with timestamps; delete individually or clear all |
| Dashboard | 8 stat cards + 10 interactive Chart.js visualizations |
| REST API | JSON endpoint for programmatic predictions (`POST /api/predict`) |
| Dataset Flexibility | Swap datasets by editing one config file and retraining |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11+, FastAPI, Uvicorn |
| ML Models | scikit-learn (Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting), XGBoost |
| Explainability | SHAP (SHapley Additive exPlanations) |
| Database | SQLite (built-in, zero config) |
| Frontend | Jinja2 templates, Tailwind CSS (CDN), Chart.js (CDN) |
| Fonts | Barlow Condensed, DM Sans, Inter (Google Fonts) |

---

## Project Structure

```
autoworth/
├── app.py                     # FastAPI server — routes, prediction, DB, SHAP
├── config.py                  # Dataset config — edit this to swap datasets
├── train_model.py             # Multi-model training, tuning, SHAP, export
├── generate_sample_data.py    # Creates synthetic 5,000-row dataset
├── start.py                   # Auto-trains if needed, then starts server
├── requirements.txt           # Python dependencies
├── Dockerfile                 # For Hugging Face Spaces / Docker deployment
├── .gitignore                 # Git ignore rules
├── AutoWorth (1).ipynb        # Original Colab prototyping notebook
│
├── data/
│   └── car.csv                # Dataset (generated or your own)
│
├── models/
│   ├── pipeline.joblib        # Best trained sklearn pipeline
│   ├── metadata.json          # Feature info, metrics, chart data, SHAP
│   └── shap_explainer.joblib  # SHAP explainer for per-prediction explanations
│
├── static/
│   ├── css/style.css          # Premium dark automotive theme
│   └── js/
│       ├── dashboard.js       # Chart.js rendering (10 charts)
│       └── predict.js         # Form validation + brand-model cascading
│
├── templates/
│   ├── base.html              # Shared layout — navbar, fonts, footer
│   ├── index.html             # Prediction form + result panel
│   ├── history.html           # Prediction history list
│   └── dashboard.html         # Stats + charts
│
└── instance/
    └── autoworth.db           # SQLite database (auto-created at runtime)
```

---

## Setup & Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Local Setup

```bash
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample data (or place your own CSV in data/car.csv)
python generate_sample_data.py

# 4. Train the model (compares 7 models, tunes the best, computes SHAP)
python train_model.py

# 5. Start the web application
python app.py
```

Or simply run the startup script which handles steps 3-5 automatically:

```bash
python start.py
```

Open **http://localhost:7860** in your browser.

---

## How It Works

### Training Pipeline (`train_model.py`)

```
data/car.csv
    │
    ▼
┌──────────────────────────┐
│  1. Load & Clean Data    │  Drop unwanted columns, handle nulls,
│                          │  convert booleans to int
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  2. Build Preprocessor   │  ColumnTransformer:
│                          │    Numeric + Boolean → passthrough
│                          │    Categorical → OneHotEncoder
│                          │    High-cardinality (model) → TargetEncoder
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  3. Train 7 Models       │  LinearRegression, Ridge, Lasso,
│                          │  DecisionTree, RandomForest,
│                          │  GradientBoosting, XGBoost
│                          │  Each: R², MAE, RMSE, 3-fold CV
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  4. Select Best Model    │  Highest R² score wins
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  5. Hyperparameter Tune  │  RandomizedSearchCV (if enabled)
│                          │  Only adopted if R² improves
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  6. Compute SHAP Values  │  Global feature importance via
│                          │  TreeExplainer or LinearExplainer
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  7. Export                │  → models/pipeline.joblib
│                          │  → models/metadata.json
│                          │  → models/shap_explainer.joblib
└──────────────────────────┘
```

### Prediction Flow (at runtime)

```
User fills form  →  POST /predict
                         │
                         ▼
                 Parse all inputs
                 (numeric, boolean, categorical, target-encoded)
                         │
                         ▼
                 pipeline.predict(input_df)
                 → Preprocessor encodes features
                 → Best model predicts selling_price
                         │
                    ┌────┼────────────────┐
                    ▼    ▼                ▼
              Confidence    SHAP          Save to
              Range         Explanation   SQLite DB
              (10th-90th    (per-feature  (JSON input +
              tree pctile)  impact ₹)     price + time)
                    │    │                │
                    └────┴────────────────┘
                         │
                         ▼
                 Render result card:
                 • Predicted price (₹12,50,000)
                 • 80% confidence range bar
                 • Top 6 SHAP factors (green ↑ / red ↓)
                 • Full spec summary
```

### What Gets Saved in `metadata.json`

- Feature definitions (names, labels, min/max/step, dropdown options)
- Best model name and all 7 model comparison results (R², MAE, RMSE, CV)
- Full metrics: R², MAE, MSE, RMSE, cross-validation mean ± std
- Hyperparameter tuning results (if enabled)
- Tree-based feature importance + SHAP feature importance
- Pre-aggregated chart data (avg price by fuel, brand, transmission, age, etc.)
- Brand-to-model mapping (for cascading dropdowns in the UI)
- Residual standard deviation (for confidence interval fallback)

---

## Input Features

| Feature | Type | Encoding | Range / Options |
|---|---|---|---|
| Vehicle Age | Numeric | Passthrough | 0–25 years |
| Kilometers Driven | Numeric | Passthrough | 500–500,000 km |
| Mileage | Numeric | Passthrough | 8.0–30.0 km/l |
| Engine Capacity | Numeric | Passthrough | 100–4,395 cc |
| Max Power | Numeric | Passthrough | 40–400 bhp |
| Number of Seats | Numeric | Passthrough | 4–8 |
| Number of Owners | Numeric | Passthrough | 1–4 |
| Accident History | Boolean | 0/1 | Yes / No |
| Service History | Boolean | 0/1 | Yes / No |
| Insurance Valid | Boolean | 0/1 | Yes / No |
| Seller Type | Categorical | OneHotEncoder | Dealer, Individual, Trustmark Dealer |
| Fuel Type | Categorical | OneHotEncoder | CNG, Diesel, Electric, LPG, Petrol |
| Transmission | Categorical | OneHotEncoder | Automatic, Manual |
| Brand | Categorical | OneHotEncoder | 13 brands (Maruti, Hyundai, BMW, etc.) |
| Car Model | Target Encoded | TargetEncoder | 60+ models (Swift, Creta, X5, etc.) |

---

## Pages & Routes

### Web Pages

| Route | Page | Description |
|---|---|---|
| `GET /` | **Predict** | Form with vehicle specs → price estimate + SHAP explanation |
| `GET /history` | **History** | List of all past predictions with delete/clear |
| `GET /dashboard` | **Dashboard** | 8 stat cards + 10 interactive charts |

### API Endpoints

| Route | Method | Description |
|---|---|---|
| `POST /api/predict` | JSON | Accepts JSON body, returns `{ predicted_price, price_range, shap_factors }` |
| `GET /api/metadata` | JSON | Full metadata (features, metrics, chart data) |
| `GET /api/brand-models?brand=Toyota` | JSON | Returns model list for a brand |
| `POST /history/delete/<id>` | Form | Delete one prediction record |
| `POST /history/clear` | Form | Delete all records |

### API Example

**Request:**
```bash
curl -X POST http://localhost:7860/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vehicle_age": 3,
    "km_driven": 35000,
    "mileage": 18.5,
    "engine": 1497,
    "max_power": 115.0,
    "seats": 5,
    "num_owners": 1,
    "accident_history": 0,
    "service_history": 1,
    "insurance_validity": 1,
    "seller_type": "Dealer",
    "fuel_type": "Petrol",
    "transmission_type": "Manual",
    "brand": "Hyundai",
    "model": "Creta"
  }'
```

**Response:**
```json
{
    "predicted_price": 785000.0,
    "price_range": {
        "low": 650000.0,
        "high": 920000.0,
        "confidence": 80
    },
    "shap_factors": [
        {"feature": "Max Power (bhp)", "impact": 120000.0},
        {"feature": "Vehicle Age (years)", "impact": -85000.0},
        {"feature": "Brand", "impact": 45000.0}
    ],
    "model_used": "XGBoost"
}
```

---

## Machine Learning Details

### Models Compared

| Model | Type | Key Characteristics |
|---|---|---|
| Linear Regression | Linear | Baseline, assumes linear feature relationships |
| Ridge | Linear | L2 regularization, prevents overfitting on correlated features |
| Lasso | Linear | L1 regularization, performs feature selection |
| Decision Tree | Tree | Single tree, interpretable but prone to overfitting |
| Random Forest | Ensemble | 200 trees with bagging, strong default performer |
| Gradient Boosting | Ensemble | Sequential boosting, often best on tabular data |
| XGBoost | Ensemble | Optimized gradient boosting, fastest with regularization |

### Evaluation Metrics

| Metric | What It Measures |
|---|---|
| **R-squared (R²)** | Proportion of variance explained (1.0 = perfect) |
| **MAE** | Average absolute prediction error in INR |
| **RMSE** | Root mean squared error — penalizes large errors more |
| **MSE** | Mean squared error (RMSE²) |
| **3-Fold CV R²** | Cross-validated R² — tests how well the model generalizes |

### SHAP Explanations

SHAP (SHapley Additive exPlanations) provides interpretable predictions:

- **Global** (dashboard): Which features matter most across all data
- **Local** (per prediction): Why this specific car got this specific price

For each prediction, you see factors like:
- "Max Power: **+₹1,20,000**" (green) — high horsepower raised the price
- "Vehicle Age: **-₹85,000**" (red) — older age lowered the price

### Hyperparameter Tuning

Configured in `config.py`:

```python
"hyperparameter_tuning": {
    "enabled": True,
    "method": "RandomizedSearchCV",
    "n_iter": 10,       # Number of parameter combinations to try
    "cv_folds": 3,      # Cross-validation folds
}
```

Each model has its own parameter grid (n_estimators, max_depth, learning_rate, etc.). Tuning is only adopted if it improves R² over the untuned model.

---

## Dashboard Charts (10 Visualizations)

### Model Comparison Section
1. **R² Score by Model** — Horizontal bar comparing all 7 models
2. **SHAP Feature Importance** — Global SHAP values (normalized)

### Data Visualizations
3. **Feature Importance** — Tree-based feature importance (Random Forest / XGBoost)
4. **Avg Price by Fuel Type** — Bar chart (Petrol vs Diesel vs Electric etc.)
5. **Transmission Breakdown** — Doughnut chart (Manual vs Automatic)
6. **Price vs Vehicle Age** — Line chart showing depreciation curve

### Data Insights
7. **Avg Price by Brand** — Horizontal bar (sorted by price, luxury brands at top)
8. **KM Driven vs Price** — Scatter plot (200 sampled data points)
9. **Price Distribution** — Histogram of selling price ranges
10. **Seller Type Breakdown** — Doughnut chart (Dealer/Individual/Trustmark)

---

## Dashboard Stat Cards (8 Metrics)

| Card | Description |
|---|---|
| Accuracy (R²) | Best model's R² with a progress bar |
| Mean Abs. Error | Average prediction error in INR |
| Root Mean Sq. Error | RMSE in INR |
| Best Model | Name of the winning model + CV score |
| Training Data | Number of samples used for training |
| Validation Data | Number of samples used for testing |
| Mean Sq. Error | MSE value |
| Hyperparameter Tuned | Whether RandomizedSearchCV was applied |

---

## Configuration & Dataset Swapping

To use a different dataset, edit **only `config.py`**:

```python
DATASET_CONFIG = {
    "file_path": "data/your_data.csv",
    "target_column": "price",
    "drop_columns": ["id", "url"],

    "numeric_features": {
        "year": "Year",
        "odometer": "Odometer (km)",
    },
    "boolean_features": {
        "has_warranty": "Has Warranty",
    },
    "categorical_features": {
        "fuel": "Fuel Type",
        "transmission": "Transmission",
    },
    "target_encoded_features": {
        "make": "Make",    # Use for high-cardinality columns
    },

    "models_to_compare": ["RandomForest", "XGBoost", "GradientBoosting"],
    "hyperparameter_tuning": {"enabled": True, "n_iter": 20, "cv_folds": 5},
}
```

Then:
```bash
python train_model.py    # Retrains everything
python app.py            # Restart the app
```

The web app **automatically adapts** — form fields, dropdowns, charts, and stats all regenerate dynamically from `metadata.json`. No template changes needed.

---

## Database Schema

SQLite at `instance/autoworth.db`:

```sql
CREATE TABLE predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    input_data      TEXT NOT NULL,           -- JSON string of all input features
    predicted_price REAL NOT NULL,           -- Model output in INR
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Input is stored as a JSON string, making the schema column-agnostic — works regardless of which dataset features are used.

---

## Design

Premium automotive showroom aesthetic inspired by Porsche.com, Lamborghini.com, and BMW.com:

- **Dark surfaces** — near-black backgrounds (`#0a0a0a`, `#111111`, `#181818`)
- **Single gold accent** (`#c8a84e`) — used sparingly for emphasis
- **Barlow Condensed** — bold condensed uppercase headings (inspired by Lamborghini's type system)
- **Extreme whitespace** — generous spacing, large headlines, breathing room
- **Subtle interactions** — border brightens on hover, no flashy effects
- **Monochromatic charts** — gold for top values, muted grays for the rest

---

## No External Services Required

- No `.env` file or API keys needed
- No internet connection required after first load (CDN assets cached by browser)
- All data stored locally in SQLite
- Fully self-contained application

---

## Deployment

### Deploy to Hugging Face Spaces

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Docker** as the SDK
3. Clone and push:

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/autoworth
# Copy all project files into the cloned repo
git add -A
git commit -m "Initial deploy"
git push
```

The Dockerfile handles everything — installs dependencies, generates data, trains models, and starts the server. The app will be live at `https://YOUR_USERNAME-autoworth.hf.space`.

### Deploy to GitHub

```bash
# Initialize repo (if not already)
git init
git add -A
git commit -m "Initial commit"

# Create repo on GitHub and push
gh repo create autoworth --public --source=. --push
```

Or connect an existing GitHub repo to Hugging Face Spaces for auto-deploy:
1. Go to your HF Space → Settings → Link GitHub repo
2. Every push to `main` triggers a rebuild

---

## Credits

- **Subject:** Machine Learning (TY IT, Semester I, 2025-26)
- **ML Libraries:** scikit-learn, XGBoost, SHAP
- **Web Framework:** FastAPI, Uvicorn
- **Frontend:** Tailwind CSS, Chart.js, Google Fonts
- **Design Inspiration:** Porsche.com, Lamborghini.com, BMW.com
