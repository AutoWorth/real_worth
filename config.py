"""
AutoWorth Configuration
Edit this file when swapping to a new dataset, then re-run train_model.py.
"""

DATASET_CONFIG = {
    "file_path": "data/car.csv",
    "target_column": "selling_price",
    "drop_columns": ["Unnamed: 0", "car_name"],
    "numeric_features": {
        "vehicle_age": "Vehicle Age (years)",
        "km_driven": "Kilometers Driven",
        "mileage": "Mileage (km/l)",
        "engine": "Engine Capacity (cc)",
        "max_power": "Max Power (bhp)",
        "seats": "Number of Seats",
        "num_owners": "Number of Owners",
    },
    "boolean_features": {
        "accident_history": "Accident History",
        "service_history": "Service History",
        "insurance_validity": "Insurance Valid",
    },
    "categorical_features": {
        "seller_type": "Seller Type",
        "fuel_type": "Fuel Type",
        "transmission_type": "Transmission",
        "brand": "Brand",
    },
    "target_encoded_features": {
        "model": "Car Model",
    },
    "model_params": {
        "n_estimators": 200,
        "random_state": 42,
    },
    "test_size": 0.2,
    "random_state": 42,
    "models_to_compare": [
        "LinearRegression",
        "Ridge",
        "Lasso",
        "DecisionTree",
        "RandomForest",
        "GradientBoosting",
        "XGBoost",
    ],
    "hyperparameter_tuning": {
        "enabled": True,
        "method": "RandomizedSearchCV",
        "n_iter": 10,
        "cv_folds": 3,
    },
}
