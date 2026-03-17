"""
generate_sample_data.py
Creates a realistic synthetic car dataset for testing.
Run once: python generate_sample_data.py
"""

import os
import random

import numpy as np
import pandas as pd

N = 5000

BRANDS_MODELS = {
    "Maruti": ["Swift", "Alto", "Baleno", "Dzire", "Vitara Brezza", "WagonR", "Ertiga", "Ciaz"],
    "Hyundai": ["i20", "Creta", "Venue", "Verna", "i10", "Tucson", "Aura", "Santro"],
    "Honda": ["City", "Amaze", "WRV", "Jazz", "Civic"],
    "Toyota": ["Fortuner", "Innova", "Glanza", "Urban Cruiser", "Camry"],
    "Tata": ["Nexon", "Harrier", "Tiago", "Altroz", "Safari", "Punch"],
    "Mahindra": ["XUV500", "Scorpio", "Thar", "XUV300", "Bolero", "XUV700"],
    "Kia": ["Seltos", "Sonet", "Carnival"],
    "Ford": ["EcoSport", "Endeavour", "Figo", "Aspire"],
    "Volkswagen": ["Polo", "Vento", "Taigun", "Tiguan"],
    "Skoda": ["Rapid", "Octavia", "Kushaq", "Superb"],
    "BMW": ["3 Series", "5 Series", "X1", "X3", "X5"],
    "Mercedes-Benz": ["C-Class", "E-Class", "GLC", "GLA", "A-Class"],
    "Audi": ["A4", "A6", "Q3", "Q5", "Q7"],
}

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
FUEL_WEIGHTS = [0.45, 0.40, 0.08, 0.02, 0.05]

SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
SELLER_WEIGHTS = [0.50, 0.35, 0.15]

TRANSMISSION_TYPES = ["Manual", "Automatic"]
TRANSMISSION_WEIGHTS = [0.65, 0.35]

LUXURY_BRANDS = {"BMW", "Mercedes-Benz", "Audi"}


def age_distribution():
    """Skewed distribution favoring newer cars."""
    raw = [max(0.001, 1 / (1 + a * 0.3)) for a in range(26)]
    total = sum(raw)
    return [r / total for r in raw]


def generate():
    random.seed(42)
    np.random.seed(42)

    age_probs = age_distribution()
    data = []

    for _ in range(N):
        brand = random.choice(list(BRANDS_MODELS.keys()))
        model = random.choice(BRANDS_MODELS[brand])
        car_name = f"{brand} {model}"

        vehicle_age = int(np.random.choice(range(26), p=age_probs))
        km_driven = int(np.clip(np.random.normal(vehicle_age * 12000, 8000), 500, 500000))

        fuel_type = np.random.choice(FUEL_TYPES, p=FUEL_WEIGHTS)
        seller_type = np.random.choice(SELLER_TYPES, p=SELLER_WEIGHTS)
        transmission_type = np.random.choice(TRANSMISSION_TYPES, p=TRANSMISSION_WEIGHTS)

        is_luxury = brand in LUXURY_BRANDS
        if is_luxury:
            engine = int(np.random.choice([1998, 2497, 2993, 3498, 4395]))
            max_power = round(np.random.uniform(150, 400), 1)
            mileage = round(np.random.uniform(8, 18), 1)
            seats = int(np.random.choice([5, 7], p=[0.7, 0.3]))
        else:
            engine = int(np.random.choice([799, 998, 1197, 1248, 1497, 1498, 1999, 2179]))
            max_power = round(np.random.uniform(40, 170), 1)
            mileage = round(np.random.uniform(12, 30), 1)
            seats = int(np.random.choice([4, 5, 6, 7, 8], p=[0.02, 0.70, 0.05, 0.18, 0.05]))

        if fuel_type == "Electric":
            mileage = round(np.random.uniform(15, 30), 1)
            engine = int(np.random.choice([100, 150, 200]))

        # Number of previous owners: correlated with vehicle age
        if vehicle_age <= 2:
            num_owners = 1
        elif vehicle_age <= 5:
            num_owners = int(np.random.choice([1, 2], p=[0.7, 0.3]))
        elif vehicle_age <= 10:
            num_owners = int(np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2]))
        else:
            num_owners = int(np.random.choice([1, 2, 3, 4], p=[0.1, 0.3, 0.4, 0.2]))

        # Accident history: older and higher-km cars more likely
        accident_prob = min(0.5, 0.05 + vehicle_age * 0.02 + km_driven / 1000000)
        accident_history = bool(np.random.random() < accident_prob)

        # Service history: newer and dealer-sold cars more likely
        service_prob = max(0.2, 0.9 - vehicle_age * 0.04)
        if seller_type == "Trustmark Dealer":
            service_prob = min(1.0, service_prob + 0.2)
        service_history = bool(np.random.random() < service_prob)

        # Insurance validity: newer cars more likely
        insurance_prob = max(0.1, 0.95 - vehicle_age * 0.05)
        insurance_validity = bool(np.random.random() < insurance_prob)

        # Price formula
        base_price = max_power * 4000 + engine * 50
        if is_luxury:
            base_price *= 2.5

        age_factor = max(0.15, 1 - vehicle_age * 0.08)
        km_factor = max(0.3, 1 - (km_driven / 500000) * 0.5)
        fuel_mult = {"Petrol": 1.0, "Diesel": 1.15, "CNG": 0.85, "LPG": 0.80, "Electric": 1.30}
        trans_mult = {"Manual": 1.0, "Automatic": 1.25}

        # New feature multipliers
        owner_mult = max(0.7, 1.0 - (num_owners - 1) * 0.08)
        accident_mult = 0.85 if accident_history else 1.0
        service_mult = 1.10 if service_history else 0.95
        insurance_mult = 1.05 if insurance_validity else 0.97

        selling_price = (
            base_price * age_factor * km_factor
            * fuel_mult[fuel_type] * trans_mult[transmission_type]
            * owner_mult * accident_mult * service_mult * insurance_mult
        )
        selling_price *= np.random.uniform(0.80, 1.20)  # market noise
        selling_price = int(max(50000, round(selling_price, -3)))

        data.append({
            "car_name": car_name,
            "brand": brand,
            "model": model,
            "vehicle_age": vehicle_age,
            "km_driven": km_driven,
            "seller_type": seller_type,
            "fuel_type": fuel_type,
            "transmission_type": transmission_type,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
            "num_owners": num_owners,
            "accident_history": accident_history,
            "service_history": service_history,
            "insurance_validity": insurance_validity,
            "selling_price": selling_price,
        })

    return pd.DataFrame(data)


if __name__ == "__main__":
    df = generate()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/car.csv", index=False)
    print(f"Generated {len(df)} rows -> data/car.csv")
    print(f"Columns: {list(df.columns)}")
    print(f"\nPrice range: Rs.{df['selling_price'].min():,} - Rs.{df['selling_price'].max():,}")
    print(f"Mean price:  Rs.{int(df['selling_price'].mean()):,}")
