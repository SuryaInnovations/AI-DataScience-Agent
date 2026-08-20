"""
Sample dataset generator for AI Data Scientist Agent
Creates realistic classification and regression datasets.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.config import SAMPLE_DATA_DIR

def generate_customer_churn_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic Telco Customer Churn dataset."""
    np.random.seed(random_state)
    
    customer_ids = [f"CUST-{10000 + i}" for i in range(n_samples)]
    gender = np.random.choice(["Male", "Female"], size=n_samples, p=[0.51, 0.49])
    senior_citizen = np.random.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    tenure = np.random.randint(1, 73, size=n_samples)
    phone_service = np.random.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    
    internet_service = np.random.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22])
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.24, 0.21])
    paperless_billing = np.random.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21]
    )
    
    # Monthly charges depend realistically on internet service
    base_charge = np.where(internet_service == "Fiber optic", 85.0, np.where(internet_service == "DSL", 55.0, 25.0))
    monthly_charges = np.round(base_charge + np.random.normal(0, 8, size=n_samples), 2)
    monthly_charges = np.clip(monthly_charges, 18.25, 118.75)
    
    total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 15, size=n_samples), 2)
    total_charges = np.maximum(total_charges, monthly_charges)
    
    # Realistic Churn probability calculation
    churn_logit = (
        -1.2
        + 0.02 * monthly_charges
        - 0.05 * tenure
        + (1.2 if True else 0) * (contract == "Month-to-month")
        - 0.8 * (contract == "Two year")
        + 0.5 * (internet_service == "Fiber optic")
        + 0.4 * (payment_method == "Electronic check")
        + 0.3 * senior_citizen
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(np.random.rand(n_samples) < churn_prob, "Yes", "No")
    
    # Introduce small realistic missing values and outlier checks
    df = pd.DataFrame({
        "CustomerID": customer_ids,
        "Gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure": tenure,
        "PhoneService": phone_service,
        "InternetService": internet_service,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn
    })
    
    # Inject a few missing values in TotalCharges & InternetService for data quality testing
    mask_miss = np.random.rand(n_samples) < 0.02
    df.loc[mask_miss, "TotalCharges"] = np.nan
    
    return df

def generate_housing_prices_dataset(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic Real Estate House Price regression dataset."""
    np.random.seed(random_state)
    
    sqft = np.random.randint(750, 4500, size=n_samples)
    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.05, 0.25, 0.45, 0.20, 0.05])
    bathrooms = np.clip(np.round(bedrooms * 0.75 + np.random.choice([0, 0.5, 1], size=n_samples), 1), 1.0, 4.5)
    year_built = np.random.randint(1960, 2025, size=n_samples)
    neighborhood = np.random.choice(["Downtown", "Suburbs", "Uptown", "Lakeside", "Eastside"], size=n_samples, p=[0.25, 0.30, 0.20, 0.15, 0.10])
    garage_cars = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.10, 0.35, 0.45, 0.10])
    overall_quality = np.random.randint(3, 10, size=n_samples)
    
    # Price formula with realistic noise
    neighborhood_multiplier = {
        "Downtown": 1.35,
        "Lakeside": 1.45,
        "Uptown": 1.15,
        "Suburbs": 1.00,
        "Eastside": 0.90
    }
    multipliers = np.array([neighborhood_multiplier[n] for n in neighborhood])
    
    base_price = (
        sqft * 160
        + bedrooms * 15000
        + bathrooms * 22000
        + (year_built - 1960) * 1200
        + garage_cars * 18000
        + overall_quality * 25000
    )
    house_price = np.round((base_price * multipliers) + np.random.normal(0, 25000, size=n_samples), -2)
    house_price = np.maximum(house_price, 75000)
    
    df = pd.DataFrame({
        "Property_ID": [f"PROP-{20000 + i}" for i in range(n_samples)],
        "SquareFeet": sqft,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "YearBuilt": year_built,
        "Neighborhood": neighborhood,
        "GarageCars": garage_cars,
        "OverallQuality": overall_quality,
        "HousePrice": house_price
    })
    
    # Inject a few missing values in GarageCars
    mask_miss = np.random.rand(n_samples) < 0.015
    df.loc[mask_miss, "GarageCars"] = np.nan
    
    return df

def create_and_save_samples():
    """Create and save sample datasets to disk."""
    churn_df = generate_customer_churn_dataset()
    churn_path = SAMPLE_DATA_DIR / "customer_churn.csv"
    churn_df.to_csv(churn_path, index=False)
    
    housing_df = generate_housing_prices_dataset()
    housing_path = SAMPLE_DATA_DIR / "housing_prices.csv"
    housing_df.to_csv(housing_path, index=False)
    
    return churn_path, housing_path

if __name__ == "__main__":
    c_path, h_path = create_and_save_samples()
    print(f"Created sample datasets:\n - {c_path}\n - {h_path}")
