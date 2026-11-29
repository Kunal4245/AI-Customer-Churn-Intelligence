from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

print("Libraries imported successfully!")

# Create Project Path
PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_DIR / "models"

print("Project Directory:", PROJECT_DIR)
print("Model Directory:", MODEL_DIR)

# Load Machine Learning Model

model = joblib.load(
    MODEL_DIR / "best_churn_model.pkl"
)

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

print("Machine Learning Model Loaded Successfully!")
print("Preprocessor Loaded Successfully!")

# Create FastAPI Application

app = FastAPI(
    title="AI Customer Churn Intelligence API",
    description="API for predicting customer churn",
    version="1.0.0"
)

# Home Endpoint

@app.get("/")
def home():
    return {
        "message": "AI Customer Churn Intelligence API is running!",
        "status": "Success"
    }

# Customer Input Schema

# Customer Input Schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    TenureGroup: str
    ServicesCount: int
    IsLongTermContract: int
    AverageMonthlySpend: float


@app.post("/predict")
def predict_churn(customer: CustomerData):
    customer_df = pd.DataFrame([customer.model_dump()])
    processed_data = preprocessor.transform(customer_df)

    prediction = int(model.predict(processed_data)[0])
    probabilities = model.predict_proba(processed_data)[0]
    churn_probability = float(probabilities[1] * 100)

    return {
        "churn_prediction": prediction,
        "churn_status": "Churn" if prediction == 1 else "Not Churn",
        "churn_probability": round(churn_probability, 2)
    }