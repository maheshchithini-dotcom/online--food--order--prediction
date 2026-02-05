
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# -------------------------------------------------
# Load trained model (Random Forest)
# -------------------------------------------------
model = joblib.load("model.pkl")

# -------------------------------------------------
# Create FastAPI app
# -------------------------------------------------
app = FastAPI()


# -------------------------------------------------
# Input schema (MUST match training order)
# -------------------------------------------------
class CustomerInput(BaseModel):
    age: int
    gender: int
    marital_status: int
    occupation: int
    monthly_income: int
    education: int
    family_size: int
    pin_code: int
    feedback: int


# -------------------------------------------------
# Home route
# -------------------------------------------------
@app.get("/")
def home():
    return {"message": "Online Food Order Prediction API is running"}


# -------------------------------------------------
# Prediction route
# -------------------------------------------------
@app.post("/predict")
def predict(data: CustomerInput):

    # Convert input to numpy array (same order as training)
    features = np.array([[
        data.age,
        data.gender,
        data.marital_status,
        data.occupation,
        data.monthly_income,
        data.education,
        data.family_size,
        data.pin_code,
        data.feedback
    ]])

    # Make prediction
    prediction = model.predict(features)

    # ⚠️ IMPORTANT FIX:
    # Do NOT convert to int
    # Your model returns "Yes" / "No"
    return {
        "prediction": prediction[0]
    }
