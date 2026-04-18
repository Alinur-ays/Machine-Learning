from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model once when app starts
model = joblib.load("model.joblib")

# Define the FastAPI app
app = FastAPI(
    title="Iris Species Prediction API",
    description="Predict iris flower species based on sepal and petal measurements",
    version="1.0.0"
)

# Define input data schema using Pydantic
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

# Define output schema
class PredictionResponse(BaseModel):
    species: str
    species_id: int
    confidence: float

# Species mapping
SPECIES_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}

# Endpoint 1: Health check
@app.get("/")
def root():
    """
    Health check endpoint - confirms API is running
    """
    return {
        "message": "ML API is running",
        "model": "Logistic Regression",
        "dataset": "Iris",
        "status": "healthy"
    }

# Endpoint 2: Prediction
@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    """
    Predict iris species based on flower measurements

    - **sepal_length**: Sepal length in cm
    - **sepal_width**: Sepal width in cm
    - **petal_length**: Petal length in cm
    - **petal_width**: Petal width in cm

    Returns predicted species and confidence score
    """
    # Convert input to numpy array
    input_data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Get prediction probabilities for confidence
    probabilities = model.predict_proba(input_data)[0]
    confidence = float(probabilities[prediction])

    # Return result
    return {
        "species": SPECIES_NAMES[prediction],
        "species_id": int(prediction),
        "confidence": confidence
    }
