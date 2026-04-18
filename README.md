# Iris Species Prediction API

A production-ready machine learning API that predicts iris flower species based on measurements.

## Project Structure

```
ml-fastapi-docker/
│
├── main.py              # FastAPI application
├── train.py             # Model training script
├── model.joblib         # Trained ML model
├── requirements.txt     # Python dependencies
├── Dockerfile           # Docker container instructions
├── .gitignore          # Git exclusions
└── README.md           # This file
```

## Quick Start

### Option 1: Run Locally with Python

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the API:**
   ```bash
   uvicorn main:app --reload
   ```

3. **Access the API:**
   - API: http://localhost:8000
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

### Option 2: Run with Docker

1. **Build the Docker image:**
   ```bash
   docker build -t iris-prediction-api .
   ```

2. **Run the container:**
   ```bash
   docker run -d -p 8000:8000 --name iris-api iris-prediction-api
   ```

3. **Access the API:**
   - API: http://localhost:8000
   - Swagger UI: http://localhost:8000/docs

4. **Stop and remove:**
   ```bash
   docker stop iris-api
   docker rm iris-api
   ```

## API Endpoints

### 1. Health Check
**GET /** 

Returns API status and basic information.

**Response:**
```json
{
  "message": "ML API is running",
  "model": "Logistic Regression",
  "dataset": "Iris",
  "status": "healthy"
}
```

### 2. Make Prediction
**POST /predict**

Predicts iris species from flower measurements.

**Request Body:**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Response:**
```json
{
  "species": "setosa",
  "species_id": 0,
  "confidence": 0.98
}
```

## Testing the API

### Using curl:

```bash
# Health check
curl http://localhost:8000/

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### Using Python:

```python
import requests

# Health check
response = requests.get("http://localhost:8000/")
print(response.json())

# Make prediction
data = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
response = requests.post("http://localhost:8000/predict", json=data)
print(response.json())
```

### Using Swagger UI:

1. Open http://localhost:8000/docs in your browser
2. Click on any endpoint to expand it
3. Click "Try it out"
4. Enter parameters and click "Execute"

## Retraining the Model

To retrain the model from scratch:

```bash
python train.py
```

This will create a new `model.joblib` file.

## Model Details

- **Algorithm:** Logistic Regression
- **Dataset:** Iris (150 samples, 4 features, 3 classes)
- **Features:** 
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)
- **Target Classes:** setosa, versicolor, virginica
- **Accuracy:** ~97%

## Technologies Used

- **FastAPI** - Modern web framework for building APIs
- **Uvicorn** - ASGI server
- **Scikit-learn** - Machine learning library
- **Pydantic** - Data validation
- **Docker** - Containerization
- **Joblib** - Model serialization

## Deployment Options

### Deploy to Replit

1. Push code to GitHub
2. Go to https://replit.com
3. Click "Import from GitHub"
4. Select your repository
5. Click "Run"

### Deploy to Railway

1. Push code to GitHub
2. Go to https://railway.app
3. Click "New Project" → "Deploy from GitHub repo"
4. Select your repository
5. Railway will auto-detect Dockerfile and deploy

### Deploy to Render

1. Push code to GitHub
2. Go to https://render.com
3. Click "New" → "Web Service"
4. Connect GitHub and select repository
5. Choose "Docker" as environment
6. Click "Create Web Service"

## Environment Variables

For production deployment, you may want to add:

```bash
PORT=8000
HOST=0.0.0.0
WORKERS=4
```

## License

MIT License

## Author

Created for ML Practice Task 6 - FastAPI & Docker Deployment

---

**Made with  using FastAPI and Docker**
