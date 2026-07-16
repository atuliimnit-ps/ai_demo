from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib, numpy as np, pandas as pd

app = FastAPI()

# ← This is the fix — allows browser requests from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model    = joblib.load('failure_model.pkl')
scaler   = joblib.load('scaler.pkl')
FEATURES = joblib.load('feature_names.pkl')

class SensorReading(BaseModel):
    air_temp:     float
    process_temp: float
    rpm:          float
    torque:       float
    tool_wear:    float

@app.post("/predict")
def predict(reading: SensorReading):
    temp_diff = reading.process_temp - reading.air_temp
    power     = reading.torque * reading.rpm
    wear_rate = reading.tool_wear / (reading.rpm + 1)

    data = pd.DataFrame([[
        reading.air_temp, reading.process_temp, reading.rpm,
        reading.torque, reading.tool_wear,
        temp_diff, power, wear_rate
    ]], columns=FEATURES)

    scaled = scaler.transform(data)
    pred   = model.predict(scaled)[0]
    prob   = model.predict_proba(scaled)[0][1]

    return {
        "failure":     bool(pred == 1),
        "probability": round(float(prob), 4),
        "status":      "FAILURE DETECTED" if pred == 1 else "Normal Operation"
    }

@app.get("/health")
def health():
    return {"status": "ok"}