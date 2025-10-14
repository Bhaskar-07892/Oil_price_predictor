import pandas as pd
import numpy as np
import pickle
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import random

# --- 1. FastAPI Setup ---
app = FastAPI(title="Crude Oil Price Predictor API")

# Mount static files (like index.html)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Helper to serve the main HTML file
@app.get("/")
async def serve_frontend():
    """Serves the main HTML file."""
    try:
        # Assumes index.html is inside the 'static' folder
        with open(os.path.join("static", "index.html"), "r") as f:
            return f.read()
    except FileNotFoundError:
        # Handle case where index.html is missing
        raise HTTPException(status_code=404, detail="index.html not found in static folder.")

# --- 2. Model and Scaler Loading ---

# Define potential paths for robustness
MODEL_PATHS = ['best_oil_predictor.pkl', 'assets/best_oil_predictor.pkl']
SCALER_PATHS = ['scaler.pkl', 'assets/scaler.pkl']

model = None
scaler = None
model_loaded = False

def load_pkl_file(paths):
    """Attempts to load a pickle file from a list of potential paths."""
    for path in paths:
        try:
            with open(path, 'rb') as f:
                print(f"INFO: Successfully loaded file from {path}")
                return pickle.load(f)
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"ERROR: Failed to load file from {path}. Reason: {e}")
            continue
    return None

# Attempt to load the model and scaler
model = load_pkl_file(MODEL_PATHS)
scaler = load_pkl_file(SCALER_PATHS)

if model and scaler:
    model_loaded = True
    print("INFO: Model and Scaler loaded successfully. Prediction is active.")
else:
    # Fallback/Dummy logic if loading failed
    print("FATAL ERROR: model or scaler not found in any specified path. Prediction will use dummy data.")

# --- 3. Pydantic Model for Input Validation ---
class OilFeatures(BaseModel):
    # This must strictly match the 13 features used in training
        Crude_Oil_Close : float
        usdx_Close:float
        EIA_Inventory:float
        Inventory_Change: float
        EIA_Updated: float
        Crude_Lag_1: float
        USDX_Lag_1: float 
        Crude_Lag_7: float
        USDX_Lag_7:float
        Crude_Lag_30: float
        USDX_Lag_30: float
        Crude_MA_7:float
        Crude_MA_30:float
    
    # Note: 'Target' is explicitly omitted here
# --- 4. Prediction Endpoint ---
@app.post("/predict")
def predict_price(features: OilFeatures):
    """Accepts 13 features and returns the predicted crude oil price."""
    
    # 1. Convert features Pydantic model to a dictionary, then to a DataFrame
    input_data = features.dict()
    input_df = pd.DataFrame([input_data])
    
    # Ensure all columns are floats
    input_df = input_df.astype(float)
    
    # 2. Check for missing columns (Should only happen if Pydantic model is wrong)
    if input_df.empty or len(input_df.columns) != 13:
        raise HTTPException(
            status_code=400,
            detail="Input data format error: Expected exactly 13 features."
        )

    # 3. Handle model loading failure gracefully
    if not model_loaded:
        # Dummy result if model failed to load
        base_price = input_df['Previous_Day_Price'].iloc[0] * (1 + (random.random() - 0.5) * 0.02)
        print("Prediction Pipeline Error: Model features list is empty. Model loading may have failed silently.")
        return {"predicted_price": round(base_price, 2)}

    # 4. Scaling the data
    try:
        scaled_data = scaler.transform(input_df)
    except Exception as e:
        print(f"Scaling Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Error during data scaling. Check if the scaler was trained on the correct feature order."
        )

    # 5. Make prediction
    try:
        prediction_scaled = model.predict(scaled_data)
        
        # NOTE: Model prediction is typically done on scaled data. If your model output is scaled,
        # you need to inverse transform the output. Assuming the model output is the price itself
        # for simplicity here. If you used inverse_transform, add it here.
        
        predicted_value = prediction_scaled[0]
        
    except Exception as e:
        print(f"Model Prediction Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Error during model prediction. Check model integrity."
        )

    # 6. Return result
    return {"predicted_price": round(float(predicted_value), 2)}

# --- 5. Features Endpoint (for Autopopulation) ---
# Assuming you have a CSV or some data source for historical values
@app.get("/features/{date_str}")
def get_historical_features(date_str: str):
    """Returns mock historical feature values for the given date (YYYY-MM-DD)."""
    # NOTE: Since we don't have your actual historical data, we return mocked, but realistic, data.
    
    # Use a fixed seed based on the date to ensure consistent results for the same date
    random.seed(hash(date_str) % 10000)
    
    # Base values (approximate real-world ranges)
    base_values = {
        'Crude_Oil_Close': 80.5,
        'usdx_Close': 98.7,
        'EIA_Inventory': 455.2,
        'Inventory_Change': -3.1,
        'EIA_Updated': 1.0,
        'Crude_Lag_1': 80.2,
        'USDX_Lag_1': 98.5,
        'Crude_Lag_7': 79.8,
        'USDX_Lag_7': 99.0,
        'Crude_Lag_30': 75.5,
        'USDX_Lag_30': 97.0,
        'Crude_MA_7': 80.15,
        'Crude_MA_30': 77.50
    }
    
    # Add random fluctuation (up to 1-2%) for realism
    mock_features = {
        key: round(val * (1 + (random.random() - 0.5) * 0.02), 4) 
        for key, val in base_values.items()
    }
    
    # Ensure EIA_Updated is either 0 or 1, as it's a binary feature
    mock_features['EIA_Updated'] = 1.0 if (hash(date_str) % 2) == 0 else 0.0

    return mock_features
