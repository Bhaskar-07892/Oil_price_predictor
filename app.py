import os
import random
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Dict, Any

# --- 1. FastAPI Setup ---
app = FastAPI(title="Crude Oil Price Predictor API", version="1.0.0")

# Mount the static directory to serve index.html (Assuming index.html is at 'static/index.html')
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- 2. Model and Scaler Loading ---

MODEL_PATH = 'best_oil_predictorl.pkl' # <-- PATH ADJUSTMENT HERE
SCALER_PATH = 'scaler.pkl' # <-- PATH ADJUSTMENT HERE

model = None
scaler = None

try:
    # Attempt to load the model using the adjusted path
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"INFO: Successfully loaded model from {MODEL_PATH}")
    
    # Attempt to load the scaler using the adjusted path
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print(f"INFO: Successfully loaded scaler from {SCALER_PATH}")
        
except FileNotFoundError:
    # This block executes if you forget to include the .pkl files in your Git push
    print("FATAL ERROR: model.pkl or scaler.pkl not found. Prediction will fail.")
    # To prevent immediate crash, we use mock placeholders, but the real prediction will fail.
    class Dummy:
        def predict(self, df): return [float('nan')]
        def transform(self, df): return df
        feature_names_in_ = ['Crude_Oil_Close', 'usdx_Close', 'EIA_Inventory', 'Inventory_Change', 
                             'EIA_Updated', 'Crude_Lag_1', 'USDX_Lag_1', 'Crude_Lag_7', 
                             'USDX_Lag_7', 'Crude_Lag_30', 'USDX_Lag_30', 'Crude_MA_7', 'Crude_MA_30']
    model = Dummy()
    scaler = Dummy()
except Exception as e:
    print(f"FATAL ERROR: Failed to load model or scaler due to an unknown issue: {e}")
    
# Define the exact feature columns the model expects
MODEL_FEATURES = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else []


# --- 3. Pydantic Input Schema ---
class OilFeatures(BaseModel):
    """Schema for the 13 required input features."""
    Crude_Oil_Close: float = Field(..., description="The current Crude Oil closing price.")
    usdx_Close: float = Field(..., description="The current USDX closing price.")
    EIA_Inventory: float = Field(..., description="EIA Weekly Oil Inventory (million barrels).")
    Inventory_Change: float = Field(..., description="Change in EIA Inventory from previous week.")
    EIA_Updated: float = Field(..., description="Boolean (1.0 or 0.0) if EIA data was updated.")
    Crude_Lag_1: float = Field(..., description="Crude price from 1 day ago.")
    USDX_Lag_1: float = Field(..., description="USDX price from 1 day ago.")
    Crude_Lag_7: float = Field(..., description="Crude price from 7 days ago.")
    USDX_Lag_7: float = Field(..., description="USDX price from 7 days ago.")
    Crude_Lag_30: float = Field(..., description="Crude price from 30 days ago.")
    USDX_Lag_30: float = Field(..., description="USDX price from 30 days ago.")
    Crude_MA_7: float = Field(..., description="7-Day Moving Average of Crude price.")
    Crude_MA_30: float = Field(..., description="30-Day Moving Average of Crude price.")

# --- 4. Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serves the main frontend application."""
    file_path = "static/index.html"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="index.html not found in static directory.")
        
    with open(file_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.get("/features/{date_str}")
async def get_historical_features(date_str: str) -> Dict[str, Any]:
    """
    MOCK LOGIC: Fetches historical features for a given date for auto-filling the form.
    
    You must replace this Mock Data logic with actual CSV/DB lookup 
    (e.g., loading 'df_final_for_api.csv' and filtering by date).
    """
    # Mock data generation based on date_str
    date_seed = sum(ord(c) for c in date_str if c.isdigit()) 
    random.seed(date_seed)
    
    base_crude = 75.0 + (date_seed % 10) * 0.8
    base_usdx = 96.0 + (date_seed % 5) * 0.6
    
    mock_features = {
        "Crude_Oil_Close": round(base_crude + random.uniform(-1, 1), 2),
        "usdx_Close": round(base_usdx + random.uniform(-0.5, 0.5), 2),
        "EIA_Inventory": round(450.0 + random.uniform(-5, 5), 1),
        "Inventory_Change": round(random.uniform(-4, 4), 1),
        "EIA_Updated": 1.0 if date_str.endswith('-08') else 0.0,
        "Crude_Lag_1": round(base_crude + random.uniform(-0.5, 0.5), 2),
        "USDX_Lag_1": round(base_usdx + random.uniform(-0.3, 0.3), 2),
        "Crude_Lag_7": round(base_crude + random.uniform(-2, 2), 2),
        "USDX_Lag_7": round(base_usdx + random.uniform(-1, 1), 2),
        "Crude_Lag_30": round(base_crude - 5.0 + random.uniform(-3, 3), 2),
        "USDX_Lag_30": round(base_usdx - 2.0 + random.uniform(-1, 1), 2),
        "Crude_MA_7": round(base_crude + random.uniform(-0.5, 0.5), 2),
        "Crude_MA_30": round(base_crude - 2.0 + random.uniform(-1, 1), 2),
    }

    if date_str == "2024-01-01":
        raise HTTPException(status_code=404, detail=f"No data found for {date_str}. Try 2025-10-08.")

    return mock_features


@app.post("/predict")
def predict_price(features: OilFeatures):
    """
    Receives 13 features and returns a predicted crude oil price using the loaded model/scaler.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or Scaler not loaded. Check server logs for missing .pkl files.")
        
    try:
        # 1. Convert Pydantic model to a dictionary, then to a DataFrame
        input_data = features.dict()
        input_df = pd.DataFrame([input_data])
        
        # 2. Select columns to match the model's expected feature order
        if not MODEL_FEATURES:
             raise Exception("Model features list is empty. Model loading may have failed silently.")
             
        input_df = input_df[MODEL_FEATURES]
        
        # 3. Scale the data (This is CRITICAL for deterministic and correct prediction)
        input_scaled = scaler.transform(input_df) 
        
        # 4. Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # 5. Return prediction
        return {"predicted_price": round(float(prediction), 4)}

    except Exception as e:
        print(f"Prediction Pipeline Error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {e}. Check if the loaded model/scaler matches the input features.")
