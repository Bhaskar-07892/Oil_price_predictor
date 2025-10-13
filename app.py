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
# Initialize the FastAPI application
app = FastAPI(title="Crude Oil Price Predictor API", version="1.0.0")

# Mount the static directory to serve index.html and other static assets
# Assuming index.html is located at 'static/index.html'
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- 2. Mock Model and Scaler Loading ---

# CRITICAL: In a real application, you must load your actual trained model and scaler.
# We use mock objects here because the actual .pkl files are not provided.
# You need to replace this section with your actual loading logic.

try:
    # Attempt to load the real model and scaler
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("INFO: Successfully loaded model.pkl")
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("INFO: Successfully loaded scaler.pkl")
        
except FileNotFoundError:
    print("WARNING: model.pkl or scaler.pkl not found. Using MockModel for development.")
    
    # Mock Model/Scaler implementation if real files are missing
    class MockScaler:
        """Mocks a standard scaler for demonstration."""
        def transform(self, df):
            # In a real scenario, this would apply your stored scaling rules
            # Here, we just return the data as is.
            return df

    class MockModel:
        """Mocks a trained machine learning model."""
        def __init__(self):
            # The model was trained on 13 features
            self.feature_names_in_ = [
                'Crude_Oil_Close', 'usdx_Close', 'EIA_Inventory', 'Inventory_Change', 
                'EIA_Updated', 'Crude_Lag_1', 'USDX_Lag_1', 'Crude_Lag_7', 
                'USDX_Lag_7', 'Crude_Lag_30', 'USDX_Lag_30', 'Crude_MA_7', 'Crude_MA_30'
            ]
            
        def predict(self, df):
            # Simple mock prediction logic:
            # Predicts a price slightly higher than the current 'Crude_Oil_Close'
            close_price = df['Crude_Oil_Close'].iloc[0]
            # Add a random fluctuation for realism
            fluctuation = random.uniform(-0.5, 1.5)
            predicted_price = close_price * 1.01 + fluctuation 
            return [predicted_price]

    model = MockModel()
    scaler = MockScaler()
    

# Define the exact feature columns the model expects
MODEL_FEATURES = model.feature_names_in_

# --- 3. Pydantic Input Schema ---
# CRITICAL FIX: Ensure 'Target' is NOT included here, as it's the output, not an input.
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
    # This serves the index.html from the static folder
    file_path = "static/index.html"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="index.html not found in static directory.")
        
    with open(file_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.get("/features/{date_str}")
async def get_historical_features(date_str: str) -> Dict[str, Any]:
    """
    Fetches historical features for a given date for auto-filling the form.
    
    CRITICAL: You must replace this Mock Data logic with actual CSV/DB lookup.
    """
    # Mock data for demonstration, matching the feature structure
    # The date_str is used just to show different values based on the date
    date_seed = sum(ord(c) for c in date_str if c.isdigit()) 
    random.seed(date_seed)
    
    # We will pretend the base price is related to the date_seed
    base_crude = 75.0 + (date_seed % 10) * 0.8
    base_usdx = 96.0 + (date_seed % 5) * 0.6
    
    mock_features = {
        "Crude_Oil_Close": base_crude + random.uniform(-1, 1),
        "usdx_Close": base_usdx + random.uniform(-0.5, 0.5),
        "EIA_Inventory": 450.0 + random.uniform(-5, 5),
        "Inventory_Change": random.uniform(-4, 4),
        # EIA_Updated is often 0 or 1. Let's make it 1 on the 8th of the month.
        "EIA_Updated": 1.0 if date_str.endswith('-08') else 0.0,
        "Crude_Lag_1": base_crude + random.uniform(-0.5, 0.5),
        "USDX_Lag_1": base_usdx + random.uniform(-0.3, 0.3),
        "Crude_Lag_7": base_crude + random.uniform(-2, 2),
        "USDX_Lag_7": base_usdx + random.uniform(-1, 1),
        "Crude_Lag_30": base_crude - 5.0 + random.uniform(-3, 3),
        "USDX_Lag_30": base_usdx - 2.0 + random.uniform(-1, 1),
        "Crude_MA_7": base_crude + random.uniform(-0.5, 0.5),
        "Crude_MA_30": base_crude - 2.0 + random.uniform(-1, 1),
    }

    if date_str == "2024-01-01":
        raise HTTPException(status_code=404, detail=f"No data found for {date_str}. Try 2025-10-08.")

    return mock_features


@app.post("/predict")
def predict_price(features: OilFeatures):
    """
    Receives 13 features and returns a predicted crude oil price.
    This endpoint implements the CRITICAL FIX for the 'Target' error.
    """
    try:
        # 1. Convert Pydantic model to a dictionary, then to a DataFrame
        input_data = features.dict()
        input_df = pd.DataFrame([input_data])
        
        # 2. Re-order and select columns to match the model's expected feature order
        # This fixes potential issues with order/extra columns
        input_df = input_df[MODEL_FEATURES]
        
        # 3. Scale the data (CRITICAL if your model was trained on scaled data)
        # input_scaled = scaler.transform(input_df)
        
        # 4. Make prediction
        # Use the unscaled DataFrame for the mock model
        prediction = model.predict(input_df)[0]
        
        # 5. Return prediction. We round it for clean presentation.
        return {"predicted_price": round(float(prediction), 4)}

    except KeyError as e:
        # This catches if a required feature is missing or misnamed
        print(f"Prediction Error: Missing required feature {e}")
        raise HTTPException(status_code=422, detail=f"Missing required input feature: {e}. Check frontend keys.")
    except Exception as e:
        # Catch any other internal model or data processing errors
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {e}. Check model integrity.")
