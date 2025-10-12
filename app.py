from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from prediction_pipeline import predict_oil_price, get_historical_features 
import numpy as np
import logging

# Create FastAPI app instance
app = FastAPI(
    title="Crude Oil Price Predictor API",
    description="API for prediction and historical feature lookup.",
    version="1.0.0"
)

# CORS Middleware (all origins are allowed )
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,             
    allow_credentials=True,            
    allow_methods=["*"],               
    allow_headers=["*"],               
)

# Data Model (Pydantic)
class OilFeatures(BaseModel):
    Crude_Oil_Close: float
    usdx_Close: float
    EIA_Inventory: float
    Inventory_Change: float
    EIA_Updated: float
    Crude_Lag_1: float
    USDX_Lag_1: float
    Crude_Lag_7: float
    USDX_Lag_7: float
    Crude_Lag_30: float
    USDX_Lag_30: float
    Crude_MA_7: float
    Crude_MA_30: float

# --------------------------------------------------------------------------------
# GET Endpoints 

@app.get("/features/{date_str}")
def get_features_by_date(date_str: str):
    
    logging.info(f"Attempting to fetch historical data for date: {date_str}")
    
    features = get_historical_features(date_str)
    
    if features is None:
        logging.warning(f"No data found for date: {date_str}")
        raise HTTPException(status_code=404, detail=f"No historical data found for date {date_str}.")
    
    logging.info(f"Successfully fetched features for {date_str}")
    return OilFeatures(**features) # Pydantic validation and return

# --------------------------------------------------------------------------------
# Home and Prediction Endpoints

@app.get("/")
def home():
    """Simple health check endpoint."""
    return {"message": "Crude Oil Price Predictor API is running."}

@app.post("/predict")
def predict(features: OilFeatures):
    """Accepts 13 features and returns the predicted crude oil price."""
    
    try:
        input_data = features.model_dump()
        predicted_price = predict_oil_price(input_data)
        
        if np.isnan(predicted_price):
            raise ValueError("Prediction function returned an error (NaN). Check logs.")
        
        logging.info(f"Prediction successful. Price: {predicted_price:.2f}")

        return {
            "predicted_price": round(predicted_price, 2),
            "model_used": "Linear Regressor"
        }
    
    except Exception as e:
        logging.error(f"Prediction API Error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed due to server error: {e}")

# Uvicorn run command: uvicorn app:app --reload --port 8000