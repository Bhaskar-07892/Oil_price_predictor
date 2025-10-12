import numpy as np
import pandas as pd
import pickle
from fastapi import HTTPException
from pydantic import BaseModel

try:
    with open('best_oil_predictor.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    print("WARNING: Model or Scaler file not found. Prediction will fail.")
    model = None
    scaler = None

FEATURE_ORDER = [
    'Crude_Oil_Close', 'usdx_Close', 'EIA_Inventory', 'Inventory_Change', 'EIA_Updated', 
    'Crude_Lag_1', 'USDX_Lag_1', 'Crude_Lag_7', 'USDX_Lag_7', 
    'Crude_Lag_30', 'USDX_Lag_30', 'Crude_MA_7', 'Crude_MA_30'
]

# prediction_pipeline.py

# --------------------------------------------------------------------------------
# Historical Data Lookup Function

def get_historical_features(date_str: str) -> dict:
    
    EXPECTED_DATE_COLUMN_NAME = 'Date' 

    try:
        
        df = pd.read_csv('df_final_for_api.csv', index_col=0, parse_dates=True)
        
        df.index.name = EXPECTED_DATE_COLUMN_NAME
        
        df.reset_index(inplace=True) 

        target_date = pd.to_datetime(date_str)
        
        row = df[df[EXPECTED_DATE_COLUMN_NAME] == target_date]
        
        if row.empty:
            return None
        
        # Extract features
        features_data = row[FEATURE_ORDER].iloc[0].to_dict()
        
        # Ensure all values are float for API consistency
        return {k: float(v) for k, v in features_data.items()}
        
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Data source (df_final_for_api.csv) not found.")
    except Exception as e:
        # This will catch any other error during loading/processing
        raise HTTPException(status_code=500, detail=f"Error reading historical data: {e}")



# --------------------------------------------------------------------------------
# Prediction Function

def predict_oil_price(input_data: dict) -> float:
    
    if model is None or scaler is None:
        return np.nan 

    try:
        data_array = np.array([input_data[feature] for feature in FEATURE_ORDER]).reshape(1, -1)
    except KeyError as e:
        raise ValueError(f"Missing feature in input data: {e}")

    scaled_data = scaler.transform(data_array)
    
    prediction = model.predict(scaled_data)
    
    return float(prediction[0])