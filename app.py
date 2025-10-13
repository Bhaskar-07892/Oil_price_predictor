import pickle
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pathlib import Path
import numpy as np

# --- FastAPI App Initialization ---
app = FastAPI(title="Oil Price Predictor API")


app.mount("/static", StaticFiles(directory="static"), name="static")

try:
    print("LOG: Attempting to load model and data files...")
    
    model = pickle.load(open('best_oil_predictor.pkl', 'rb'))
    print("LOG: Model loaded successfully.") 
    
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    print("LOG: Scaler loaded successfully.") 
    
    df_features = pd.read_parquet('df_final_for_api.parquet') 
    print("LOG: DataFrame loaded successfully.") 
    
    EXPECTED_FEATURES = df_features.columns.tolist()

    print("LOG: Application setup complete. Server should be ready now.")

except FileNotFoundError as e:
    
    print(f"FATAL ERROR: A required file was not found: {e}")
    raise 
except Exception as e:
    print(f"FATAL ERROR DURING STARTUP: {e}")
    raise

# --- API ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def read_root():
    
    html_file = Path("static/index.html")
    if html_file.is_file():
        
        return html_file.read_text()
    else:
        return "<h1>404: Webpage Not Found</h1><p>The index.html file is missing from the static folder. Please ensure the path is correct.</p>"


@app.post("/predict")
async def predict_oil_price(request: Request):

    try:
        data = await request.json()
        input_data = pd.DataFrame([data])
        

        input_data = input_data.reindex(columns=EXPECTED_FEATURES, fill_value=0)
        
        scaled_data = scaler.transform(input_data)
        
        prediction = model.predict(scaled_data)

        return {"predicted_price": float(prediction[0])}

    except Exception as e:
        print(f"Prediction Error: {e}")
        return {"error": str(e), "message": "Prediction failed due to internal error. Check input format."}

# --- HEALTH CHECK ---
@app.get("/health")
def health_check():

    return {"status": "ok"}
