import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import os
import sys
import requests

from src.exception import CustomException
from src.utils import logging


def download_financial_data (ticker='CL=F' , start=None, end=None) :

    if end is None :
        end = datetime.today().date()

    if start is None :
        start = end - timedelta (days=365*12)

    try :
        df_oil_finance = yf.download(tickers=ticker , start=start , end=end)
        df_oil_finance = pd.DataFrame(df_oil_finance)

        df_oil_finance.columns = df_oil_finance.columns.get_level_values(0)

        df_oil_finance.reset_index(inplace=True)
        df_oil_finance.rename(columns={'index':'Date'}, inplace=True)

        return df_oil_finance

    except Exception as e:
        logging.error(f"Error downloading or saving data for ticker {ticker}: {e}")
        raise CustomException(e , sys)

# --------------------------------------------------------------------------------------


def usdx_csv (ticker = 'DX-Y.NYB' , start = None , end = None): 

    if end is None :
        end = datetime.today().date()

    if start is None :
        start = end - timedelta (days=365*12)

    try :
        df_usdx = yf.download(tickers=ticker , start=start , end = end)
        df_usdx = pd.DataFrame(df_usdx)

        df_usdx.columns = df_usdx.columns.get_level_values(0)
        df_usdx.reset_index(inplace = True)
        df_usdx.rename(columns={'index':'Date'}, inplace=True)

        raw_data_folder = 'data/raw' 
        usdx_path = os.path.join(raw_data_folder , 'usdx.csv')

        
        
        logging.info(f"Data saved successfully at {usdx_path} (via save_data)")
        return df_usdx

    except Exception as e:
        logging.error(f"Error downloading or saving data for ticker {ticker}: {e}")
        raise CustomException(e , sys)



# ---------------------------------------------------------------------------------------


def fetch_eia_inventory(api_key):
    
    try:
        url = f"https://api.eia.gov/v2/seriesid/PET.WCESTUS1.W?api_key={api_key}"  
        
        response = requests.get(url)
        response.raise_for_status() 
        data = response.json()
        
        if 'response' not in data or 'data' not in data['response']:
            logging.error(f"EIA API V2 response invalid or structure unexpected: {data}")
            raise ValueError("EIA API V2 response structure invalid.")

        series_data = data['response']['data']
        
        df = pd.DataFrame(series_data)
        df = df[['period', 'value']].rename(columns={'period': 'Date', 'value': 'EIA_Inventory'})

        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        df.sort_index(inplace=True)
        
        df['Inventory_Change'] = df['EIA_Inventory'].diff()
        
        df_weekly = df.dropna().reset_index()

        return df_weekly

    except requests.exceptions.HTTPError as http_err:
        logging.error(f"HTTP error occurred: {http_err}")
        
        if '500 Server Error' in str(http_err):
            logging.error("Likely due to overly restrictive URL query. Check EIA documentation.")
        raise CustomException(http_err, sys)
    except Exception as e:
        logging.error(f"Error fetching EIA Inventory data: {e}")
        raise CustomException(e, sys)



#---------------------------------------------------------------------------------------


def save_data(df: pd.DataFrame, file_path: str, index: bool = False):
    
    try:
        directory = os.path.dirname(file_path)
        
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            logging.info(f"Created directory: {directory}")
            print(f"Created directory: {directory}")

        df.to_csv(file_path, index=index)
        
        logging.info(f"Data saved successfully at {file_path}")
        print(f"Data saved successfully at {file_path}")

    except Exception as e:
        logging.error(f"Error saving data to {file_path}: {e}")
        raise CustomException(e, sys)
        


# -------------------------------------------------------------------------------------


if __name__ == "__main__":
    RAW_FOLDER = "data/raw"

    # Crude Oil Data 
    df1 = download_financial_data()
    commodity_path = os.path.join(RAW_FOLDER, "commodity_prices.csv")
    if df1 is not None:
        save_data(df1, commodity_path, index=False)
        print(f"Crude Oil data saved to {commodity_path}")

    # USDX Data 
    df2 = usdx_csv()
    usdx_path = os.path.join(RAW_FOLDER, 'usdx.csv')
    if df2 is not None:
        save_data(df2, usdx_path, index=False)
        print(f"USDX data saved to {usdx_path}")

    # EIA Inventory Data 
    API_KEY = "HOQo6YQ2UNAFV9FZmUCkwXHSjpC5Yd4oACNZpz2W" 
    
    inventory_path = os.path.join(RAW_FOLDER, 'eia_inventory.csv')
    
    try:
        logging.info("Starting EIA Inventory data download...")
        
        df3 = fetch_eia_inventory(API_KEY) 

        if df3 is not None:
            save_data(df3, inventory_path, index=False)
            print(f"EIA Inventory data successfully saved to {inventory_path}")
        
    except Exception as e:
        print(f"EIA Error: {e}")

#  python -m src.data_loader  