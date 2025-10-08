import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import os
import sys
import requests

from src.exception import CustomException
from src.utils import logging


def download_financial_data (ticker='CL=F' ,  start=None, end=None) :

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

        # save data into csv file

        raw_data_folder = "data/raw"
        os.makedirs(raw_data_folder, exist_ok=True) 
        # CSV file path
        commodity_csv_path = os.path.join(raw_data_folder, "commodity_prices.csv")

        df_oil_finance.to_csv(commodity_csv_path, index=False)

        logging.info(f"Data saved successfully at {commodity_csv_path}")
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

        # save data into csv

        raw_data_folder = 'data/raw' 
        os.makedirs(raw_data_folder , exist_ok=True)

        usdx_path = os.path.join(raw_data_folder , 'usdx.csv')

        df_usdx.to_csv(usdx_path, index=False)

        logging.info(f"Data saved successfully at {usdx_path}")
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

        # Save CSV
        os.makedirs('data/raw', exist_ok=True)
        inventory_csv_path = os.path.join('data/raw', 'eia_inventory.csv')
        df_weekly.to_csv(inventory_csv_path, index=False)

        logging.info(f"EIA Inventory data (weekly) saved at {inventory_csv_path}")
        return df_weekly

    except requests.exceptions.HTTPError as http_err:
        logging.error(f"HTTP error occurred: {http_err}")
        
        if '500 Server Error' in str(http_err):
            logging.error("Likely due to overly restrictive URL query. Check EIA documentation.")
        raise CustomException(http_err, sys)
    except Exception as e:
        logging.error(f"Error fetching EIA Inventory data: {e}")
        raise CustomException(e, sys)



# -------------------------------------------------------------------------------------


if __name__ == "__main__":
    df1 = download_financial_data()
    if df1 is not None:
        print(df1.head())

    df2 = usdx_csv()
    if df2 is not None:
        print(df2.head())

    API_KEY = "HOQo6YQ2UNAFV9FZmUCkwXHSjpC5Yd4oACNZpz2W"  
    try:
        df3 = fetch_eia_inventory(API_KEY)
        print(df3.head())
    except Exception as e:
        print(e)


#  python -m src.data_loader  