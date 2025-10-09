import pandas as pd
import os
import sys

from src.exception import CustomException
from src.utils import logging



# Data Cleaning and Loading 

RAW_FOLDER = "data/raw" 

# Fix and clean oil csv 
try:
    oil_csv_path = os.path.join(RAW_FOLDER, "commodity_prices.csv")
    df_oil = pd.read_csv(oil_csv_path, parse_dates=['Date'], index_col='Date')
    df_oil.index.name = None
    if isinstance(df_oil.index, pd.MultiIndex):
        df_oil = df_oil.reset_index(drop=False).set_index('Date')
        df_oil.index.name = None
    df_oil = df_oil[['Close']]
    df_oil.rename(columns={'Close': 'Crude_Oil_Close'}, inplace=True)
    df_oil.index.name = 'Date'
except FileNotFoundError as e:
    logging.error(f"Oil file not found: {e}")
    


# Fix and clean USDX csv 
try:
    usdx_path = os.path.join(RAW_FOLDER, "usdx.csv")
    df_usdx = pd.read_csv(usdx_path, parse_dates=['Date'], index_col='Date')
    df_usdx.index.name = None 
    if isinstance(df_usdx.index, pd.MultiIndex):
        df_usdx = df_usdx.reset_index(drop=False).set_index('Date')
        df_usdx.index.name = None
    df_usdx = df_usdx[['Close']]
    df_usdx.rename(columns={'Close': 'usdx_Close'}, inplace=True)
    df_usdx.index.name = 'Date'
except FileNotFoundError as e:
    logging.error(f"USDX file not found: {e}")
    

# Fix and clean Inventory csv 
try:
    inventory_path = os.path.join(RAW_FOLDER, "eia_inventory.csv")
    df_inventory_original = pd.read_csv(inventory_path, parse_dates=['Date'], index_col='Date')
    df_inventory_original.index.name = None 
    if isinstance(df_inventory_original.index, pd.MultiIndex):
        df_inventory_original = df_inventory_original.reset_index(drop=False).set_index('Date')
        df_inventory_original.index.name = None
    df_inventory_original = df_inventory_original[['EIA_Inventory', 'Inventory_Change']] 
    df_inventory_original.index.name = 'Date' 
except FileNotFoundError as e:
    logging.error(f"Inventory file not found: {e}")


# Data Merging and Imputation 

new_df = df_oil.join(df_usdx, how='inner')
df_final = new_df.join(df_inventory_original, how='left')

# Filling null value
df_final['EIA_Inventory'].fillna(method='ffill', inplace=True)
df_final['Inventory_Change'].fillna(method='ffill', inplace=True) 

# Create a flag for real or ffill value
df_final['EIA_Updated'] = df_inventory_original['Inventory_Change'].notna().astype(int)
df_final['EIA_Updated'].fillna(method='ffill', inplace=True)

df_final.dropna(inplace=True) 


# Feature Engineering 

# Target Variable: Next day's price (t+1)
df_final['Target'] = df_final['Crude_Oil_Close'].shift(-1)
logging.info("Target Variable 'Target' created.")

# Lagged Features: Model Memory (1, 7, 30 days)
lags = [1, 7, 30] 
for lag in lags:
    df_final[f'Crude_Lag_{lag}'] = df_final['Crude_Oil_Close'].shift(lag)
    df_final[f'USDX_Lag_{lag}'] = df_final['usdx_Close'].shift(lag)
logging.info("Lagged Features created.")

# 3. Rolling Mean Features
df_final['Crude_MA_7'] = df_final['Crude_Oil_Close'].rolling(window=7).mean()
df_final['Crude_MA_30'] = df_final['Crude_Oil_Close'].rolling(window=30).mean()
logging.info("Rolling Mean Features created.")

df_final.dropna(inplace=True) 

print(df_final.head(3))