import pandas as pd
import os
import sys

from src.exception import CustomException 
from src.utils import logging

RAW_FOLDER = "data/raw"

# Data Cleaning Functions

def load_and_clean_data(raw_folder: str, csv_filename: str, columns_map: dict, is_inventory: bool = False) -> pd.DataFrame:
    
    data_path = os.path.join(raw_folder, csv_filename)
    df = None
    
    try:
        df = pd.read_csv(data_path, parse_dates=['Date'], index_col='Date')
        df.index.name = None
        
        # Handle MultiIndex if necessary
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index(drop=False).set_index('Date')
            df.index.name = None

        if is_inventory:
            # For inventory, select columns directly
            df = df[list(columns_map.keys())]
        else:
            # For Oil/USDX, select and rename the single column
            original_col = list(columns_map.keys())[0]
            new_col = list(columns_map.values())[0]
            df = df[[original_col]].rename(columns={original_col: new_col})
            
        df.index.name = 'Date'
        logging.info(f"Loaded and cleaned {csv_filename}")
        return df

    except FileNotFoundError as e:
        logging.error(f"File not found for {csv_filename}: {e}")
        raise FileNotFoundError(f"File not found: {data_path}")
    except Exception as e:
        logging.error(f"An unexpected error occurred during cleaning {csv_filename}: {e}")
        raise e


# Merging and Imputation Function

def merge_and_impute(df_oil: pd.DataFrame, df_usdx: pd.DataFrame, df_inventory_original: pd.DataFrame) -> pd.DataFrame:
    """
    Merges all DataFrames, applies ffill, creates the EIA update flag, and handles initial NaNs.
    """
    logging.info("Starting data merging and imputation.")
    
    # Merge Crude Oil and USDX
    df_merged = df_oil.join(df_usdx, how='inner')

    # Merge EIA Inventory 
    df_final = df_merged.join(df_inventory_original, how='left')

    # FFILL Imputation for Inventory 
    df_final['EIA_Inventory'].fillna(method='ffill', inplace=True)
    df_final['Inventory_Change'].fillna(method='ffill', inplace=True) 

    # EIA Update Flag (Crucial for handling stale ffilled data)
    df_final['EIA_Updated'] = df_inventory_original['Inventory_Change'].notna().astype(int)
    df_final['EIA_Updated'].fillna(method='ffill', inplace=True)
    
    df_final.dropna(inplace=True) 

    logging.info(f"Merging and imputation complete. Shape: {df_final.shape}")
    return df_final


# Feature Engineering Function

def create_features(df_final: pd.DataFrame) -> pd.DataFrame:
    
    logging.info("Starting feature engineering.")
    
    # Target Variable: Next day's price (t+1)
    df_final['Target'] = df_final['Crude_Oil_Close'].shift(-1)
    
    # Lagged Features: Model Memory 
    lags = [1, 7, 30] 
    for lag in lags:
        df_final[f'Crude_Lag_{lag}'] = df_final['Crude_Oil_Close'].shift(lag)
        df_final[f'USDX_Lag_{lag}'] = df_final['usdx_Close'].shift(lag)
    
    # Rolling Mean Features 
    df_final['Crude_MA_7'] = df_final['Crude_Oil_Close'].rolling(window=7).mean()
    df_final['Crude_MA_30'] = df_final['Crude_Oil_Close'].rolling(window=30).mean()

    df_final.dropna(inplace=True) 

    logging.info(f"Feature engineering complete. Final Shape: {df_final.shape}")
    return df_final



def get_final_features(raw_folder: str = RAW_FOLDER) -> pd.DataFrame:
    
    try:
        logging.info("Starting the complete feature pipeline.")
        
        df_oil = load_and_clean_data(
            raw_folder, "commodity_prices.csv", {'Close': 'Crude_Oil_Close'}
        )
        df_usdx = load_and_clean_data(
            raw_folder, "usdx.csv", {'Close': 'usdx_Close'}
        )
        df_inventory_original = load_and_clean_data(
            raw_folder, "eia_inventory.csv", 
            {'EIA_Inventory': 'EIA_Inventory', 'Inventory_Change': 'Inventory_Change'}, 
            is_inventory=True
        )
        
        # Merge and Impute Data
        df_final_merged = merge_and_impute(df_oil, df_usdx, df_inventory_original)
        
        df_features = create_features(df_final_merged)
        
        logging.info("Feature pipeline successfully completed.")
        return df_features

    except Exception as e:
        logging.error(f"Error in feature pipeline: {e}")
        raise CustomException(e, sys)
        

if __name__ == "__main__":
    
    try:
    
        final_df = get_final_features()

        print(final_df.head(3))
        final_df.to_csv('df_final_for_api.csv', index=False)

    except (FileNotFoundError, CustomException) as e:
        print(f"\n Pipeline Failed. Error: {e}")
        