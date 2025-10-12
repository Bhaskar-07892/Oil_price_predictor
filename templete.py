import os
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s'
)

list_of_files = [
    "src/__init__.py",
    "src/data_loader.py", 
    "src/feature.py", 
    "src/exception.py", 
    "src/validation.py", 
    "src/utils.py", 
    "src/modeling.py", 
    "data/raw/commodity_prices.csv",
    "data/raw/usdx.csv", 
    "data/raw/eia_inventory.csv",
    "data/events/geopolitics.csv",
    "notebooks/01_exploration_and_features.ipynb",
    "app.py", 
    "index.html" ,
    "Readme.md",
    "requirements.txt", 
    "setup.py" ,
    "prediction_pipeline.py"
]

for file_name_str in list_of_files: 
    file_path = Path(file_name_str)
    
    file_dir = file_path.parent
    
    if file_dir: 
        os.makedirs(file_dir, exist_ok=True)
        logging.info(f"Directory created/exists: {file_dir}")

    if not file_path.exists() or os.path.getsize(file_path) == 0:
        with open(file_path, 'w') as f:
            pass 
        logging.info(f"Creating empty file: {file_path}")

    else:
        logging.info(f"File already exists and is not empty: {file_path}")