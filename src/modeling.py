from src.exception import CustomException
from src.utils import logging
from src.feature import get_final_features
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split , cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score 
import numpy as np

# ------------------------------------------------------------------------------------
# Data Preparation
model = get_final_features()

X = model.drop('Target', axis=1)


y = model['Target'].values 


# ------------------------------------------------------------------------------------
# Scaling 

scaler = StandardScaler()
X = scaler.fit_transform(X)


# ------------------------------------------------------------------------------------
# Divide into train test split

x_train , x_test , y_train , y_test = train_test_split(X , y , test_size=0.25 , random_state=42)


# -------------------------------------------------------------------------------------
# Train a model using Linear Regression
lr = LinearRegression()
best_model = lr.fit(x_train , y_train)

# -------------------------------------------------------------------------------------
# Evaluation

cvs_train = cross_val_score(lr, x_train, y_train , scoring='r2', n_jobs=-1 , cv = 10 , verbose=0)
print(f"Mean CV R2 Score (Train Set): {np.mean(cvs_train):.4f}") # 99 %

y_pred_lr = lr.predict(x_test)

final_test_r2_lr = r2_score(y_test, y_pred_lr)
print(f"Final R2 Score (Test Set): {final_test_r2_lr:.4f}") # 98.18 %


# -------------------------------------------------------------------------------------
# Train a model using Random Forest

rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(x_train , y_train)


# -------------------------------------------------------------------------------------
# Evaluation

cvs_train_rf = cross_val_score(rf, x_train, y_train , scoring='r2', n_jobs=-1 , cv = 10 , verbose=0)
print(f"Mean Cross-Validated R2 Score: {np.mean(cvs_train_rf):.4f}") # 99.25 %

y_pred_rf = rf.predict(x_test)

final_test_r2_rf = r2_score(y_test, y_pred_rf)
print(f"Final R2 Score (Test Set): {final_test_r2_rf:.4f}") # 98.32 %

# -------------------------------------------------------------------------------------
# Train a model using Random Forest

xg_booster = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
xg_booster.fit(x_train , y_train)


# -------------------------------------------------------------------------------------
# Evaluation

cvs_train_xg = cross_val_score(xg_booster, x_train, y_train , scoring='r2', n_jobs=-1 , cv = 10 , verbose=0)
print(f"Mean Cross-Validated R2 Score: {np.mean(cvs_train_xg):.4f}") # 99.30 %

y_pred_xg = xg_booster.predict(x_test)

final_test_r2_xg = r2_score(y_test, y_pred_xg)
print(f"Final R2 Score (Test Set): {final_test_r2_xg:.4f}") # 98.33 %

#-----------------------------------------------------------------------------------

# best model is  Linear Model 


# ------------------------------------------------------------------------------------

import pickle

with open('best_oil_predictor.pkl', 'wb') as file:
    pickle.dump(best_model, file)

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)

# python -m src.modeling