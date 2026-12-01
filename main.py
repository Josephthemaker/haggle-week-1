import os
from statistics import mode
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error

train = pd.read_csv("train.csv")

y=train["hours_spent"].values
y_target=np.log1p(y)

drop_cols = ["hours_spent","log_hours","hours_bucket","project_id"]
X=train.drop(columns=drop_cols).copy()

cat_cols =X.select_dtypes(include=["object","string"]).columns.tolist()
for col in cat_cols:
    X[col]=X[col].astype("category")

x_tr, X_va, y_tr, y_va = train_test_split(X, y_target, test_size=0.2, random_state=42)

model=HistGradientBoostingRegressor(categorical_features=cat_cols,random_state=42)
model.fit(x_tr, y_tr)

val_preds=np.clip(np.expm1(model.predict(X_va)),0,140.7)
score=root_mean_squared_log_error(np.expm1(y_va),val_preds)
print(f"Baseline Validation RMSLE: {score:.5f}")
