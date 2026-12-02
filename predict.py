import os
from statistics import mode
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from lightgbm import LGBMRegressor


train = pd.read_csv("train.csv")

y=train["hours_spent"].values
y_target=np.log1p(y)

drop_cols = ["hours_spent","log_hours","hours_bucket","project_id"]
X=train.drop(columns=drop_cols)

cat_cols =X.select_dtypes(include=["object","string"]).columns.tolist()
for col in cat_cols:
    X[col]=X[col].astype("category")

kf=KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
hgb_models =[]
lgb_models = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_tr, y_tr, = X.iloc[train_idx], y_target[train_idx]
    X_va = X.iloc[val_idx]

    hgb=HistGradientBoostingRegressor(
        categorical_features=cat_cols,
        max_iter=400,
        learning_rate=0.03,
        l2_regularization=1.0,
        random_state=42+fold
    )
    hgb.fit(X_tr,y_tr)
    hgb_models.append(hgb)

    lgb = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42+fold,
        verbose=-1
    )
    lgb.fit(X_tr,y_tr)
    lgb_models.append(lgb)

    blend_log = 0.5 * hgb.predict(X_va) + 0.5 *lgb.predict(X_va)
    oof_preds[val_idx] = np.clip(np.expm1(blend_log), 0, 140.7)

cv_score = root_mean_squared_log_error(y, oof_preds)
print(f"5-Fold CV RMSLE: {cv_score:.5f}")

if os.path.exists("test.csv"):
    test = pd.read_csv("test.csv")
    X_test=test.drop(columns=["project_id"], errors ="ignore").copy()
    for col in cat_cols:
        X_test[col]=X_test[col].astype("category")
    hgb_test=np.mean([m.predict(X_test) for m in hgb_models], axis=0)
    lgb_test=np.mean([m.predict(X_test) for m in lgb_models], axis=0)
    test_log_preds=0.5*hgb_test+0.5*lgb_test
    test_preds=np.clip(np.expm1(test_log_preds),0,140.7)

    out = pd.DataFrame({
        "project_id": test["project_id"],
        "hours_spent":test_preds

    })
    out.to_csv("predictions.csv", index=False)
    print("Wrote predictions.csv!!")
