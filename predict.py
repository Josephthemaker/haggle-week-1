import os
from statistics import mode
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
drop_cols = ["hours_spent","log_hours","hours_bucket","project_id"]
train = pd.read_csv("train.csv")
X=train.drop(columns=drop_cols)
y=train["hours_spent"].values
y_target=np.log1p(y)
cat_cols =X.select_dtypes(include=["object","string","category"]).columns.tolist()
cat_dtypes={}
for col in cat_cols:
    X[col]=X[col].astype(str).astype("category")
    cat_dtypes[col]=X[col].dtype

for col in cat_cols:
    X[col]=X[col].astype(str).astype("category")
skewed_cols=["num_commits","lines_added_total", "lines_deleted_total","lines_of_code","asset_size_mb","readme_word_count"]
for col in skewed_cols:
    X[f"log_{col}"]=np.log1p(X[col].clip(lower=0))
kf=KFold(n_splits=10, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
hgb_models =[]
lgb_models = []
xgb_models = []
cb_models=[]

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_tr, y_tr, = X.iloc[train_idx], y_target[train_idx]
    X_va = X.iloc[val_idx]
    X_tr_cb=X_tr.copy()
    X_va_cb=X_va.copy()
    for col in cat_cols:
        X_tr_cb[col]=X_tr_cb[col].astype("object").fillna("MISSING").astype(str)
        X_va_cb[col]=X_va_cb[col].astype("object").fillna("MISSING").astype(str)
    cb=CatBoostRegressor(
        iterations=650,
        learning_rate=0.035,
        depth=5,
        max_ctr_complexity=2,
        cat_features=cat_cols,
        l2_leaf_reg=5.0,
        random_seed=42+fold,
        thread_count=-1,
        verbose=0
    )
    cb.fit(X_tr_cb,y_tr)
    cb_models.append(cb)


    hgb=HistGradientBoostingRegressor(
        categorical_features=cat_cols,
        max_iter=500,
        max_leaf_nodes=18,
        learning_rate=0.025,
        min_samples_leaf=30,
        l2_regularization=3.0,
        random_state=42+fold
    )
    hgb.fit(X_tr,y_tr)
    hgb_models.append(hgb)

    lgb = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.025,
        num_leaves=16,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=3.0,
        random_state=42+fold,
        verbose=-1
    )
    lgb.fit(X_tr,y_tr)
    lgb_models.append(lgb)

    xgb = XGBRegressor(
        n_estimators=500,
        learning_rate=0.025,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=3.0,
        enable_categorical=True,
        random_state=42+fold,
        n_jobs=-1
    )
    xgb.fit(X_tr,y_tr)
    xgb_models.append(xgb)
    blend_log = (
        0.20* hgb.predict(X_va)+
        0.25* lgb.predict(X_va)+
        0.25*xgb.predict(X_va) +
        0.30 * cb.predict(X_va_cb)
    )
    oof_preds[val_idx]=np.clip(np.expm1(blend_log),0,140.7)


    

cv_score = root_mean_squared_log_error(y, oof_preds)
print(f"10-Fold CV RMSLE: {cv_score:.5f}")

if os.path.exists("test.csv"):
    test = pd.read_csv("test.csv")
    X_test=test.drop(columns=["project_id"], errors ="ignore").copy()
    for col in skewed_cols:
        X_test[f"log_{col}"]=np.log1p(X_test[col].clip(lower=0))
    X_test_cb=X_test.copy()
    for col in cat_cols:
        X_test_cb[col]=X_test_cb[col].astype("object").fillna("MISSING").astype(str)
    for col in cat_cols:
        X_test[col]=pd.Categorical(X_test[col].astype(str),categories=cat_dtypes[col].categories)
    
    hgb_test=np.mean([m.predict(X_test) for m in hgb_models], axis=0)
    lgb_test=np.mean([m.predict(X_test) for m in lgb_models], axis=0)
    xgb_test=np.mean([m.predict(X_test) for m in xgb_models], axis=0)
    cb_test=np.mean([m.predict(X_test_cb) for m in cb_models], axis=0)
    test_log_preds=0.20*hgb_test+0.25*lgb_test+0.25*xgb_test+0.30*cb_test
    test_preds=np.clip(np.expm1(test_log_preds),0,140.7)

    out = pd.DataFrame({
        "project_id": test["project_id"],
        "hours_spent":test_preds

    })
    out.to_csv("predictions.csv", index=False)
    print("Wrote predictions.csv!!")
