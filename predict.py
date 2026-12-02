import os
from statistics import mode
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error


def build_features(df):
    df=df.copy()
    df["effective_lines_added"]= df["lines_added_total"]*(1.0-df["pct_code_in_first_commit"].fillna(0))
    df["meaningful_commits"]=df["num_commits"]*(1.0-df["pct_generic_commit_msgs"])
    df["code_to_asset_ratio"] = df["lines_of_code"]/(df["asset_size_mb"]+0.1)
    df["eng_rigor"]= (
        df["has_tests"].astype(int) +
        df["has_ci_config"].astype(int) +
        df["has_dockerfile"].astype(int)+
        df["has_backend"].astype(int) +
        df["has_database"].astype(int)
    )
    return df
train = pd.read_csv("train.csv")

y=train["hours_spent"].values
y_target=np.log1p(y)

drop_cols = ["hours_spent","log_hours","hours_bucket","project_id"]
X=build_features(train.drop(columns=drop_cols))

cat_cols =X.select_dtypes(include=["object","string"]).columns.tolist()
for col in cat_cols:
    X[col]=X[col].astype("category")

kf=KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
models=[]

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_tr, y_tr, = X.iloc[train_idx], y_target[train_idx]
    X_va = X.iloc[val_idx]

    model = HistGradientBoostingRegressor(
        categorical_features=cat_cols,
        max_iter=400,
        learning_rate=0.03,
        l2_regularization=1.0,
        random_state=42+fold
    )
    model.fit(X_tr, y_tr)
    models.append(model)

    oof_preds[val_idx] = np.clip(np.expm1(model.predict(X_va)), 0,140.7)

cv_score = root_mean_squared_log_error(y, oof_preds)
print(f"5-Fold CV RMSLE: {cv_score:.5f}")

if os.path.exists("test.csv"):
    test = pd.read_csv("test.csv")
    X_test=test.drop(columns=["project_id"], errors ="ignore").copy()
    for col in cat_cols:
        X_test[col]=X_test[col].astype("category")
    test_log_preds = np.mean([m.predict(X_test) for m in models], axis=0)
    test_preds=np.clip(np.expm1(test_log_preds),0,140.7)

    out = pd.DataFrame({
        "project_id": test["project_id"],
        "hours_spent":test_preds

    })
    out.to_csv("predictions.csv", index=False)
    print("Wrote predictions.csv!!")
