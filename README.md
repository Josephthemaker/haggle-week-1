# Haggle Week 1: Hour detetcive

Its a machine learning model built for Hack Club Haggle week 1 to preict the actual number of approved project hours ('hours_spent') from repository, code, asset, and live site metadata
 ## how it works

 It trains a 10-fold cross validated ensemble by BLENDING 'HistGradientBoostingRegressor', 'LGBMRegressor', ' CatBoostRegressor' and 'XBGRegressor'  on a log transformed 'hours_spent' to directly optimize  RMSLE.
 Handles categorical features and missing values natively (coolemojilol)



 ## How to run
1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn lightgbm xgboost catboost
   ```
2. Place `train.csv` and `test.csv` in the same folder as `predict.py` and hit run:
   ```bash
   python predict.py
   ```
   This outputs `predictions.csv` with `project_id` and predicted `hours_spent`.