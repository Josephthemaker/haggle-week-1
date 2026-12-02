# Haggle Week 1: Hour detetcive

Its a machine learning model built for Hack Club Haggle week 1 to preict the actual number of approved project hours ('hours_spent') from repository, code, asset, and live site metadata
 ## how it works

 It trains a 5-fold cross validated ensemble by BLENDING 'HistGradientBoostingRegressor', 'LGBMRegressor', and 'XBGRegressor'  on a log transformed 'hours_spent' to directly optimize  RMSLE.
 Handles categorical features and missing values natively (coolemojilol)



 ## How to run
 1. Install Dependancies:
 ```bash
pip install pandas numpy scikit-learn lightgbm xgboost
Hit run!!!