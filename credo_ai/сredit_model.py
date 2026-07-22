import numpy as np
import pickle

import pandas as pd

with open("credit_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("credit_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
def predict_credit_score(features):
    columns = ['Marital Status', 'Home Ownership', 'Education', 'Gender', 'Number of Children']
    num_cols = ['Income', 'Age']
    features = pd.DataFrame(
    [features],
    columns=['Age', 'Gender', 'Income', 'Education', 'Marital Status', 'Number of Children', 'Home Ownership'])
    features = scaler.transform(features)
    cat_feature_names = scaler.named_transformers_['cat'].get_feature_names_out(columns)
    all_feature_names = list(num_cols) + list(cat_feature_names)
    features_dat = pd.DataFrame(features, columns=all_feature_names)
    print(features_dat)
    pred_credit_score = model.predict(features)[0]
    return pred_credit_score
