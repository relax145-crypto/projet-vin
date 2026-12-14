import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, average_precision_score)

FEATURES_EXCLUES = ["quality", "high"]

def load_train_test():
    return pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")

def get_Xy(df, task="reg", encode_type=True):
    X = df.drop(columns=FEATURES_EXCLUES)
    if encode_type:
        X["is_white"] = (X["type"] == "white").astype(int)
    X = X.drop(columns=["type"])
    y = df["quality"] if task == "reg" else df["high"]
    return X, y

def eval_regression(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}

def eval_classification(y_true, y_pred, y_score=None):
    res = {"Accuracy": accuracy_score(y_true, y_pred),
           "Precision": precision_score(y_true, y_pred, zero_division=0),
           "Recall": recall_score(y_true, y_pred, zero_division=0),
           "F1": f1_score(y_true, y_pred, zero_division=0)}
    if y_score is not None:
        res["PR-AUC"] = average_precision_score(y_true, y_score)
    return res

def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)