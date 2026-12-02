import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


DATA_DIR = "."
SEED = 42


def add_features(df : pd.DataFrame) -> pd.DataFrame:
    "Useful tools for the dataset"
    df = df.copy()
    h = "Horizontal_Distance_To_Hydrology"
    v = "Vertical_Distance_To_Hydrology"
    r = "Horizontal_Distance_To_Roadways"
    f = "Horizontal_Distance_To_Fire_Points"

    df["Dist_To_Hydrology"] = np.sqrt(df[h] ** 2 + df[v] ** 2)
    df["Elev_minus_VDH"] = df["Elevation"] - df[v]
    df["Elev_minus_HDH"] = df["Elevation"] - 0.2 * df[h]

    df["Hydro_Fire_Sum"] = df[h] + df[f]
    df["Hydro_Fire_Diff"] = df[h] - df[f]
    df["Hydro_Road_Sum"] = df[h] + df[r]
    df["Hydro_Road_Diff"] = df[h] - df[r]
    df["Fire_Road_Sum"] = df[f] + df[r]
    df["Fire_Road_Diff"] = df[f] - df[r]
    return df



def main():
    "code here"