import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DIR = Path(__file__).parent
OUT = DIR / "output"
SND = 42
SPL = 5
ITR = 8
EDA = True
MOD = True


PUB = {
    "logistic_regression": None,
    "extra_trees": None,
    "knn": None,
    "hist_gradient_boosting": None,
}
PRV = {
    "logistic_regression": None,
    "extra_trees": None,
    "knn": None,
    "hist_gradient_boosting": None,
}

TAR = "Cover_Type"
CLS = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}
QNT = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


def add_features(df_in: pd.DataFrame) -> pd.DataFrame: #adding clumns
    df_in = df_in.copy()
    hdh, vdh, rdw, frp = "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points"
    df_in["Dist_To_Hydrology"] = np.sqrt(df_in[hdh] ** 2 + df_in[vdh] ** 2)
    df_in["Elev_minus_VDH"] = df_in["Elevation"] - df_in[vdh]
    df_in["Elev_minus_HDH"] = df_in["Elevation"] - 0.2 * df_in[hdh]
    df_in["Hydro_Fire_Sum"] = df_in[hdh] + df_in[frp]
    df_in["Hydro_Road_Sum"] = df_in[hdh] + df_in[rdw]
    df_in["Fire_Road_Sum"] = df_in[frp] + df_in[rdw]
    return df_in


def run_eda(trn: pd.DataFrame, tst: pd.DataFrame) -> None:
    path_eda = OUT / "eda"
    path_eda.mkdir(parents=True, exist_ok=True)

    sum_df = pd.DataFrame({
        "dtype": trn.dtypes.astype(str),
        "n_missing_train": trn.isna().sum(),
        "n_missing_test": tst.reindex(columns=trn.columns).isna().sum(),
        "n_unique": trn.nunique(),
        "mean": trn.mean(numeric_only=True),
    })
    sum_df.to_csv(path_eda / "column_summary.csv")
    print(f"[EDA] train {trn.shape}, test {tst.shape}")
    print(f"[EDA] total missing values in train: {int(trn.isna().sum().sum())}")

    cnt = trn[TAR].value_counts().sort_index()
    cnt.to_csv(path_eda / "class_balance.csv")

    cor = trn[QNT].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    img = ax.imshow(cor, vmin=-1, vmax=1, cmap="coolwarm")
    fig.colorbar(img)
    ax.set_title("Correlation Heatmap")
    fig.savefig(path_eda / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    sol = [c for c in trn.columns if c.startswith("Soil_Type")]
    cst = [c for c in sol if trn[c].nunique() == 1]
    print(f"[EDA] constant soil columns: {cst}")
    print(f"[EDA] elevation mean train: {trn['Elevation'].mean():.1f} | test: {tst['Elevation'].mean():.1f}")


def build_models():
    return {
        "logistic_regression": (
            "Linear model",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, random_state=SND)),
            ]),
            {"clf__C": [0.1, 1, 10]},
        ),
        "extra_trees": (
            "Trees / ensembles (bagging)",
            ExtraTreesClassifier(n_jobs=-1, random_state=SND),
            {
                "n_estimators": [300],
                "max_features": [0.5, "sqrt"],
                "min_samples_leaf": [1, 2],
            },
        ),
        "knn": (
            "Instance-based (k-NN)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_jobs=-1)),
            ]),
            {
                "clf__n_neighbors": [3, 5],
                "clf__weights": ["distance"],
            },
        ),
        "hist_gradient_boosting": (
            "Boosting (extra attempt)",
            HistGradientBoostingClassifier(random_state=SND),
            {
                "learning_rate": [0.1],
                "max_iter": [200],
            },
        ),
    }


def evaluate_baseline(x_df, y_df, cv_fold) -> dict:
    bas = DummyClassifier(strategy="most_frequent")
    scr = cross_val_score(bas, x_df, y_df, cv=cv_fold, scoring="accuracy")
    print(f"baseline (majority class): CV accuracy {scr.mean():.4f}")
    return {
        "model": "baseline_majority_class",
        "family": "Baseline",
        "train_accuracy": np.nan,
        "cv_accuracy": scr.mean(),
        "cv_std": scr.std(),
        "fit_time_s": 0.0,
        "best_params": "{}",
    }


def run_model(nam, fam, est, spc, x_df, y_df, x_test, ids, cv_fold) -> dict:
    nit = min(ITR, len(ParameterGrid(spc)))
    sch = RandomizedSearchCV(
        est, spc, n_iter=nit, cv=cv_fold, scoring="accuracy",
        random_state=SND, return_train_score=True, refit=True, n_jobs=1,
    )
    t_0 = time.time()
    sch.fit(x_df, y_df)
    dur = time.time() - t_0

    idx = sch.best_index_
    res = {
        "model": nam,
        "family": fam,
        "train_accuracy": sch.cv_results_["mean_train_score"][idx],
        "cv_accuracy": sch.cv_results_["mean_test_score"][idx],
        "cv_std": sch.cv_results_["std_test_score"][idx],
        "fit_time_s": dur,
        "best_params": json.dumps(sch.best_params_, default=str),
    }
    print(f"{nam}: train {res['train_accuracy']:.4f} | CV {res['cv_accuracy']:.4f} | {dur:.0f}s")

    bst = sch.best_estimator_
    oof = cross_val_predict(bst, x_df, y_df, cv=cv_fold)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_df, oof, display_labels=[CLS[c] for c in sorted(CLS)],
        xticks_rotation=45, ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{nam}.png", dpi=150)
    plt.close(fig)

    rep = classification_report(
        y_df, oof, target_names=[CLS[c] for c in sorted(CLS)], digits=4)
    (OUT / f"metrics_per_class_{nam}.txt").write_text(rep)

    prd = bst.predict(x_test)
    pd.DataFrame({"Id": ids, TAR: prd}).to_csv(
        OUT / f"submission_{nam}.csv", index=False)
    return res


def build_table_and_chart(tbl: pd.DataFrame) -> None:
    tbl = tbl.copy()
    tbl["kaggle_public"] = tbl["model"].map(PUB)
    tbl["kaggle_private"] = tbl["model"].map(PRV)
    tbl.to_csv(OUT / "results.csv", index=False)
    print("\n=== Results ===")
    col = ["model", "family", "train_accuracy", "cv_accuracy", "fit_time_s"]
    print(tbl[col].to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trn = pd.read_csv(DIR / "train.csv")
    tst = pd.read_csv(DIR / "test.csv")

    if EDA:
        run_eda(trn, tst)

    if MOD:
        ids = tst["Id"]
        y_df = trn[TAR]
        x_df = add_features(trn.drop(columns=["Id", TAR]))
        x_test = add_features(tst.drop(columns=["Id"]))

        cv_fold = StratifiedKFold(n_splits=SPL, shuffle=True, random_state=SND)
        rows = [evaluate_baseline(x_df, y_df, cv_fold)]
        for nam, (fam, est, spc) in build_models().items():
            rows.append(run_model(nam, fam, est, spc,
                                  x_df, y_df, x_test, ids, cv_fold))
        tbl = pd.DataFrame(rows)
        tbl.to_csv(OUT / "results_raw.csv", index=False)
    else:
        tbl = pd.read_csv(OUT / "results_raw.csv")

    build_table_and_chart(tbl)


if __name__ == "__main__":
    main()
