"""Latih dan bandingkan Gaussian Process vs AdaBoost untuk klasifikasi grade sarang walet.

Alur:
1. Data latih (data/data_latih_train.csv) dipakai untuk validasi silang 5-fold + penyetelan parameter.
2. Data uji asli Sultra (data/data_uji_test_asli_sultra.csv) HANYA dipakai sekali untuk evaluasi akhir.
3. Semua angka ditulis ke folder results/ -> inilah yang dikutip di paper dan poster.

Jalankan:  python train.py
"""
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, Matern
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
TARGET = "grade"
NUM = ["berat_gram", "warna", "kebersihan_persen", "kadar_air_persen"]
CAT = ["bentuk"]
FITUR = NUM + CAT
LABELS = ["Grade A", "Grade B", "Grade C"]

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/data_latih_train.csv")
test = pd.read_csv("data/data_uji_test_asli_sultra.csv")
X_tr, y_tr = train[FITUR], train[TARGET]
X_te, y_te = test[FITUR], test[TARGET]


def preprocessor(num=NUM, cat=CAT):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def model_specs(num=NUM, cat=CAT):
    gp = Pipeline([("prep", preprocessor(num, cat)),
                   ("clf", GaussianProcessClassifier(kernel=C(1.0) * RBF(1.0), random_state=SEED))])
    gp_grid = {"clf__kernel": [C(1.0) * RBF(1.0), C(1.0) * RBF(3.0),
                               C(1.0) * Matern(length_scale=1.0, nu=1.5)]}
    ada = Pipeline([("prep", preprocessor(num, cat)),
                    ("clf", AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                               random_state=SEED))])
    ada_grid = {"clf__n_estimators": [50, 100, 200],
                "clf__learning_rate": [0.1, 0.5, 1.0],
                "clf__estimator__max_depth": [1, 2, 3]}
    return {"GaussianProcess": (gp, gp_grid), "AdaBoost": (ada, ada_grid)}


def ringkas(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"akurasi": accuracy_score(y_true, y_pred), "presisi_macro": p,
            "recall_macro": r, "f1_macro": f}


def simpan_cm(y_true, y_pred, judul, path):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=LABELS),
                           display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(judul)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, per_class, best_params, importances = [], [], {}, []

for nama, (pipe, grid) in model_specs().items():
    print(f"== {nama}")
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    best = gs.best_estimator_
    best_params[nama] = {k: str(v) for k, v in gs.best_params_.items()}
    print("  parameter terbaik:", best_params[nama])

    # (a) hasil validasi silang pada data latih (prediksi out-of-fold)
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv)
    rows.append({"model": nama, "data": "Validasi silang 5-fold (latih)", "n": len(y_tr),
                 **ringkas(y_tr, oof)})
    simpan_cm(y_tr, oof, f"{nama} - validasi silang", f"results/cm_{nama}_cv.png")
    print(classification_report(y_tr, oof, digits=3))

    # (b) hasil pada data uji asli Sultra
    pred = best.predict(X_te)
    rows.append({"model": nama, "data": "Uji asli Sultra", "n": len(y_te), **ringkas(y_te, pred)})
    simpan_cm(y_te, pred, f"{nama} - uji asli Sultra", f"results/cm_{nama}_uji.png")
    rep = classification_report(y_te, pred, output_dict=True, zero_division=0)
    for lab in LABELS:
        per_class.append({"model": nama, "kelas": lab, "presisi": rep[lab]["precision"],
                          "recall": rep[lab]["recall"], "f1": rep[lab]["f1-score"],
                          "support": rep[lab]["support"]})
    print(classification_report(y_te, pred, digits=3, zero_division=0))

    joblib.dump(best, f"models/{nama}.joblib")

    # (c) pentingnya fitur (permutasi pada data latih, skor F1 macro)
    pi = permutation_importance(best, X_tr, y_tr, scoring="f1_macro", n_repeats=20, random_state=SEED)
    for f, m, s in zip(FITUR, pi.importances_mean, pi.importances_std):
        importances.append({"model": nama, "fitur": f, "penurunan_f1": m, "std": s})

# (d) ablasi: bagaimana jika kolom warna dibuang? (CV pada data latih)
ablasi = []
for nama, (pipe, grid) in model_specs(num=[c for c in NUM if c != "warna"]).items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_tr.drop(columns="warna"), y_tr)
    ablasi.append({"model": nama, "skenario": "tanpa kolom warna", "cv_f1_macro": gs.best_score_})
for nama, (pipe, grid) in model_specs().items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    ablasi.append({"model": nama, "skenario": "semua fitur", "cv_f1_macro": gs.best_score_})

pd.DataFrame(rows).round(4).to_csv("results/metrics.csv", index=False)
pd.DataFrame(per_class).round(4).to_csv("results/per_kelas_uji.csv", index=False)
pd.DataFrame(importances).round(4).to_csv("results/pentingnya_fitur.csv", index=False)
pd.DataFrame(ablasi).round(4).to_csv("results/ablasi_warna.csv", index=False)
with open("results/parameter_terbaik.json", "w") as fh:
    json.dump(best_params, fh, indent=2)

print("\n=== RINGKASAN ===")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\n=== ABLASI ===")
print(pd.DataFrame(ablasi).round(3).to_string(index=False))
print("\n=== PENTINGNYA FITUR ===")
print(pd.DataFrame(importances).round(3).to_string(index=False))
