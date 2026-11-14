"""(Opsional, ±4 menit) Uji fidelitas fitness PSO.

Pertanyaan: seberapa selaras skor fitness cepat PSO (CV singkat) dengan protokol pelatihan akhir?
Referensi  : 3-fold CV (seed split berbeda), scaler per fold, max_iter=500 + early stopping (= pelatihan akhir).
Kandidat   : kombinasi (cv_folds, max_iter, n_iter_no_change).
Metrik     : korelasi peringkat Spearman terhadap referensi, irisan 5 teratas, bias rata-rata, waktu per evaluasi.
Sampel     : 24 konfigurasi acak dari ruang pencarian PSO (log-uniform untuk learning rate dan alpha).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ARTIFACT_DIRS, PSO_PARAM_BOUNDS, PSO_DEFAULTS
from src.preprocessing.data_loader import load_data_bundle

N_CONFIGS = 24
data = load_data_bundle(save_scaler=False)
X, y = data.X_train_raw, data.y_train
rng = np.random.RandomState(2026)


def sample_one():
    cfg = {}
    for name, (lo, hi) in PSO_PARAM_BOUNDS.items():
        if name in PSO_DEFAULTS["log_scale_params"]:
            cfg[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            cfg[name] = int(rng.randint(lo, hi + 1))
    return cfg


configs = [sample_one() for _ in range(N_CONFIGS)]


def score(cfg, folds, max_iter, patience, cv_seed, mlp_seed):
    clf = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(cfg["hidden_layer_1"], cfg["hidden_layer_2"]),
        learning_rate_init=cfg["learning_rate_init"], alpha=cfg["alpha"],
        max_iter=max_iter, random_state=mlp_seed, early_stopping=True, n_iter_no_change=patience))
    cv = StratifiedKFold(folds, shuffle=True, random_state=cv_seed)
    return float(cross_val_score(clf, X, y, cv=cv, scoring="accuracy", n_jobs=-1).mean())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


t0 = time.time()
ref = np.array([score(c, 3, 500, 10, 7, 123) for c in configs])
print(f"Referensi (3-fold, 500 iterasi): {time.time() - t0:.0f} detik | rentang akurasi {100 * (ref.max() - ref.min()):.2f} pp")

candidates = {"S0 (2-fold, 40 iter, patience 5) - konfigurasi lama": (2, 40, 5),
              "S1 (3-fold, 60 iter, patience 8) - dipakai": (3, 60, 8),
              "S2 (3-fold, 100 iter, patience 10)": (3, 100, 10),
              "S3 (2-fold, 100 iter, patience 10)": (2, 100, 10)}
out = {}
for name, (folds, mi, pat) in candidates.items():
    t0 = time.time()
    s = np.array([score(c, folds, mi, pat, 42, 42) for c in configs])
    out[name] = {"spearman": round(spearman(s, ref), 3),
                 "top5_overlap": len(set(np.argsort(-s)[:5]) & set(np.argsort(-ref)[:5])),
                 "mean_underestimate_pp": round(float(np.mean(ref - s) * 100), 2),
                 "sec_per_eval": round((time.time() - t0) / N_CONFIGS, 2)}
    print(name, out[name])

os.makedirs(ARTIFACT_DIRS["results"], exist_ok=True)
with open(os.path.join(ARTIFACT_DIRS["results"], "pso_fidelity.json"), "w") as f:
    json.dump({"n_configs": N_CONFIGS, "candidates": out}, f, indent=2)
