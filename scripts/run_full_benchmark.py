import os
import sys

# Agar `python scripts/run_full_benchmark.py` berjalan dari folder mana pun: akar proyek masuk sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import time
import warnings
import platform
from datetime import datetime

# MLP sengaja dilatih singkat (max_iter=40) saat optimasi; peringatan konvergensi tidak informatif.
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")   # diwarisi worker joblib

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score)
from scipy import stats as sps

from config import (ARTIFACT_DIRS, MODEL_CONFIG, GA_DEFAULTS, PSO_DEFAULTS, PSO_PARAM_BOUNDS,
                    SEED, RUN_SEED_STEP, N_RUNS, UNSTABLE, STABLE, SMOKE_MODE)
from src.preprocessing.data_loader import load_data_bundle
from src.optimization.ga_selector import GAFeatureSelector, assert_raw_features
from src.optimization.pso_optimizer import PSOOptimizer
from src.fuzzy.grid_fuzzy import SmartGridFuzzySystem
from src.evaluation.stats_tests import PAIRS, mcnemar_table, mcnemar_per_run, paired_run_tests
from src.evaluation.report_plots import roc_pr_figure, feature_frequency_figure, pooled_confusion_figure

for d in ARTIFACT_DIRS.values():
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid")
T0 = time.time()

# ---------------------------------------------------------------------------------------------
# DATA (anti-leakage: scaler hanya dari train; GA/PSO memakai fitur MENTAH + scaling di dalam fold)
# ---------------------------------------------------------------------------------------------
data = load_data_bundle()
X_train, X_test = data.X_train, data.X_test              # ter-scaling -> model akhir
X_train_raw, X_test_raw = data.X_train_raw, data.X_test_raw  # mentah -> GA/PSO (CV) & fuzzy
y_train, y_test = data.y_train, data.y_test
feature_names = data.feature_names
N_FEAT = len(feature_names)
SEEDS = [SEED + i * RUN_SEED_STEP for i in range(N_RUNS)]
print(f"Data: train={len(X_train)} test={len(X_test)} | fitur={N_FEAT} | run independen={N_RUNS} | seeds={SEEDS}"
      + (" | MODE UJI CEPAT (bukan hasil laporan)" if SMOKE_MODE else ""))

# ---------------------------------------------------------------------------------------------
# UTILITAS METRIK  (kelas positif = UNSTABLE, kelas risiko yang ingin dideteksi)
# ---------------------------------------------------------------------------------------------
METRIC_KEYS = ["accuracy", "precision", "recall", "f1_score", "f1_macro", "fnr", "roc_auc", "pr_auc"]
METRIC_LABEL = {"accuracy": "Accuracy (%)", "precision": "Precision-Unstable (%)", "recall": "Recall-Unstable (%)",
                "f1_score": "F1-Unstable (%)", "f1_macro": "F1-Macro (%)", "fnr": "FNR-Unstable (%)",
                "roc_auc": "ROC-AUC (%)", "pr_auc": "PR-AUC (%)"}
Y_POS_TEST = (y_test.values == UNSTABLE).astype(int)   # 1 = Unstable (kelas positif)
LOWER_IS_BETTER = {"fnr"}


def count_mlp_parameters(mlp_model) -> int:
    weights = sum(w.size for w in mlp_model.coefs_)
    biases = sum(b.size for b in mlp_model.intercepts_)
    return int(weights + biases)


def classification_metrics(y_true, y_pred) -> dict:
    # Urutan label [UNSTABLE, STABLE] -> cm = [[TP, FN], [FP, TN]] terhadap kelas Unstable
    cm = confusion_matrix(y_true, y_pred, labels=[UNSTABLE, STABLE])
    tp, fn, fp, tn = (int(v) for v in cm.ravel())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=UNSTABLE, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=UNSTABLE, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=UNSTABLE, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "fnr": float(fn / (tp + fn)) if (tp + fn) else 0.0,   # Unstable yang lolos diprediksi Stable
        "confusion_matrix": cm.tolist(),
    }


def add_auc(res: dict, score) -> dict:
    """ROC-AUC dan PR-AUC (average precision) terhadap skor risiko Unstable."""
    res["roc_auc"] = float(roc_auc_score(Y_POS_TEST, score))
    res["pr_auc"] = float(average_precision_score(Y_POS_TEST, score))
    return res


def evaluate_classifier(model, X_te, y_te) -> dict:
    pred = model.predict(X_te)
    res = classification_metrics(y_te, pred)
    add_auc(res, p_unstable(model, X_te))
    res["_pred"] = pred            # dipakai uji McNemar; dibuang sebelum disimpan ke model_*.joblib
    res["_score"] = p_unstable(model, X_te)
    res.update({
        "n_params": count_mlp_parameters(model),
        "loss_curve": [float(l) for l in model.loss_curve_],
        "val_scores": [float(v) for v in getattr(model, "validation_scores_", [])],
    })
    return res


def clean(res: dict) -> dict:
    """Buang kunci internal (diawali _) sebelum disimpan ke artefak."""
    return {k: v for k, v in res.items() if not k.startswith("_")}


def train_mlp(X_tr, y_tr, seed, hidden=(100, 50), lr=None, alpha=None):
    kw = dict(hidden_layer_sizes=hidden, max_iter=MODEL_CONFIG["max_iter"], random_state=seed, early_stopping=True)
    if lr is not None:
        kw.update(learning_rate_init=lr, alpha=alpha)
    return MLPClassifier(**kw).fit(X_tr, y_tr)


def p_unstable(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(UNSTABLE)]


def std1(values) -> float:
    """Standar deviasi sampel (ddof=1); 0 jika hanya satu nilai."""
    v = np.asarray(values, dtype=float)
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def make_pso_fitness(X_raw_data, y_data):
    """Fitness PSO = CV accuracy; scaler di-fit ulang di dalam tiap fold (tanpa kebocoran)."""
    assert_raw_features(X_raw_data)

    def fitness_fn(params: dict) -> float:
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(params["hidden_layer_1"], params["hidden_layer_2"]),
                learning_rate_init=params["learning_rate_init"],
                alpha=params["alpha"],
                max_iter=PSO_DEFAULTS["fitness_max_iter"],
                random_state=SEED,
                early_stopping=True,
                n_iter_no_change=PSO_DEFAULTS["fitness_n_iter_no_change"]
            )
        )
        cv = StratifiedKFold(n_splits=PSO_DEFAULTS["cv_folds"], shuffle=True, random_state=SEED)
        return float(np.mean(cross_val_score(clf, X_raw_data, y_data, cv=cv, scoring="accuracy", n_jobs=-1)))
    return fitness_fn


def run_pso(X_raw_data, seed):
    pso = PSOOptimizer(
        n_particles=PSO_DEFAULTS["n_particles"], n_iterations=PSO_DEFAULTS["n_iterations"],
        bounds=PSO_PARAM_BOUNDS, w=PSO_DEFAULTS["w"], c1=PSO_DEFAULTS["c1"], c2=PSO_DEFAULTS["c2"],
        random_state=seed, verbose=False, log_scale_params=PSO_DEFAULTS["log_scale_params"]
    )
    return pso.optimize(make_pso_fitness(X_raw_data, y_train))


records = []        # satu baris per (model, run) -> multirun_metrics.csv
runs_store = {k: [] for k in "ABCDE"}   # objek model + metrik tiap run


def add_record(model_id, run_idx, seed, n_feat, fitness, res):
    rec = {"Model": model_id, "Run": run_idx + 1, "Seed": seed, "N_Fitur": n_feat,
           "Fitness_CV": (None if fitness is None else round(float(fitness), 6)), "Params": res.get("n_params")}
    rec.update({k: round(res[k], 6) for k in METRIC_KEYS})
    records.append(rec)
    return rec


def stamp(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}")


# ---------------------------------------------------------------------------------------------
# 1. MODEL A: BASELINE MLP (TANPA OPTIMASI) - N run (seed berbeda)
# ---------------------------------------------------------------------------------------------
print(f"\n[1/5] MELATIH MODEL A: BASELINE MLP ({N_RUNS} run independen)...")
for i, s in enumerate(SEEDS):
    m = train_mlp(X_train, y_train, s)
    res = evaluate_classifier(m, X_test, y_test)
    runs_store["A"].append({"model": m, "features": feature_names, "res": res})
    add_record("A", i, s, N_FEAT, None, res)
    stamp(f"Model A run {i+1}/{N_RUNS} (seed={s}) acc={res['accuracy']*100:.2f}% F1-U={res['f1_score']*100:.2f}%")

# ---------------------------------------------------------------------------------------------
# 2. GA multi-run -> MODEL B (GA + MLP)
# ---------------------------------------------------------------------------------------------
print(f"\n[2/5] MULTI-RUN GENETIC ALGORITHM ({N_RUNS} run) & MODEL B...")
ga_runs_data = []
for i, s in enumerate(SEEDS):
    ga = GAFeatureSelector(
        population_size=GA_DEFAULTS["population_size"], n_generations=GA_DEFAULTS["n_generations"],
        crossover_rate=GA_DEFAULTS["crossover_rate"], mutation_rate=GA_DEFAULTS["mutation_rate"],
        tournament_size=GA_DEFAULTS["tournament_size"], elitism=GA_DEFAULTS["elitism"],
        cv_folds=GA_DEFAULTS["cv_folds"], feature_penalty=GA_DEFAULTS["feature_penalty"],
        random_state=s, verbose=False
    )
    sel_feats, hist = ga.fit(X_train_raw, y_train)          # <-- fitur MENTAH
    chrom = [1 if f in sel_feats else 0 for f in feature_names]
    ga_runs_data.append({"run": i + 1, "seed": s, "best_fitness": float(hist[-1]), "n_selected": len(sel_feats),
                         "selected_features": sel_feats, "chromosome": chrom, "history": [float(h) for h in hist]})
    m = train_mlp(X_train[sel_feats], y_train, s)
    res = evaluate_classifier(m, X_test[sel_feats], y_test)
    runs_store["B"].append({"model": m, "features": sel_feats, "res": res, "fitness": hist[-1]})
    add_record("B", i, s, len(sel_feats), hist[-1], res)
    stamp(f"GA run {i+1}/{N_RUNS} (seed={s}) fitness={hist[-1]:.4f} fitur={len(sel_feats)}/{N_FEAT} {sel_feats} | "
          f"Model B acc={res['accuracy']*100:.2f}%")

# model B yang dideploy = run GA dengan fitness CV tertinggi (dipilih dari CV pada data train, BUKAN dari test)
ga_fit_vals = [r["best_fitness"] for r in ga_runs_data]
iB = int(np.argmax(ga_fit_vals))
best_ga = ga_runs_data[iB]
sel_freq = {f: float(np.mean([r["chromosome"][j] for r in ga_runs_data])) for j, f in enumerate(feature_names)}
ga_stats = {
    "ga_parameters": GA_DEFAULTS, "std_ddof": 1,
    "best_fitness": float(np.max(ga_fit_vals)), "mean_fitness": float(np.mean(ga_fit_vals)), "std_fitness": std1(ga_fit_vals),
    "best_chromosome": best_ga["chromosome"], "selected_features": best_ga["selected_features"],
    "eliminated_features": [f for f in feature_names if f not in best_ga["selected_features"]],
    "best_history": best_ga["history"], "feature_selection_frequency": sel_freq, "runs": ga_runs_data
}
with open(os.path.join(ARTIFACT_DIRS["results"], "ga_multirun_stats.json"), "w") as f:
    json.dump(ga_stats, f, indent=2)
joblib.dump({"model": runs_store["B"][iB]["model"], "selected_features": best_ga["selected_features"],
             "metrics": clean(runs_store["B"][iB]["res"])}, os.path.join(ARTIFACT_DIRS["models"], "model_B.joblib"))

# ---------------------------------------------------------------------------------------------
# 3. PSO multi-run pada 12 fitur -> MODEL C (PSO + MLP)
# ---------------------------------------------------------------------------------------------
print(f"\n[3/5] MULTI-RUN PSO ({N_RUNS} run, 12 FITUR) & MODEL C...")
pso_C_runs = []
for i, s in enumerate(SEEDS):
    hp, gbest, hist = run_pso(X_train_raw, s)
    pso_C_runs.append({"run": i + 1, "seed": s, "global_best_fitness": float(gbest), "best_params": hp,
                       "features": feature_names, "history": [float(h) for h in hist]})
    m = train_mlp(X_train, y_train, s, (hp["hidden_layer_1"], hp["hidden_layer_2"]), hp["learning_rate_init"], hp["alpha"])
    res = evaluate_classifier(m, X_test, y_test)
    runs_store["C"].append({"model": m, "features": feature_names, "hp": hp, "res": res, "fitness": gbest})
    add_record("C", i, s, N_FEAT, gbest, res)
    stamp(f"PSO-C run {i+1}/{N_RUNS} (seed={s}) gBest CV acc={gbest:.4f} hp={hp} | Model C acc={res['accuracy']*100:.2f}%")

pso_C_fit = [r["global_best_fitness"] for r in pso_C_runs]
iC = int(np.argmax(pso_C_fit))
pso_C_stats = {
    "swarm_parameters": PSO_DEFAULTS, "search_space": {k: list(v) for k, v in PSO_PARAM_BOUNDS.items()},
    "search_scale": {k: ("log-uniform" if k in PSO_DEFAULTS["log_scale_params"] else "linear") for k in PSO_PARAM_BOUNDS},
    "std_ddof": 1,
    "best_fitness": float(np.max(pso_C_fit)), "mean_fitness": float(np.mean(pso_C_fit)), "std_fitness": std1(pso_C_fit),
    "best_hyperparameters": pso_C_runs[iC]["best_params"], "best_history": pso_C_runs[iC]["history"], "runs": pso_C_runs
}
with open(os.path.join(ARTIFACT_DIRS["results"], "pso_C_multirun_stats.json"), "w") as f:
    json.dump(pso_C_stats, f, indent=2)
joblib.dump({"model": runs_store["C"][iC]["model"], "selected_features": feature_names,
             "best_hyperparameters": runs_store["C"][iC]["hp"], "metrics": clean(runs_store["C"][iC]["res"])},
            os.path.join(ARTIFACT_DIRS["models"], "model_C.joblib"))

# ---------------------------------------------------------------------------------------------
# 4. MODEL D (GA + PSO + MLP): replikasi pipeline utuh. Run ke-i memakai fitur GA run ke-i
#    lalu PSO run ke-i pada fitur tersebut -> variasi GA dan PSO sama-sama terukur.
# ---------------------------------------------------------------------------------------------
print(f"\n[4/5] MODEL D (GA+PSO+MLP): {N_RUNS} replikasi pipeline utuh...")
pso_D_runs = []
for i, s in enumerate(SEEDS):
    feats = ga_runs_data[i]["selected_features"]
    hp, gbest, hist = run_pso(X_train_raw[feats], s)
    pso_D_runs.append({"run": i + 1, "seed": s, "global_best_fitness": float(gbest), "best_params": hp,
                       "features": feats, "history": [float(h) for h in hist]})
    m = train_mlp(X_train[feats], y_train, s, (hp["hidden_layer_1"], hp["hidden_layer_2"]), hp["learning_rate_init"], hp["alpha"])
    res = evaluate_classifier(m, X_test[feats], y_test)
    runs_store["D"].append({"model": m, "features": feats, "hp": hp, "res": res, "fitness": gbest})
    add_record("D", i, s, len(feats), gbest, res)
    stamp(f"PSO-D run {i+1}/{N_RUNS} (seed={s}) fitur={len(feats)} gBest CV acc={gbest:.4f} hp={hp} | Model D acc={res['accuracy']*100:.2f}%")

pso_D_fit = [r["global_best_fitness"] for r in pso_D_runs]
iD = int(np.argmax(pso_D_fit))
pso_stats = {
    "swarm_parameters": PSO_DEFAULTS, "search_space": {k: list(v) for k, v in PSO_PARAM_BOUNDS.items()},
    "search_scale": {k: ("log-uniform" if k in PSO_DEFAULTS["log_scale_params"] else "linear") for k in PSO_PARAM_BOUNDS},
    "std_ddof": 1,
    "best_fitness": float(np.max(pso_D_fit)), "mean_fitness": float(np.mean(pso_D_fit)), "std_fitness": std1(pso_D_fit),
    "best_hyperparameters": pso_D_runs[iD]["best_params"], "best_history": pso_D_runs[iD]["history"], "runs": pso_D_runs
}
with open(os.path.join(ARTIFACT_DIRS["results"], "pso_multirun_stats.json"), "w") as f:
    json.dump(pso_stats, f, indent=2)
joblib.dump({"model": runs_store["D"][iD]["model"], "selected_features": runs_store["D"][iD]["features"],
             "best_hyperparameters": runs_store["D"][iD]["hp"], "metrics": clean(runs_store["D"][iD]["res"])},
            os.path.join(ARTIFACT_DIRS["models"], "model_D.joblib"))
joblib.dump({"model": runs_store["A"][0]["model"], "selected_features": feature_names, "metrics": clean(runs_store["A"][0]["res"])},
            os.path.join(ARTIFACT_DIRS["models"], "model_A.joblib"))

# ---------------------------------------------------------------------------------------------
# 5. MODEL E = Model D + FUZZY (Mamdani). Evaluasi kuantitatif pada seluruh data uji.
#    Pemetaan ke biner ditetapkan SEBELUM melihat test: keputusan {Unstable, Critical} -> prediksi 'unstable'.
# ---------------------------------------------------------------------------------------------
print("\n[5/5] MODEL E (D + FUZZY): evaluasi pada seluruh data uji...")
fuzzy_sys = SmartGridFuzzySystem()
fuzzy_sys.save_membership_plot(os.path.join(ARTIFACT_DIRS["figures"], "fuzzy_membership_functions.png"))
LEVELS = ["Secure", "Alert", "Unstable", "Critical"]
fis_outputs = []
for i, s in enumerate(SEEDS):
    d = runs_store["D"][i]
    pu = p_unstable(d["model"], X_test[d["features"]])
    out = fuzzy_sys.evaluate_batch(pu, X_test_raw)
    pred_E = np.where(out["decision"].isin(["Unstable", "Critical"]), UNSTABLE, STABLE)
    res = classification_metrics(y_test, pred_E)
    add_auc(res, out["risk_score"].values / 100.0)          # skor Model E = risk score fuzzy (0-1)
    res["_pred"], res["_score"] = pred_E, out["risk_score"].values / 100.0
    res["n_params"] = d["res"]["n_params"]
    runs_store["E"].append({"features": d["features"], "res": res, "fis": out})
    fis_outputs.append(out)
    add_record("E", i, s, len(d["features"]), None, res)
    stamp(f"Model E run {i+1}/{N_RUNS} acc={res['accuracy']*100:.2f}% recall-U={res['recall']*100:.2f}% "
          f"FNR={res['fnr']*100:.2f}% (Model D run yang sama: acc={d['res']['accuracy']*100:.2f}%)")

truth = pd.Series(np.where(y_test.values == UNSTABLE, "unstable", "stable"))
fis_dep = fis_outputs[iD]                                   # FIS dari model D yang dideploy
crosstab = (pd.crosstab(fis_dep["decision"], truth).reindex(index=LEVELS, columns=["unstable", "stable"]).fillna(0).astype(int))
risk_by_class = {c: {"mean": float(fis_dep.loc[truth == c, "risk_score"].mean()),
                     "median": float(fis_dep.loc[truth == c, "risk_score"].median())} for c in ["unstable", "stable"]}
# Validasi pasca-prediksi: `stab` (nilai kontinu asli) TIDAK dipakai untuk pelatihan/seleksi apa pun,
# hanya untuk mengukur apakah risk score fuzzy mengikuti tingkat ketidakstabilan sebenarnya.
stab_test = data.stab_test
mask_u = y_test.values == UNSTABLE


def corr_pair(a, b):
    return {"pearson": float(sps.pearsonr(a, b)[0]), "spearman": float(sps.spearmanr(a, b)[0])}


risk_corr_runs = []
for i in range(N_RUNS):
    rs = runs_store["E"][i]["fis"]["risk_score"].values
    pu_i = runs_store["D"][i]["res"]["_score"]
    risk_corr_runs.append({"run": i + 1,
                           "risk_score_vs_stab": corr_pair(rs, stab_test),
                           "p_unstable_D_vs_stab": corr_pair(pu_i, stab_test),
                           "risk_score_vs_stab_within_unstable": corr_pair(rs[mask_u], stab_test[mask_u]),
                           "risk_score_vs_stab_within_stable": corr_pair(rs[~mask_u], stab_test[~mask_u])})
risk_corr_mean = {k: {c: float(np.mean([r[k][c] for r in risk_corr_runs])) for c in ("pearson", "spearman")}
                  for k in risk_corr_runs[0] if k != "run"}
print("\nKorelasi risk score fuzzy vs `stab` asli (data uji; validasi pasca-prediksi):")
for k, v in risk_corr_mean.items():
    print(f"  {k:38s} Pearson={v['pearson']:+.3f}  Spearman={v['spearman']:+.3f}  (rata-rata {N_RUNS} run)")

fuzzy_eval = {
    "mapping_rule": "keputusan {Unstable, Critical} -> prediksi unstable; {Secure, Alert} -> prediksi stable (ditetapkan sebelum evaluasi)",
    "n_test": int(len(y_test)), "deployed_run": iD + 1,
    "decision_vs_true_label": {lvl: {c: int(crosstab.loc[lvl, c]) for c in ["unstable", "stable"]} for lvl in LEVELS},
    "risk_score_by_true_class": risk_by_class,
    "model_E_deployed_metrics": {k: runs_store["E"][iD]["res"][k] for k in METRIC_KEYS + ["balanced_accuracy", "confusion_matrix"]},
    "model_D_deployed_metrics": {k: runs_store["D"][iD]["res"][k] for k in METRIC_KEYS + ["balanced_accuracy", "confusion_matrix"]},
    "post_prediction_validation_stab": {
        "note": "stab hanya dipakai setelah prediksi untuk validasi; tidak pernah menjadi fitur atau bagian seleksi/tuning",
        "deployed_run": risk_corr_runs[iD], "mean_over_runs": risk_corr_mean, "runs": risk_corr_runs},
}
with open(os.path.join(ARTIFACT_DIRS["results"], "fuzzy_evaluation.json"), "w") as f:
    json.dump(fuzzy_eval, f, indent=2)
print("\nDistribusi keputusan fuzzy vs label asli (data uji, Model D yang dideploy):")
print(crosstab.to_string())

# ---------------------------------------------------------------------------------------------
# RINGKASAN MULTI-RUN: Best / Mean / Std (ddof=1) untuk setiap model dan metrik
# ---------------------------------------------------------------------------------------------
rec_df = pd.DataFrame(records)
rec_df.to_csv(os.path.join(ARTIFACT_DIRS["results"], "multirun_metrics.csv"), index=False)

long_rows, wide_rows = [], []
NAMES = {"A": "Model A (Baseline MLP)", "B": "Model B (GA + MLP)", "C": "Model C (PSO + MLP)",
         "D": "Model D (GA + PSO + MLP)", "E": "Model E (D + Fuzzy)"}
for mid in "ABCDE":
    sub = rec_df[rec_df["Model"] == mid]
    row = {"Model": NAMES[mid], "Fitur (rata-rata)": round(float(sub["N_Fitur"].mean()), 1),
           "Params (rata-rata)": int(round(float(sub["Params"].mean())))}
    for k in METRIC_KEYS:
        v = sub[k].values * 100
        best = float(v.min() if k in LOWER_IS_BETTER else v.max())
        long_rows.append({"Model": NAMES[mid], "Metric": METRIC_LABEL[k], "N_Run": len(v), "Best": round(best, 3),
                          "Mean": round(float(v.mean()), 3), "Std": round(std1(v), 3)})
        row[METRIC_LABEL[k]] = f"{v.mean():.2f} ± {std1(v):.2f}"
    row["Accuracy terbaik (%)"] = round(float(sub["accuracy"].max() * 100), 2)
    wide_rows.append(row)
comp_df = pd.DataFrame(wide_rows)
comp_df.to_csv(os.path.join(ARTIFACT_DIRS["results"], "pipeline_comparison.csv"), index=False)
pd.DataFrame(long_rows).to_csv(os.path.join(ARTIFACT_DIRS["results"], "multirun_summary.csv"), index=False)

# ---------------------------------------------------------------------------------------------
# UJI SIGNIFIKANSI: paired t-test + Wilcoxon (antar run, seed berpasangan) dan McNemar exact (prediksi uji)
# ---------------------------------------------------------------------------------------------
STAT_METRICS = ["accuracy", "f1_score", "fnr", "roc_auc"]
paired_df = paired_run_tests(rec_df, STAT_METRICS)
paired_df.to_csv(os.path.join(ARTIFACT_DIRS["results"], "stat_paired_runs.csv"), index=False)
dep_idx = {"A": 0, "B": iB, "C": iC, "D": iD, "E": iD}
preds_dep = {m: runs_store[m][dep_idx[m]]["res"]["_pred"] for m in "ABCDE"}
mc_dep = mcnemar_table(y_test.values, preds_dep)
mc_dep.to_csv(os.path.join(ARTIFACT_DIRS["results"], "stat_mcnemar_deployed.csv"), index=False)
mc_runs = mcnemar_per_run(y_test.values, {m: [runs_store[m][i]["res"]["_pred"] for i in range(N_RUNS)] for m in "ABCDE"})
mc_runs["signifikan_0.05_tanpa_koreksi"] = mc_runs["p_value"] < 0.05
mc_runs.to_csv(os.path.join(ARTIFACT_DIRS["results"], "stat_mcnemar_per_run.csv"), index=False)
np.savez_compressed(os.path.join(ARTIFACT_DIRS["results"], "test_predictions.npz"), y_test=y_test.values,
                    **{f"{m}_run{i+1}": runs_store[m][i]["res"]["_pred"] for m in "ABCDE" for i in range(N_RUNS)})
print("\nUji berpasangan antar run (Holm; n_run =", N_RUNS, "- Wilcoxon exact n=5 tidak bisa menghasilkan p < 0,0625):")
print(paired_df[paired_df["Metrik"].isin(["accuracy", "f1_score"])][["Metrik", "Pasangan", "selisih_rata2_pp", "p_ttest", "p_ttest_holm",
                                                                      "p_wilcoxon", "p_wilcoxon_holm"]].round(4).to_string(index=False))
print("\nMcNemar exact pada prediksi uji model yang dideploy (Holm):")
print(mc_dep.round(4).to_string(index=False))
n_sig = int(mc_runs["signifikan_0.05_tanpa_koreksi"].sum())
print(f"McNemar per run: {n_sig} dari {len(mc_runs)} perbandingan berpasangan p<0,05 tanpa koreksi (7 pasangan x {N_RUNS} run)")

# ---------------------------------------------------------------------------------------------
# GRAFIK
# ---------------------------------------------------------------------------------------------
COLORS = {"A": "#95a5a6", "B": "#3498db", "C": "#9b59b6", "D": "#27ae60", "E": "#e67e22"}


def convergence_plot(runs, key_best, title, ylabel, xlabel, path, marker):
    plt.figure(figsize=(8, 4))
    for r in runs:
        plt.plot(range(1, len(r["history"]) + 1), r["history"], marker=marker, alpha=0.55,
                 label=f"Run {r['run']} ({key_best}={r[key_best]:.4f})")
    mean_curve = np.mean([r["history"] for r in runs], axis=0)
    plt.plot(range(1, len(mean_curve) + 1), mean_curve, color="black", lw=2.5, ls="--", label="Rata-rata semua run")
    plt.title(title, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.show()
    plt.close()


convergence_plot(ga_runs_data, "best_fitness", f"Kurva Konvergensi GA Multi-Run (n={N_RUNS})", "Fitness Score",
                 "Generasi", os.path.join(ARTIFACT_DIRS["figures"], "ga_convergence.png"), "o")
convergence_plot(pso_D_runs, "global_best_fitness", f"Kurva Konvergensi PSO Multi-Run (Model D, n={N_RUNS})",
                 "CV Accuracy (gBest)", "Iterasi Swarm", os.path.join(ARTIFACT_DIRS["figures"], "pso_convergence.png"), "s")
convergence_plot(pso_C_runs, "global_best_fitness", f"Kurva Konvergensi PSO Multi-Run (Model C, n={N_RUNS})",
                 "CV Accuracy (gBest)", "Iterasi Swarm", os.path.join(ARTIFACT_DIRS["figures"], "pso_C_convergence.png"), "s")

# Perbandingan A-E: rata-rata ± std (batang) + titik tiap run
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, key in zip(axes, ["accuracy", "f1_score"]):
    for j, mid in enumerate("ABCDE"):
        v = rec_df.loc[rec_df["Model"] == mid, key].values * 100
        ax.bar(j, v.mean(), yerr=std1(v), capsize=5, color=COLORS[mid], width=0.55, alpha=0.9)
        ax.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, color="black", s=14, zorder=3)
        ax.text(j, v.max() + 0.35, f"{v.mean():.2f}±{std1(v):.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["A\nBaseline", "B\nGA+NN", "C\nPSO+NN", "D\nGA+PSO+NN", "E\nD+Fuzzy"])
    lo = float(np.floor(rec_df[key].min() * 100 - 1.5))
    ax.set_ylim(lo, 100)
    ax.set_ylabel("Accuracy (%)" if key == "accuracy" else "F1-Unstable (%)")
    ax.set_title(("Accuracy" if key == "accuracy" else "F1 kelas Unstable") + f" — rata-rata ± std ({N_RUNS} run)", fontweight="bold")
fig.text(0.5, 0.005, "Titik hitam = nilai tiap run; sumbu-y dipotong agar selisih terlihat.", ha="center", fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(os.path.join(ARTIFACT_DIRS["figures"], "model_pipeline_comparison.png"), dpi=300)
plt.show()
plt.close()

# Confusion matrix model yang dideploy (A-E)
dep_res = {"A": runs_store["A"][0]["res"], "B": runs_store["B"][iB]["res"], "C": runs_store["C"][iC]["res"],
           "D": runs_store["D"][iD]["res"], "E": runs_store["E"][iD]["res"]}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
for ax, mid in zip(axes, "ABCDE"):
    sns.heatmap(np.array(dep_res[mid]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Unstable", "Stable"], yticklabels=["Unstable", "Stable"], ax=ax)
    ax.set_title(f"Model {mid}\nFNR={dep_res[mid]['fnr']*100:.2f}%", fontweight="bold", fontsize=10)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACT_DIRS["figures"], "confusion_matrices_AE.png"), dpi=300)
plt.show()
plt.close()

# Distribusi keputusan fuzzy terhadap label asli
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(LEVELS))
ax.bar(x - 0.2, crosstab["unstable"].values, 0.4, label="Label asli: unstable", color="#e74c3c")
ax.bar(x + 0.2, crosstab["stable"].values, 0.4, label="Label asli: stable", color="#2ecc71")
for xi, (a, b) in enumerate(zip(crosstab["unstable"].values, crosstab["stable"].values)):
    ax.text(xi - 0.2, a + 8, str(a), ha="center", fontsize=9)
    ax.text(xi + 0.2, b + 8, str(b), ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(LEVELS)
ax.set_ylabel("Jumlah sampel uji")
ax.set_title("Keputusan Fuzzy (Model E) vs Label Asli — data uji", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACT_DIRS["figures"], "fuzzy_decision_distribution.png"), dpi=300)
plt.show()
plt.close()

# ROC & Precision-Recall (model yang dideploy; skor = P(Unstable), Model E = risk score fuzzy)
roc_pr_figure(Y_POS_TEST, {m: runs_store[m][dep_idx[m]]["res"]["_score"] for m in "ABCDE"},
              os.path.join(ARTIFACT_DIRS["figures"], "roc_pr_curves.png"))
# Frekuensi seleksi fitur GA
feature_frequency_figure(sel_freq, N_RUNS, best_ga["selected_features"],
                         os.path.join(ARTIFACT_DIRS["figures"], "ga_feature_frequency.png"))
# Confusion matrix agregat seluruh run (tidak bergantung pada satu run terpilih)
pooled_confusion_figure({m: np.sum([runs_store[m][i]["res"]["confusion_matrix"] for i in range(N_RUNS)], axis=0) for m in "ABCDE"},
                        os.path.join(ARTIFACT_DIRS["figures"], "confusion_matrices_pooled.png"))

# ---------------------------------------------------------------------------------------------
# JEJAK LINGKUNGAN (reproducibility): versi library tersimpan agar pickle bisa dimuat dengan versi yang sama
# ---------------------------------------------------------------------------------------------
env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
       "pandas": pd.__version__, "joblib": joblib.__version__, "seed": SEED, "run_seed_step": RUN_SEED_STEP,
       "n_runs": N_RUNS, "smoke_mode": SMOKE_MODE, "runtime_seconds": round(time.time() - T0),
       "timestamp": datetime.now().isoformat(timespec="seconds")}
with open(os.path.join(ARTIFACT_DIRS["results"], "environment.json"), "w") as f:
    json.dump(env, f, indent=2)

print("\n=== SELURUH EKSPERIMEN (MODEL A, B, C, D, E) SELESAI ===")
print(f"Waktu total: {time.time() - T0:.0f} detik | run independen per model: {N_RUNS} | std = sampel (ddof=1)")
print("Model terdeploy: A=run1 (seed 42, tanpa tuning) | B,C,D = run dengan fitness CV tertinggi "
      f"(B=run {iB+1}, C=run {iC+1}, D=run {iD+1}) | E = D + Fuzzy")
print("\nRingkasan (rata-rata ± std dari semua run; kelas positif = Unstable):")
print(comp_df.to_string(index=False))
print("\nBest / Mean / Std per metrik:")
print(pd.DataFrame(long_rows).to_string(index=False))
