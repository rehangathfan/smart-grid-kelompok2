"""Uji signifikansi untuk membandingkan model A-E.

- Run berpasangan (paired t-test dan Wilcoxon): run ke-i semua model memakai seed dan split yang sama.
- McNemar exact: pada prediksi data uji (jumlah sampel yang satu benar sedangkan lainnya salah).
- Koreksi Holm untuk perbandingan berganda.
"""
import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"), ("B", "D"), ("C", "D"), ("D", "E")]


def holm_adjust(pvals):
    """Koreksi Holm-Bonferroni; mengembalikan p-value terkoreksi dengan urutan semula."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """McNemar exact (binomial dua sisi). a_only = hanya A benar, b_only = hanya B benar."""
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    a_only = int((ok_a & ~ok_b).sum())
    b_only = int((~ok_a & ok_b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(stats.binomtest(min(a_only, b_only), n, 0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": p}


def mcnemar_table(y_true, preds: dict, pairs=PAIRS) -> pd.DataFrame:
    """preds: {model_id: array prediksi}. Satu baris per pasangan + p-value Holm."""
    rows = []
    for a, b in pairs:
        r = mcnemar_exact(y_true, preds[a], preds[b])
        rows.append({"Pasangan": f"{a} vs {b}", **r})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_adjust(df["p_value"].values)
    df["signifikan_0.05"] = df["p_holm"] < 0.05
    return df


def mcnemar_per_run(y_true, run_preds: dict, pairs=PAIRS) -> pd.DataFrame:
    """run_preds: {model_id: [array prediksi per run]}. Satu baris per (pasangan, run)."""
    rows = []
    n_runs = len(next(iter(run_preds.values())))
    for a, b in pairs:
        for i in range(n_runs):
            r = mcnemar_exact(y_true, run_preds[a][i], run_preds[b][i])
            rows.append({"Pasangan": f"{a} vs {b}", "Run": i + 1, **r})
    return pd.DataFrame(rows)


def paired_run_tests(records: pd.DataFrame, metrics, pairs=PAIRS) -> pd.DataFrame:
    """records: kolom Model, Run, + metrik. Uji berpasangan per run (n = jumlah run).

    Catatan: dengan n = 5, Wilcoxon exact dua sisi tidak bisa menghasilkan p < 0,0625.
    """
    rows = []
    for m in metrics:
        piv = records.pivot(index="Run", columns="Model", values=m)
        sub = []
        for a, b in pairs:
            d = (piv[a] - piv[b]).values * 100
            n = len(d)
            if np.allclose(d, 0):
                t_p, w_p, t_stat = 1.0, 1.0, 0.0
            else:
                t_stat, t_p = stats.ttest_rel(piv[a].values, piv[b].values)
                w_p = stats.wilcoxon(piv[a].values, piv[b].values, method="exact").pvalue if np.any(d != 0) else 1.0
            sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
            sub.append({"Metrik": m, "Pasangan": f"{a} - {b}", "n_run": n, "selisih_rata2_pp": float(d.mean()),
                        "SD_selisih_pp": sd, "t": float(t_stat), "p_ttest": float(t_p), "p_wilcoxon": float(w_p),
                        "dz": float(d.mean() / sd) if sd > 0 else 0.0})
        sub = pd.DataFrame(sub)
        sub["p_ttest_holm"] = holm_adjust(sub["p_ttest"].values)
        sub["p_wilcoxon_holm"] = holm_adjust(sub["p_wilcoxon"].values)
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out["signifikan_ttest_0.05"] = out["p_ttest_holm"] < 0.05
    return out
