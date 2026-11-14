"""Mengumpulkan semua tabel dan grafik hasil eksperimen untuk laporan PDF dan video demo.

Keluaran: Smart_Grid_Kelompok2_Report_Assets.zip berisi figures/, tables/, json/, dan ringkasan_hasil.md
(ringkasan otomatis; seluruh kalimat berbasis angka dibangkitkan dari file hasil, bukan diketik manual).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import zipfile

import pandas as pd

R, F = "artifacts/results", "artifacts/figures"
ZIP_NAME = "Smart_Grid_Kelompok2_Report_Assets.zip"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def load_json(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


env = load_json("environment.json")
ga = load_json("ga_multirun_stats.json")
psoC = load_json("pso_C_multirun_stats.json")
psoD = load_json("pso_multirun_stats.json")
fe = load_json("fuzzy_evaluation.json")
comp = pd.read_csv(os.path.join(R, "pipeline_comparison.csv"))
summ = pd.read_csv(os.path.join(R, "multirun_summary.csv"))
runs = pd.read_csv(os.path.join(R, "multirun_metrics.csv"))
paired = pd.read_csv(os.path.join(R, "stat_paired_runs.csv"))
mcn = pd.read_csv(os.path.join(R, "stat_mcnemar_deployed.csv"))
mcn_runs = pd.read_csv(os.path.join(R, "stat_mcnemar_per_run.csv"))

n_runs = env["n_runs"]
L = []
A = L.append
A("# Ringkasan Hasil Eksperimen (dibangkitkan otomatis)\n")
A(f"- Run independen per model: **{n_runs}** (seed {env['seed']} + {env['run_seed_step']}·i). Standar deviasi = sampel (ddof=1).")
A(f"- Lingkungan: Python {env['python']}, scikit-learn {env['scikit-learn']}, numpy {env['numpy']}, pandas {env['pandas']}. "
  f"Waktu eksekusi {env['runtime_seconds']} detik.")
A("- Kelas positif = **Unstable**. FNR = proporsi Unstable yang lolos diprediksi Stable.\n")

A("## 1. Perbandingan Model A–E (rata-rata ± std)\n")
A(md_table(comp) + "\n")
A("## 2. Best / Mean / Std per metrik\n")
A(md_table(summ) + "\n")

A("## 3. Genetic Algorithm\n")
A(f"- Parameter: `{json.dumps(ga['ga_parameters'])}`")
A(f"- Fitness best / mean / std: {ga['best_fitness']:.4f} / {ga['mean_fitness']:.4f} / {ga['std_fitness']:.4f}")
A(f"- Fitur terpilih (run terbaik): {', '.join(ga['selected_features'])}; dieliminasi: {', '.join(ga['eliminated_features'])}")
fr = pd.DataFrame({"Fitur": list(ga["feature_selection_frequency"].keys()),
                   f"Terpilih (dari {n_runs} run)": [int(round(v * n_runs)) for v in ga["feature_selection_frequency"].values()]})
A(md_table(fr.sort_values(f"Terpilih (dari {n_runs} run)", ascending=False)) + "\n")

A("## 4. Particle Swarm Optimization\n")
A(f"- Parameter swarm: `{json.dumps(psoD['swarm_parameters'])}`")
A(f"- Ruang pencarian: `{json.dumps(psoD['search_space'])}`; skala: `{json.dumps(psoD.get('search_scale', {}))}`")
for nm, p in (("Model C (12 fitur)", psoC), ("Model D (fitur GA)", psoD)):
    A(f"- {nm}: gBest CV accuracy best / mean / std = {p['best_fitness']:.4f} / {p['mean_fitness']:.4f} / {p['std_fitness']:.4f}; "
      f"hyperparameter terbaik `{json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in p['best_hyperparameters'].items()})}`")
A("")

A("## 5. Model E (Fuzzy) pada seluruh data uji\n")
A(fe["mapping_rule"] + "\n")
ct = pd.DataFrame(fe["decision_vs_true_label"]).T.reset_index().rename(columns={"index": "Keputusan fuzzy"})
A(md_table(ct) + "\n")
pv = fe["post_prediction_validation_stab"]["mean_over_runs"]
A("Korelasi dengan `stab` asli (validasi pasca-prediksi, rata-rata run):\n")
A(md_table(pd.DataFrame([{"Pasangan": k, "Pearson": round(v["pearson"], 3), "Spearman": round(v["spearman"], 3)} for k, v in pv.items()])) + "\n")

A("## 6. Uji signifikansi\n")
sig_t = paired[paired["signifikan_ttest_0.05"]]
sig_m = mcn[mcn["signifikan_0.05"]]
A(f"- Paired t-test (Holm) pada {n_runs} run: **{len(sig_t)}** dari {len(paired)} perbandingan signifikan (α=0,05).")
A(f"- McNemar exact (Holm) pada model yang dideploy: **{len(sig_m)}** dari {len(mcn)} pasangan signifikan.")
A(f"- McNemar per run (tanpa koreksi): {int(mcn_runs['signifikan_0.05_tanpa_koreksi'].sum())} dari {len(mcn_runs)} perbandingan p<0,05.")
if n_runs <= 5:
    A("- Catatan: Wilcoxon exact dua sisi dengan n=5 tidak dapat menghasilkan p < 0,0625, sehingga hanya t-test dan McNemar yang dapat menolak H0 pada α=0,05.")
if len(sig_t) == 0 and len(sig_m) == 0:
    A("- **Kesimpulan statistik:** tidak ada perbedaan antar model yang signifikan; selisih yang terlihat masih dalam rentang derau antar-run.")
A("\n### Uji berpasangan antar run (accuracy dan F1-Unstable)\n")
A(md_table(paired[paired["Metrik"].isin(["accuracy", "f1_score"])].round(4).drop(columns=["t", "dz", "n_run"])) + "\n")
A("### McNemar exact, model yang dideploy\n")
A(md_table(mcn.round(4)) + "\n")

A("## 7. Grafik untuk laporan\n")
figs = sorted(f for f in os.listdir(F) if f.endswith(".png"))
for f in figs:
    A(f"- `figures/{f}`")

os.makedirs("report_assets", exist_ok=True)
with open("report_assets/ringkasan_hasil.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write("report_assets/ringkasan_hasil.md", "ringkasan_hasil.md")
    for f in figs:
        zf.write(os.path.join(F, f), f"figures/{f}")
    for f in sorted(os.listdir(R)):
        if f.endswith(".csv"):
            zf.write(os.path.join(R, f), f"tables/{f}")
        elif f.endswith(".json"):
            zf.write(os.path.join(R, f), f"json/{f}")

print(f"Aset laporan: {ZIP_NAME} ({os.path.getsize(ZIP_NAME):,} bytes) | {len(figs)} grafik")
