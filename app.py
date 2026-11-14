import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.fuzzy.grid_fuzzy import SmartGridFuzzySystem

st.set_page_config(
    page_title="Smart Grid Stability Assessment | Kelompok 2 ITK",
    page_icon="⚡",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    scaler = joblib.load("artifacts/scalers/scaler.joblib")
    model_A = joblib.load("artifacts/models/model_A.joblib")
    model_B = joblib.load("artifacts/models/model_B.joblib")
    model_C = joblib.load("artifacts/models/model_C.joblib")
    model_D = joblib.load("artifacts/models/model_D.joblib")
    comp_df = pd.read_csv("artifacts/results/pipeline_comparison.csv")
    with open("artifacts/results/ga_multirun_stats.json") as f:
        ga_stats = json.load(f)
    with open("artifacts/results/pso_multirun_stats.json") as f:
        pso_stats = json.load(f)
    return scaler, model_A, model_B, model_C, model_D, comp_df, ga_stats, pso_stats

@st.cache_data
def load_dataset():
    path = "/content/Data_for_UCI_named.csv" if os.path.exists("/content/Data_for_UCI_named.csv") else "Data_for_UCI_named.csv"
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_extra():
    """Artefak tambahan hasil multi-run, evaluasi fuzzy, dan jejak lingkungan (opsional; aplikasi tetap jalan jika tidak ada)."""
    def _json(p):
        return json.load(open(p)) if os.path.exists(p) else None
    def _csv(p):
        return pd.read_csv(p) if os.path.exists(p) else None
    r = "artifacts/results/"
    return {
        "summary": _csv(r + "multirun_summary.csv"), "runs": _csv(r + "multirun_metrics.csv"),
        "fuzzy_eval": _json(r + "fuzzy_evaluation.json"), "pso_C": _json(r + "pso_C_multirun_stats.json"),
        "env": _json(r + "environment.json"),
        "paired": _csv(r + "stat_paired_runs.csv"), "mcnemar": _csv(r + "stat_mcnemar_deployed.csv"),
        "mcnemar_runs": _csv(r + "stat_mcnemar_per_run.csv"),
    }

scaler, model_A, model_B, model_C, model_D, comp_df, ga_stats, pso_stats = load_artifacts()
extra = load_extra()
df_raw = load_dataset()
fuzzy_engine = SmartGridFuzzySystem()

import sklearn
if extra["env"] and extra["env"].get("scikit-learn") != sklearn.__version__:
    st.sidebar.warning(f"Model dilatih dengan scikit-learn {extra['env'].get('scikit-learn')}, "
                       f"aplikasi memakai {sklearn.__version__}. Samakan versi di requirements.txt.")
from matplotlib.patches import Wedge

RISK_BANDS = [("Secure", 0, 30, "#2ecc71"), ("Alert", 30, 55, "#f1c40f"), ("Unstable", 55, 78, "#e67e22"), ("Critical", 78, 100, "#e74c3c")]


def draw_gauge(score: float):
    """Gauge setengah lingkaran untuk Grid Risk Score (batas level = batas keputusan fuzzy)."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for name, lo, hi, col in RISK_BANDS:
        ax.add_patch(Wedge((0, 0), 1.0, 180 - hi * 1.8, 180 - lo * 1.8, width=0.32, facecolor=col, edgecolor="white"))
        mid = np.deg2rad(180 - (lo + hi) / 2 * 1.8)
        ax.text(0.84 * np.cos(mid), 0.84 * np.sin(mid), name, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    ang = np.deg2rad(180 - float(np.clip(score, 0, 100)) * 1.8)
    ax.plot([0, 0.62 * np.cos(ang)], [0, 0.62 * np.sin(ang)], color="#2c3e50", lw=3)
    ax.add_patch(plt.Circle((0, 0), 0.06, color="#2c3e50"))
    ax.text(0, -0.18, f"{score:.1f} / 100", ha="center", fontsize=13, fontweight="bold")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.3, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def short_rule(rule: str) -> str:
    return (rule.replace("IF Prob_Unstable is ", "P=").replace(" AND Grid_Stress is ", " & S=").replace(" THEN Risk is ", " → "))


st.sidebar.title("⚡ Smart Grid AI System")
st.sidebar.caption("Tugas Besar Kecerdasan Buatan — Kelompok 2 (ITK)")
menu = st.sidebar.radio(
    "Navigasi Dashboard:",
    [
        "1. Project Overview",
        "2. Dataset Explorer",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network (MLP)",
        "6. Fuzzy Inference System",
        "7. Prediction & Simulation",
        "8. Model Comparison (A-E)"
    ]
)

# 1. PROJECT OVERVIEW
if menu == "1. Project Overview":
    st.title("⚡ Smart Grid Stability Assessment (Hybrid GA-PSO-MLP-Fuzzy)")
    st.markdown("**Mata Kuliah:** Kecerdasan Buatan (TE2514031) — Institut Teknologi Kalimantan")

    col1, col2 = st.columns([1.15, 1])
    with col1:
        st.subheader("👥 Anggota Kelompok 2")
        st.table(pd.DataFrame({
            "NIM": ["04231076", "04231074", "04231031", "04231041"],
            "Nama Mahasiswa": ["Rehan Gathfan", "Rafi Muhammad Akbar", "Fariz Ridhwan", "Irvan Saputra"]
        }))
        st.subheader("🎯 Latar Belakang Masalah & Dataset")
        st.write(
            "Kestabilan jaringan listrik pintar (Smart Grid) 4-node star (1 pembangkit, 3 konsumen) dipengaruhi oleh "
            "waktu reaksi node (`tau1`–`tau4`), keseimbangan daya aktif (`p1`–`p4` dengan hukum kekekalan daya p1+p2+p3+p4=0), "
            "dan elastisitas harga/damping (`g1`–`g4`). Dataset UCI ID 471 memiliki 10.000 simulasi dengan ketidakseimbangan "
            "kelas (63.8% Unstable vs 36.2% Stable), sehingga evaluasi mengutamakan Precision, Recall, dan F1-Score selain Accuracy."
        )

    with col2:
        st.subheader("🏗️ Diagram Arsitektur Hybrid System (Model E)")
        st.graphviz_chart("""
        digraph G {
            rankdir=TB;
            node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
            D [label="1. Dataset UCI ID 471\n(10.000 sampel, 12 fitur fisik)", fillcolor="#ebf5fb", color="#2980b9"];
            P [label="2. Preprocessing & Splitting\n(Drop 'stab', Stratified 85:15, StandardScaler)", fillcolor="#eafaf1", color="#27ae60"];
            GA [label="3. Genetic Algorithm (GA)\n(Seleksi Parameter Grid Paling Informatif)", fillcolor="#fef9e7", color="#f39c12"];
            PSO [label="4. Particle Swarm Optimization (PSO)\n(Optimasi Hidden Units, LR & Alpha MLP)", fillcolor="#f5eef8", color="#8e44ad"];
            NN [label="5. Multi-Layer Perceptron (MLP)\n(Prediksi Probabilitas Stable vs Unstable)", fillcolor="#fdedec", color="#c0392b"];
            FZ [label="6. Mamdani Fuzzy Inference System\n(Output: Secure | Alert | Unstable | Critical)", fillcolor="#e8f8f5", color="#16a085"];
            UI [label="7. Streamlit Decision Dashboard\n(Simulasi Real-Time & Analisis Eksperimen)", fillcolor="#f4f6f7", color="#2c3e50"];
            D -> P -> GA -> PSO -> NN -> FZ -> UI;
        }
        """)

# 2. DATASET EXPLORER
elif menu == "2. Dataset Explorer":
    st.title("📊 Dataset Explorer — Electrical Grid Stability (UCI ID 471)")
    if df_raw is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sampel", f"{df_raw.shape[0]:,}")
        c2.metric("Fitur Input", "12 Variabel")
        c3.metric("Missing Values", int(df_raw.isnull().sum().sum()))
        c4.metric("Rasio Stable / Unstable", f"{(df_raw['stabf']=='stable').mean()*100:.1f}% / {(df_raw['stabf']=='unstable').mean()*100:.1f}%")

        st.subheader("Statistik Deskriptif 12 Fitur Fisika")
        st.dataframe(df_raw.drop(columns=["stab", "stabf"]).describe().T, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Distribusi Target (`stabf`)")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.countplot(data=df_raw, x="stabf", palette=["#e74c3c", "#2ecc71"], ax=ax)
            for p in ax.patches:
                ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width()/2., p.get_height()),
                            ha="center", va="bottom", fontweight="bold")
            st.pyplot(fig)
        with col_b:
            st.subheader("Korelasi Antar Fitur")
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(df_raw.drop(columns=["stab", "stabf"]).corr(), cmap="coolwarm", center=0, ax=ax)
            st.pyplot(fig)

        st.subheader("Distribusi Waktu Reaksi (`tau1`) & Elastisitas (`g1`) Berdasarkan Status Stabilitas")
        fig2, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        sns.boxplot(data=df_raw, x="stabf", y="tau1", palette=["#e74c3c", "#2ecc71"], ax=axes[0])
        axes[0].set_title("Distribusi tau1 vs Stabilitas")
        sns.boxplot(data=df_raw, x="stabf", y="g1", palette=["#e74c3c", "#2ecc71"], ax=axes[1])
        axes[1].set_title("Distribusi g1 vs Stabilitas")
        plt.tight_layout()
        st.pyplot(fig2)
    else:
        st.warning("File Data_for_UCI_named.csv tidak ditemukan di direktori aplikasi.")

# 3. GA OPTIMIZATION
elif menu == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (GA) — Feature Selection")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Best Fitness ({len(ga_stats['runs'])} Runs)", f"{ga_stats['best_fitness']:.4f}")
    c2.metric("Mean Fitness", f"{ga_stats['mean_fitness']:.4f}")
    c3.metric("Std Deviation", f"{ga_stats['std_fitness']:.4f}")

    col_p, col_c = st.columns([1, 1.3])
    with col_p:
        st.subheader("Parameter Genetic Algorithm (GA)")
        st.json(ga_stats.get("ga_parameters", {}))
        st.success(f"**Fitur Terpilih ({len(ga_stats['selected_features'])}):** {', '.join(ga_stats['selected_features'])}")
        st.error(f"**Fitur Dieliminasi ({len(ga_stats['eliminated_features'])}):** {', '.join(ga_stats['eliminated_features']) if ga_stats['eliminated_features'] else 'Tidak ada'}")

    with col_c:
        st.subheader("Representasi Kromosom Biner Terbaik")
        all_feats = model_A["selected_features"]
        chrom_df = pd.DataFrame({
            "Fitur": all_feats,
            "Gen (Chromosome)": ga_stats["best_chromosome"],
            "Status": ["Terpilih (1)" if g == 1 else "Dieliminasi (0)" for g in ga_stats["best_chromosome"]]
        })
        st.dataframe(chrom_df, use_container_width=True)

    st.subheader("Kurva Konvergensi Multi-Run GA")
    st.image("artifacts/figures/ga_convergence.png", use_container_width=True)

    if ga_stats.get("feature_selection_frequency"):
        st.subheader("Frekuensi Fitur Terpilih Antar Run GA")
        if os.path.exists("artifacts/figures/ga_feature_frequency.png"):
            st.image("artifacts/figures/ga_feature_frequency.png", use_container_width=True)
        else:
            st.bar_chart(pd.Series(ga_stats["feature_selection_frequency"], name="Proporsi run yang memilih fitur"))
        st.caption("Fitur yang dipilih di hampir semua run adalah fitur paling informatif; fitur yang sering "
                   "berganti antar run (mis. p1..p4) menandakan kontribusi marginal. Standar deviasi memakai ddof=1.")

# 4. PSO OPTIMIZATION
elif menu == "4. PSO Optimization":
    st.title("🐝 Particle Swarm Optimization (PSO) — Hyperparameter Tuning")
    c1, c2, c3 = st.columns(3)
    c1.metric("Global Best CV Accuracy", f"{pso_stats['best_fitness']*100:.2f}%")
    c2.metric("Mean CV Accuracy", f"{pso_stats['mean_fitness']*100:.2f}%")
    c3.metric("Std Deviation", f"{pso_stats['std_fitness']*100:.3f}%")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Parameter Swarm PSO")
        st.json(pso_stats.get("swarm_parameters", {}))
    with col2:
        st.subheader("Ruang Pencarian (Search Space)")
        if pso_stats.get("search_scale"):
            st.caption("Skala sampling: " + ", ".join(f"{k}={v}" for k, v in pso_stats["search_scale"].items()))
        st.json(pso_stats.get("search_space", {
            "hidden_layer_1": [16, 128],
            "hidden_layer_2": [8, 64],
            "learning_rate_init": [0.0005, 0.02],
            "alpha": [0.00001, 0.01]
        }))
    with col3:
        st.subheader("Hyperparameter Terbaik (Model D)")
        st.json(pso_stats["best_hyperparameters"])

    st.subheader("Kurva Konvergensi Swarm Multi-Run PSO (Model D)")
    st.image("artifacts/figures/pso_convergence.png", use_container_width=True)
    if extra["pso_C"]:
        with st.expander("PSO untuk Model C (12 fitur penuh) — multi-run"):
            pc = extra["pso_C"]
            k1, k2, k3 = st.columns(3)
            k1.metric("Global Best CV Accuracy", f"{pc['best_fitness']*100:.2f}%")
            k2.metric("Mean CV Accuracy", f"{pc['mean_fitness']*100:.2f}%")
            k3.metric("Std Deviation", f"{pc['std_fitness']*100:.3f}%")
            st.json(pc["best_hyperparameters"])
            if os.path.exists("artifacts/figures/pso_C_convergence.png"):
                st.image("artifacts/figures/pso_C_convergence.png", use_container_width=True)

# 5. NEURAL NETWORK (MLP)
elif menu == "5. Neural Network (MLP)":
    st.title("🧠 Neural Network Architecture & Evaluation (Model D)")
    hp = model_D["best_hyperparameters"]
    m_d = model_D["metrics"]

    st.info(
        f"**Alasan Pemilihan Arsitektur MLP:** Data UCI Electrical Grid Stability berbentuk tabular non-linear "
        f"berdimensi tetap (12 parameter fisika tanpa ketergantungan urutan waktu/spasial). Multi-Layer Perceptron (MLP) "
        f"dengan arsitektur optimal PSO **({hp['hidden_layer_1']}, {hp['hidden_layer_2']})** mampu memetakan batas keputusan "
        f"non-linear persamaan diferensial sistem tenaga secara efisien."
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Parameter", f"{m_d['n_params']:,}")
    c2.metric("Accuracy", f"{m_d['accuracy']*100:.2f}%")
    c3.metric("Precision (Unstable)", f"{m_d['precision']*100:.2f}%")
    c4.metric("Recall (Unstable)", f"{m_d['recall']*100:.2f}%")
    c5.metric("F1 (Unstable)", f"{m_d['f1_score']*100:.2f}%")
    c6.metric("FNR (Unstable lolos)", f"{m_d['fnr']*100:.2f}%")
    st.caption("Kelas positif = Unstable (kelas risiko). Accuracy tidak dipakai sendirian karena kelas tidak seimbang (63,8% Unstable).")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Training Loss & Validation Curve (Model D)")
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(m_d["loss_curve"], color="#e67e22", lw=2, label="Training Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Training Loss", color="#e67e22")
        if m_d.get("val_scores"):
            ax2 = ax1.twinx()
            ax2.plot(m_d["val_scores"], color="#27ae60", lw=2, linestyle="--", label="Validation Score")
            ax2.set_ylabel("Validation Accuracy", color="#27ae60")
        ax1.set_title("Kurva Pelatihan & Validasi MLP Optimal")
        st.pyplot(fig)
    with col2:
        st.subheader("Confusion Matrix (Model D)")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(np.array(m_d["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Unstable", "Stable"], yticklabels=["Unstable", "Stable"], ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)

# 6. FUZZY INFERENCE SYSTEM
elif menu == "6. Fuzzy Inference System":
    st.title("🎛️ Fuzzy Inference System — Grid Risk Decision Support (Model E)")
    st.markdown(
        """
        - **Linguistic Variables Input 1 (`Prob_Unstable`):** `Low` [0–0.45], `Medium` [0.30–0.70], `High` [0.55–1.0] (dari output probabilitas MLP).
        - **Linguistic Variables Input 2 (`Grid_Stress`):** `Low` [0–0.45], `Moderate` [0.30–0.75], `High` [0.60–1.0] (indeks stres fisik parameter `tau` & `g`).
        - **Linguistic Variables Output (`Grid_Risk`):** **`Secure`** (0–30), **`Alert`** (30–55), **`Unstable`** (55–78), **`Critical`** (78–100).
        - **Metode Inferensi & Defuzzifikasi:** Mamdani Min-Max Implication dengan defuzzifikasi **Centroid (Center of Gravity)**.
        """
    )
    st.image("artifacts/figures/fuzzy_membership_functions.png", use_container_width=True)

    st.subheader("Fuzzy Rule Base (9 Aturan Mamdani)")
    rules_df = pd.DataFrame(
        [(r[0], r[1], r[2]) for r in fuzzy_engine.rules],
        columns=["IF Prob_Unstable", "AND Grid_Stress (tau & g)", "THEN Grid_Risk"]
    )
    st.table(rules_df)

    fe = extra["fuzzy_eval"]
    if fe:
        st.subheader("Evaluasi Kuantitatif Fuzzy (Model E) pada Seluruh Data Uji")
        st.caption(fe["mapping_rule"])
        ct = pd.DataFrame(fe["decision_vs_true_label"]).T.rename(columns={"unstable": "Label asli: unstable", "stable": "Label asli: stable"})
        ca, cb = st.columns([1, 1.2])
        with ca:
            st.dataframe(ct, use_container_width=True)
            md, me = fe["model_D_deployed_metrics"], fe["model_E_deployed_metrics"]
            st.table(pd.DataFrame({
                "Model D (MLP)": [f"{md['accuracy']*100:.2f}%", f"{md['recall']*100:.2f}%", f"{md['fnr']*100:.2f}%"],
                "Model E (D + Fuzzy)": [f"{me['accuracy']*100:.2f}%", f"{me['recall']*100:.2f}%", f"{me['fnr']*100:.2f}%"],
            }, index=["Accuracy", "Recall (Unstable)", "FNR (Unstable lolos)"]))
        with cb:
            st.image("artifacts/figures/fuzzy_decision_distribution.png", use_container_width=True)
        pv = fe.get("post_prediction_validation_stab")
        if pv:
            st.markdown("**Validasi pasca-prediksi terhadap nilai kontinu `stab` (tidak dipakai untuk pelatihan/seleksi apa pun)**")
            names = {"risk_score_vs_stab": "Risk score fuzzy vs stab (seluruh uji)", "p_unstable_D_vs_stab": "P(Unstable) Model D vs stab",
                     "risk_score_vs_stab_within_unstable": "Risk score vs stab, hanya kelas unstable",
                     "risk_score_vs_stab_within_stable": "Risk score vs stab, hanya kelas stable"}
            st.dataframe(pd.DataFrame([{"Pasangan": names[k], "Pearson": round(v["pearson"], 3), "Spearman": round(v["spearman"], 3)}
                                       for k, v in pv["mean_over_runs"].items()]), use_container_width=True)
            st.caption("Rata-rata semua run. Korelasi keseluruhan tinggi karena fuzzy memisahkan dua kelas; di dalam satu kelas korelasinya lemah "
                       "karena risk score cepat jenuh (sebagian besar sampel unstable bernilai ≈ 90).")

# 7. PREDICTION & SIMULATION
elif menu == "7. Prediction & Simulation":
    st.title("🔮 Simulasi Prediksi Stabilitas & Keputusan Fuzzy (Model E)")
    tab1, tab2 = st.tabs(["🎚️ Simulasi Input Manual", "📂 Upload Batch CSV"])

    all_feats = model_A["selected_features"]
    sel_feats = model_D["selected_features"]

    with tab1:
        st.subheader("Atur Parameter Fisik Smart Grid")
        PRESETS = {"Manual": None, "Aman (tau & g rendah)": (1.5, 0.15), "Nominal": (5.0, 0.5), "Stres tinggi (tau & g tinggi)": (9.0, 0.95)}

        def apply_preset():
            p = PRESETS[st.session_state["preset"]]
            if p:
                for i in range(1, 5):
                    st.session_state[f"tau{i}"] = float(p[0])
                    st.session_state[f"g{i}"] = float(p[1])

        for i in range(1, 5):
            st.session_state.setdefault(f"tau{i}", 5.0)
            st.session_state.setdefault(f"g{i}", 0.5)
        st.selectbox("Preset skenario (mengisi slider tau dan g)", list(PRESETS), key="preset", on_change=apply_preset)
        auto_balance = st.checkbox("Terapkan Hukum Kekekalan Daya Fisik Dataset UCI 471 (p1 = -(p2 + p3 + p4))", value=True)
        c1, c2, c3 = st.columns(3)
        raw_vals = {}
        with c1:
            st.markdown("**Waktu Reaksi Node (`tau1` - `tau4`)**")
            for i in range(1, 5):
                raw_vals[f"tau{i}"] = st.slider(f"tau{i} (detik)", 0.5, 10.0, step=0.1, key=f"tau{i}")
        with c2:
            st.markdown("**Daya Aktif (`p1` - `p4`)**")
            for i in range(2, 5):
                raw_vals[f"p{i}"] = st.slider(f"p{i} (Consumer)", -2.0, -0.5, -1.25, 0.05)
            if auto_balance:
                raw_vals["p1"] = round(-(raw_vals["p2"] + raw_vals["p3"] + raw_vals["p4"]), 4)
                st.metric("p1 (Supplier Auto-Balanced)", f"{raw_vals['p1']:.2f} MW")
            else:
                raw_vals["p1"] = st.slider("p1 (Supplier)", 1.5, 6.0, 3.75, 0.1)
        with c3:
            st.markdown("**Elastisitas / Damping (`g1` - `g4`)**")
            for i in range(1, 5):
                raw_vals[f"g{i}"] = st.slider(f"g{i} (1/detik)", 0.05, 1.0, step=0.02, key=f"g{i}")

        input_df = pd.DataFrame([raw_vals])[all_feats]
        scaled_df = pd.DataFrame(scaler.transform(input_df), columns=all_feats)
        prob_unstable = float(model_D["model"].predict_proba(scaled_df[sel_feats])[0][0])
        fuzzy_out = fuzzy_engine.evaluate(prob_unstable, raw_vals)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prediksi NN (Model D)", "UNSTABLE" if prob_unstable >= 0.5 else "STABLE")
        r2.metric("Probabilitas Unstable", f"{prob_unstable*100:.2f}%")
        r3.metric("Fuzzy Risk Score", f"{fuzzy_out['risk_score']} / 100")
        r4.metric("Keputusan Grid Risk", fuzzy_out["decision"].upper())

        if fuzzy_out["decision"] == "Secure":
            st.success(f"**STATUS SECURE:** {fuzzy_out['action']}")
        elif fuzzy_out["decision"] == "Alert":
            st.warning(f"**STATUS ALERT:** {fuzzy_out['action']}")
        else:
            st.error(f"**STATUS {fuzzy_out['decision'].upper()}:** {fuzzy_out['action']}")

        g1c, g2c = st.columns(2)
        with g1c:
            st.subheader("Gauge Grid Risk Score")
            st.pyplot(draw_gauge(fuzzy_out["risk_score"]))
        with g2c:
            st.subheader("Firing Strength Aturan Aktif")
            if fuzzy_out["active_rules"]:
                fs = pd.DataFrame(fuzzy_out["active_rules"])
                fig_fs, ax_fs = plt.subplots(figsize=(5.2, 2.9))
                ax_fs.barh([short_rule(r) for r in fs["Rule"]], fs["Firing Strength"], color="#2a78d6")
                ax_fs.set_xlim(0, 1.05)
                ax_fs.set_xlabel("Firing strength (min dari derajat keanggotaan)")
                ax_fs.tick_params(axis="y", labelsize=7)
                ax_fs.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig_fs)
            else:
                st.info("Tidak ada aturan aktif.")

        st.subheader("Perbandingan Langsung Output Model A–E untuk Input Ini")
        cmp_rows = []
        for nm, mdl in (("A Baseline", model_A), ("B GA+NN", model_B), ("C PSO+NN", model_C), ("D GA+PSO+NN", model_D)):
            feats_m = mdl["selected_features"]
            p_m = float(mdl["model"].predict_proba(scaled_df[feats_m])[0][0])
            cmp_rows.append({"Model": nm, "Jumlah fitur": len(feats_m), "P(Unstable)": f"{p_m*100:.2f}%",
                             "Prediksi": "UNSTABLE" if p_m >= 0.5 else "STABLE", "Keputusan Grid Risk": "—"})
        cmp_rows.append({"Model": "E D+Fuzzy", "Jumlah fitur": len(sel_feats), "P(Unstable)": f"{prob_unstable*100:.2f}%",
                         "Prediksi": "UNSTABLE" if fuzzy_out["decision"] in ("Unstable", "Critical") else "STABLE",
                         "Keputusan Grid Risk": fuzzy_out["decision"].upper()})
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True)
        st.caption("Model E memakai probabilitas Model D ditambah indeks stres fisik; Unstable/Critical dipetakan ke prediksi UNSTABLE.")

        col_r1, col_r2 = st.columns([1.2, 1])
        with col_r1:
            st.subheader("Aturan Fuzzy yang Aktif")
            st.table(pd.DataFrame(fuzzy_out["active_rules"]))
        with col_r2:
            st.subheader("Area Agregasi & Defuzzifikasi Centroid")
            fig_f, ax_f = plt.subplots(figsize=(5.5, 3.2))
            ax_f.fill_between(fuzzy_engine.risk_universe, fuzzy_out["aggregated_mf"], color="#3498db", alpha=0.45, label="Aggregated MF")
            ax_f.axvline(fuzzy_out["risk_score"], color="#e74c3c", lw=2.5, linestyle="--", label=f"Centroid = {fuzzy_out['risk_score']}")
            ax_f.set_xlim(0, 100)
            ax_f.set_ylim(0, 1.1)
            ax_f.set_xlabel("Grid Risk Score [0 - 100]")
            ax_f.legend()
            st.pyplot(fig_f)

    with tab2:
        st.subheader("Prediksi Batch dari File CSV")
        uploaded = st.file_uploader("Upload file CSV dengan kolom tau1..tau4, p1..p4, g1..g4", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing_cols = [c for c in all_feats if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_cols)}")
                st.stop()
            batch_df = batch_df.reset_index(drop=True)
            X_b = batch_df[all_feats]
            X_b_scaled = pd.DataFrame(scaler.transform(X_b), columns=all_feats)
            probs = model_D["model"].predict_proba(X_b_scaled[sel_feats])[:, 0]

            decisions, scores = [], []
            for idx, row in X_b.iterrows():
                res_f = fuzzy_engine.evaluate(float(probs[idx]), row.to_dict())
                scores.append(res_f["risk_score"])
                decisions.append(res_f["decision"])

            out_df = batch_df.copy()
            out_df["NN_Prediction"] = np.where(probs >= 0.5, "unstable", "stable")
            out_df["Prob_Unstable (%)"] = np.round(probs * 100, 2)
            out_df["Fuzzy_Risk_Score"] = scores
            out_df["Fuzzy_Grid_Risk"] = decisions
            st.dataframe(out_df.head(50), use_container_width=True)
            st.download_button("Unduh Hasil Prediksi CSV", out_df.to_csv(index=False), "hasil_prediksi_smart_grid.csv", "text/csv")

# 8. MODEL COMPARISON (A vs B vs C vs D vs E)
elif menu == "8. Model Comparison (A-E)":
    st.title("📈 Perbandingan Eksperimen Wajib (Model A vs B vs C vs D vs E)")
    n_runs = int(extra["runs"]["Run"].max()) if extra["runs"] is not None else 1
    st.markdown(f"Setiap model dijalankan **{n_runs} kali independen** (seed berbeda); tabel menampilkan **rata-rata ± standar deviasi "
                f"(ddof=1)**. Kelas positif = Unstable. Model B/C/D dipilih untuk dashboard berdasarkan fitness CV data train, bukan data uji.")
    st.dataframe(comp_df, use_container_width=True)
    st.image("artifacts/figures/model_pipeline_comparison.png", use_container_width=True)

    st.subheader("Best / Mean / Std per Metrik")
    if extra["summary"] is not None:
        metric_pick = st.selectbox("Metrik", extra["summary"]["Metric"].unique())
        st.dataframe(extra["summary"][extra["summary"]["Metric"] == metric_pick].drop(columns="Metric"), use_container_width=True)

    st.subheader("Kurva ROC dan Precision-Recall (A–E)")
    if os.path.exists("artifacts/figures/roc_pr_curves.png"):
        st.image("artifacts/figures/roc_pr_curves.png", use_container_width=True)

    st.subheader("Confusion Matrix")
    if os.path.exists("artifacts/figures/confusion_matrices_AE.png"):
        st.caption("Model yang dideploy (A–E)")
        st.image("artifacts/figures/confusion_matrices_AE.png", use_container_width=True)
    if os.path.exists("artifacts/figures/confusion_matrices_pooled.png"):
        st.caption("Agregat seluruh run")
        st.image("artifacts/figures/confusion_matrices_pooled.png", use_container_width=True)

    st.subheader("Uji Signifikansi Statistik")
    if extra["paired"] is not None:
        st.markdown("**Uji berpasangan antar run** (seed yang sama; p-value dikoreksi Holm). Dengan n = 5, Wilcoxon exact tidak dapat menghasilkan p < 0,0625.")
        metric_stat = st.selectbox("Metrik uji", extra["paired"]["Metrik"].unique(), key="stat_metric")
        st.dataframe(extra["paired"][extra["paired"]["Metrik"] == metric_stat].drop(columns="Metrik").round(4), use_container_width=True)
    if extra["mcnemar"] is not None:
        st.markdown("**McNemar exact** pada prediksi data uji model yang dideploy (p-value dikoreksi Holm).")
        st.dataframe(extra["mcnemar"].round(4), use_container_width=True)
    if extra["mcnemar_runs"] is not None:
        with st.expander("McNemar per run"):
            st.dataframe(extra["mcnemar_runs"].round(4), use_container_width=True)

    if extra["runs"] is not None:
        with st.expander("Hasil setiap run (data mentah multi-run)"):
            st.dataframe(extra["runs"], use_container_width=True)
    st.info("Selisih antar model yang lebih kecil dari standar deviasi antar-run tidak dapat dianggap perbedaan nyata. "
            "Model E menambahkan lapisan keputusan fuzzy (4 level risiko) di atas Model D; metriknya dihitung dengan "
            "pemetaan {Unstable, Critical} → unstable.")
