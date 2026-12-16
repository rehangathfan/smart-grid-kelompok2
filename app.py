import os
import json
import html
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sklearn
from src.fuzzy.grid_fuzzy import SmartGridFuzzySystem

st.set_page_config(
    page_title="Smart Grid Stability Assessment | Kelompok 2 ITK",
    page_icon="⚡",
    layout="wide",
)

# Styling SCADA Control Room + bingkai rapi untuk gambar PNG laporan
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #151E32;
        border: 1px solid #26344F;
        padding: 12px 14px;
        border-radius: 10px;
        overflow: visible;
    }
    /* Metrik: ukuran fleksibel + boleh turun baris agar angka/label tidak terpotong (elipsis) */
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {
        font-size: clamp(0.72rem, 0.9vw, 0.85rem) !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
        font-size: clamp(1.05rem, 1.5vw, 1.45rem) !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }
    [data-testid="stMetricDelta"] {
        width: auto !important;
        max-width: 100% !important;
        height: auto !important;
        overflow: visible !important;
        align-items: flex-start !important;
        flex-wrap: nowrap !important;
        border-radius: 10px !important;
        padding-right: 8px;
    }
    [data-testid="stMetricDelta"] p, [data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"] {
        white-space: normal !important;
        overflow: visible !important;
        width: auto !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] div {
        font-size: clamp(0.66rem, 0.78vw, 0.76rem) !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
        line-height: 1.3;
    }
    .stButton button p, .stDownloadButton button p { white-space: normal !important; }
    h1 { font-size: clamp(1.5rem, 2.2vw, 2.1rem) !important; overflow-wrap: anywhere; }
    h2, h3 { overflow-wrap: anywhere; }
    [data-testid="stTable"] td, [data-testid="stTable"] th {
        white-space: normal !important;
        word-break: break-word;
        font-size: 0.88rem;
    }
    .status-banner {
        padding: 14px 18px;
        border-radius: 10px;
        font-weight: 600;
        margin: 8px 0 14px 0;
        border-left: 6px solid;
    }
    .finding-box {
        background-color: #151E32;
        border: 1px solid #26344F;
        border-left: 5px solid #00D4FF;
        padding: 14px 18px;
        border-radius: 10px;
        margin: 10px 0 18px 0;
    }
    .repro-badge {
        background-color: #0F172A;
        border: 1px solid #26344F;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        color: #CBD5E1;
        line-height: 1.6;
    }
    [data-testid="stImage"] img {
        border-radius: 10px;
        border: 2px solid #26344F;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Mapping nama kolom internal dataset ke istilah operasional kelistrikan yang mudah dipahami
FEATURE_LABELS = {
    "tau1": "Waktu Reaksi Pembangkit (detik)",
    "tau2": "Waktu Reaksi Konsumen 1 (detik)",
    "tau3": "Waktu Reaksi Konsumen 2 (detik)",
    "tau4": "Waktu Reaksi Konsumen 3 (detik)",
    "p1": "Daya Suplai Pembangkit (MW)",
    "p2": "Beban Daya Konsumen 1 (MW)",
    "p3": "Beban Daya Konsumen 2 (MW)",
    "p4": "Beban Daya Konsumen 3 (MW)",
    "g1": "Kepekaan / Elastisitas Pembangkit (1/detik)",
    "g2": "Kepekaan / Elastisitas Konsumen 1 (1/detik)",
    "g3": "Kepekaan / Elastisitas Konsumen 2 (1/detik)",
    "g4": "Kepekaan / Elastisitas Konsumen 3 (1/detik)",
}

SHORT_LABELS = {
    "tau1": "Waktu Reaksi Pembangkit",
    "tau2": "Waktu Reaksi Konsumen 1",
    "tau3": "Waktu Reaksi Konsumen 2",
    "tau4": "Waktu Reaksi Konsumen 3",
    "p1": "Suplai Daya Pembangkit",
    "p2": "Beban Konsumen 1",
    "p3": "Beban Konsumen 2",
    "p4": "Beban Konsumen 3",
    "g1": "Kepekaan Pembangkit",
    "g2": "Kepekaan Konsumen 1",
    "g3": "Kepekaan Konsumen 2",
    "g4": "Kepekaan Konsumen 3",
}

FEATURE_DICT_DF = pd.DataFrame(
    [
        {
            "Parameter Jaringan": "Waktu Reaksi Node (4 Node)",
            "Peran": "Pembangkit & Konsumen 1–3",
            "Rentang": "0.5 – 10.0 detik",
            "Pengaruh ke Stabilitas": "Makin lama → respons makin lambat → risiko Unstable meningkat",
        },
        {
            "Parameter Jaringan": "Daya Suplai Pembangkit",
            "Peran": "Pembangkit Utama (Node 1)",
            "Rentang": "1.5 – 6.0 MW",
            "Pengaruh ke Stabilitas": "Memenuhi keseimbangan daya: total suplai pembangkit = total beban konsumen",
        },
        {
            "Parameter Jaringan": "Beban Konsumsi Daya",
            "Peran": "Konsumen 1–3",
            "Rentang": "-2.0 – -0.5 MW",
            "Pengaruh ke Stabilitas": "Nilai negatif menandakan daya aktif yang diserap/dikonsumsi pelanggan",
        },
        {
            "Parameter Jaringan": "Koefisien Kepekaan / Elastisitas",
            "Peran": "Pembangkit & Konsumen 1–3",
            "Rentang": "0.05 – 1.00 (1/detik)",
            "Pengaruh ke Stabilitas": "Makin tinggi → kepekaan fluktuasi tinggi → risiko Unstable meningkat",
        },
    ]
)

STATUS_COLORS = {
    "Secure": "#2ecc71",
    "Alert": "#f1c40f",
    "Unstable": "#e67e22",
    "Critical": "#e74c3c",
}

STATUS_RGBA = {
    "Secure": "rgba(46, 204, 113, 0.16)",
    "Alert": "rgba(241, 196, 15, 0.16)",
    "Unstable": "rgba(230, 126, 34, 0.16)",
    "Critical": "rgba(231, 76, 60, 0.18)",
}

MODEL_COLORS = {
    "A": "#94a3b8",
    "B": "#38bdf8",
    "C": "#a855f7",
    "D": "#2ecc71",
    "E": "#f59e0b",
}

MODEL_FULL_NAMES = {
    "A": "Model A (Baseline MLP)",
    "B": "Model B (GA + MLP)",
    "C": "Model C (PSO + MLP)",
    "D": "Model D (GA + PSO + MLP)",
    "E": "Model E (D + Fuzzy)",
}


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
    path = "Data_for_UCI_named.csv"
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def load_extra():
    def _json(p):
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            return json.load(fh)

    def _csv(p):
        return pd.read_csv(p) if os.path.exists(p) else None

    r = "artifacts/results/"
    return {
        "summary": _csv(r + "multirun_summary.csv"),
        "runs": _csv(r + "multirun_metrics.csv"),
        "fuzzy_eval": _json(r + "fuzzy_evaluation.json"),
        "pso_C": _json(r + "pso_C_multirun_stats.json"),
        "env": _json(r + "environment.json"),
        "paired": _csv(r + "stat_paired_runs.csv"),
        "mcnemar": _csv(r + "stat_mcnemar_deployed.csv"),
        "mcnemar_runs": _csv(r + "stat_mcnemar_per_run.csv"),
    }


scaler, model_A, model_B, model_C, model_D, comp_df, ga_stats, pso_stats = load_artifacts()
extra = load_extra()
df_raw = load_dataset()


@st.cache_data
def load_test_split():
    """Baris data uji (15%) dengan split identik pipeline pelatihan; model tidak pernah melihat baris ini."""
    if df_raw is None or not {"stab", "stabf"}.issubset(df_raw.columns):
        return None
    from sklearn.model_selection import train_test_split
    from config import MODEL_CONFIG
    y = df_raw["stabf"].map({"unstable": 0, "stable": 1})
    idx_tr, idx_te = train_test_split(
        df_raw.index, test_size=MODEL_CONFIG["test_size"], random_state=MODEL_CONFIG["random_state"], stratify=y
    )
    return df_raw.loc[idx_te].copy()


df_test = load_test_split()
fuzzy_engine = SmartGridFuzzySystem()

if extra["env"] and extra["env"].get("scikit-learn") != sklearn.__version__:
    st.sidebar.warning(
        f"Model dilatih dengan scikit-learn {extra['env'].get('scikit-learn')}, "
        f"aplikasi memakai {sklearn.__version__}. Samakan versi di requirements.txt."
    )


def short_rule(rule: str) -> str:
    return (
        rule.replace("IF Prob_Unstable is ", "Prob=")
        .replace(" AND Grid_Stress is ", " & Stres=")
        .replace(" THEN Risk is ", " → ")
    )


def predict_prob_unstable_batch(mdl_bundle: dict, scaled_df: pd.DataFrame) -> np.ndarray:
    feats = mdl_bundle["selected_features"]
    classes = list(mdl_bundle["model"].classes_)
    idx_u = classes.index(0) if 0 in classes else 0
    return mdl_bundle["model"].predict_proba(scaled_df[feats])[:, idx_u]


def predict_prob_unstable(mdl_bundle: dict, scaled_df: pd.DataFrame) -> float:
    return float(predict_prob_unstable_batch(mdl_bundle, scaled_df)[0])


def get_model_multirun_stats(runs_df, mid: str, col: str):
    if runs_df is None or col not in runs_df.columns:
        return None, None
    vals = runs_df.loc[runs_df["Model"] == mid, col].values * 100.0
    if len(vals) == 0:
        return None, None
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean_v, std_v


def make_unique_scenario_name(base_name: str, existing_log: list) -> str:
    clean_name = base_name.strip() or f"Skenario {len(existing_log) + 1}"
    existing = {row["Skenario"] for row in existing_log}
    if clean_name not in existing:
        return clean_name
    counter = 2
    while f"{clean_name} ({counter})" in existing:
        counter += 1
    return f"{clean_name} ({counter})"


def render_key_findings_box():
    runs_df = extra["runs"]
    paired_df = extra["paired"]
    mcn_df = extra["mcnemar"]
    if runs_df is None:
        return

    n_runs = int(runs_df["Run"].max())
    grp = runs_df.groupby("Model")[["accuracy", "f1_score", "fnr", "N_Fitur", "Params"]].mean()
    best_acc_m = grp["accuracy"].idxmax()
    best_f1_m = grp["f1_score"].idxmax()
    lowest_fnr_m = grp["fnr"].idxmin()

    feat_a = grp.loc["A", "N_Fitur"]
    feat_d = grp.loc["D", "N_Fitur"]
    elim_cnt = len(ga_stats.get("eliminated_features", []))

    sig_txt = "Data uji signifikansi belum tersedia."
    if paired_df is not None and mcn_df is not None:
        lab = paired_df[paired_df["Metrik"].isin(["accuracy", "f1_score", "fnr"])]
        auc = paired_df[(paired_df["Metrik"] == "roc_auc") & (paired_df["signifikan_ttest_0.05"])]
        n_sig_t = int(lab["signifikan_ttest_0.05"].sum())
        n_sig_m = int(mcn_df["signifikan_0.05"].sum())
        if n_sig_t == 0 and n_sig_m == 0:
            sig_txt = (
                f"Pada metrik berbasis label (Accuracy, F1, FNR) dan α = 0,05 (koreksi Holm), <b>0 dari {len(lab)}</b> uji paired t-test antar-run dan "
                f"<b>0 dari {len(mcn_df)}</b> uji McNemar signifikan — selisih performa antar model masih berada dalam rentang variasi antar-run."
            )
        else:
            sig_txt = (
                f"Pada metrik berbasis label (Accuracy, F1, FNR) dan α = 0,05 (koreksi Holm), <b>{n_sig_t}/{len(lab)}</b> paired t-test "
                f"dan <b>{n_sig_m}/{len(mcn_df)}</b> McNemar exact signifikan."
            )
        if len(auc):
            pairs = ", ".join(auc["Pasangan"].tolist())
            sig_txt += (
                f" ROC-AUC signifikan pada pasangan <b>{pairs}</b>: ini selisih kualitas peringkat skor (skor Model E adalah risk score fuzzy), "
                "bukan selisih kualitas keputusan kelas."
            )

    st.markdown(
        f"""
        <div class="finding-box">
            <b>📌 Ringkasan Temuan Utama ({n_runs} Run Independen):</b>
            <ul style="margin: 8px 0 0 0; padding-left: 20px;">
                <li><b>Performa Tertinggi:</b> Rata-rata Accuracy terbaik diraih <b>{MODEL_FULL_NAMES[best_acc_m]}</b> ({grp.loc[best_acc_m, 'accuracy']*100:.2f}%),
                    F1-Unstable terbaik oleh <b>{MODEL_FULL_NAMES[best_f1_m]}</b> ({grp.loc[best_f1_m, 'f1_score']*100:.2f}%),
                    dan FNR terendah (risiko Unstable lolos terkecil) oleh <b>{MODEL_FULL_NAMES[lowest_fnr_m]}</b> ({grp.loc[lowest_fnr_m, 'fnr']*100:.2f}%).</li>
                <li><b>Efisiensi Seleksi Parameter GA:</b> GA memangkas rata-rata parameter dari <b>{feat_a:.0f}</b> menjadi <b>{feat_d:.1f}</b> parameter
                    ({elim_cnt} parameter dieliminasi pada run GA terbaik) tanpa mengorbankan kinerja deteksi ketidakstabilan.</li>
                <li><b>Signifikansi Statistik:</b> {sig_txt}</li>
                <li><b>Nilai Tambah Model E (Fuzzy):</b> Selain mempertahankan klasifikasi biner setara Model D, lapisan Mamdani FIS mengubah probabilitas kaku menjadi
                    <b>4 level risiko tergradasi</b> (<i>Secure, Alert, Unstable, Critical</i>) dan rekomendasi aksi operasional bagi operator grid. Catatan: karena probabilitas MLP umumnya mendekati 0 atau 1, level <i>Alert</i> dan <i>Unstable</i> jarang terpakai pada data uji (lihat halaman 6).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def draw_plotly_gauge(score: float, decision: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28, "color": "#F1F5F9"}},
            title={"text": f"Grid Risk Score ({decision.upper()})", "font": {"size": 15, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": STATUS_COLORS.get(decision, "#00D4FF"), "thickness": 0.28},
                "bgcolor": "#151E32",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 30], "color": "rgba(46, 204, 113, 0.30)"},
                    {"range": [30, 55], "color": "rgba(241, 196, 15, 0.30)"},
                    {"range": [55, 78], "color": "rgba(230, 126, 34, 0.30)"},
                    {"range": [78, 100], "color": "rgba(231, 76, 60, 0.35)"},
                ],
                "threshold": {"line": {"color": "#FFFFFF", "width": 3}, "thickness": 0.75, "value": score},
            },
        )
    )
    fig.update_layout(height=310, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#F1F5F9"})
    return fig


def draw_star_topology(raw_vals: dict, decision: str):
    coords = {1: (0.0, 0.0), 2: (0.0, 1.0), 3: (-0.87, -0.5), 4: (0.87, -0.5)}
    fig = go.Figure()

    for k in (2, 3, 4):
        x0, y0 = coords[1]
        x1, y1 = coords[k]
        flow = abs(raw_vals[f"p{k}"])
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=2 + flow * 3.5, color="#38BDF8"),
                hoverinfo="text",
                text=f"Aliran Daya Pembangkit → Konsumen {k-1}: {abs(raw_vals[f'p{k}']):.2f} MW",
                showlegend=False,
            )
        )

    xs, ys, colors, sizes, labels, hovers = [], [], [], [], [], []
    for k in range(1, 5):
        x, y = coords[k]
        node_stress = 0.5 * ((raw_vals[f"tau{k}"] - 0.5) / 9.5) + 0.5 * ((raw_vals[f"g{k}"] - 0.05) / 0.95)
        if k == 1:
            col = STATUS_COLORS[decision]
            lbl = f"<b>G1</b><br>{raw_vals['p1']:.2f} MW"
            role = "Pembangkit Utama (Generator)"
            daya_lbl = "Suplai Daya"
        else:
            col = "#e74c3c" if node_stress > 0.7 else "#f1c40f" if node_stress > 0.45 else "#2ecc71"
            lbl = f"<b>C{k-1}</b><br>{raw_vals[f'p{k}']:.2f} MW"
            role = f"Konsumen {k-1}"
            daya_lbl = "Beban Konsumsi"
        xs.append(x)
        ys.append(y)
        colors.append(col)
        sizes.append(56 if k == 1 else 44)
        labels.append(lbl)
        hovers.append(
            f"<b>{role}</b><br>{daya_lbl}: {raw_vals[f'p{k}']:.2f} MW<br>"
            f"Waktu Reaksi: {raw_vals[f'tau{k}']:.2f} detik<br>"
            f"Kepekaan Respons: {raw_vals[f'g{k}']:.2f} (1/detik)<br>"
            f"Indeks Stres Node: {node_stress:.2f}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=labels,
            textposition="middle center",
            textfont=dict(color="#0B1120", size=10),
            hovertext=hovers,
            hoverinfo="text",
            marker=dict(size=sizes, color=colors, line=dict(width=2.5, color="#F8FAFC")),
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text=f"Topologi 4-Node Star Grid — {decision.upper()}", font=dict(size=15, color="#CBD5E1")),
        xaxis=dict(visible=False, range=[-1.35, 1.35]),
        yaxis=dict(visible=False, range=[-1.0, 1.4], scaleanchor="x"),
        height=310,
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


@st.cache_data
def build_fuzzy_surface():
    fz = SmartGridFuzzySystem()
    p_grid = np.linspace(0.0, 1.0, 35)
    s_grid = np.linspace(0.0, 1.0, 35)
    z = np.zeros((len(s_grid), len(p_grid)))
    for i, s in enumerate(s_grid):
        raw_syn = {f"tau{k}": 0.5 + s * 9.5 for k in range(1, 5)}
        raw_syn.update({f"g{k}": 0.05 + s * 0.95 for k in range(1, 5)})
        for j, p in enumerate(p_grid):
            z[i, j] = fz.evaluate(float(p), raw_syn)["risk_score"]

    fig = go.Figure(
        data=[
            go.Surface(
                x=p_grid, y=s_grid, z=z, colorscale="RdYlGn_r", cmin=0, cmax=100, colorbar=dict(title="Risk")
            )
        ]
    )
    fig.update_layout(
        title="3D Mamdani Fuzzy Control Surface (Interaktif — Klik & Putar)",
        scene=dict(
            xaxis_title="Probabilitas Unstable (NN)",
            yaxis_title="Indeks Stres Fisik Jaringan",
            zaxis_title="Risk Score [0-100]",
            bgcolor="#0B1120",
        ),
        height=520,
        margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F1F5F9"},
    )
    return fig


@st.cache_data
def build_fuzzy_mfs_plotly():
    fz = SmartGridFuzzySystem()
    p_x = np.linspace(0, 1, 200)
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Input 1: Probabilitas Unstable (NN)",
            "Input 2: Indeks Stres Fisik Jaringan",
            "Output: Grid Risk Score [0–100]",
        ),
    )

    for term, col in (("Low", "#2ecc71"), ("Medium", "#f1c40f"), ("High", "#e74c3c")):
        fig.add_trace(
            go.Scatter(x=p_x, y=[fz.fuzzify_prob_unstable(v)[term] for v in p_x], name=f"Prob: {term}", line=dict(color=col, width=2.5)),
            row=1, col=1,
        )

    for term, col in (("Low", "#2ecc71"), ("Moderate", "#f1c40f"), ("High", "#e74c3c")):
        fig.add_trace(
            go.Scatter(x=p_x, y=[fz.fuzzify_grid_stress(v)[term] for v in p_x], name=f"Stress: {term}", line=dict(color=col, width=2.5, dash="dot")),
            row=1, col=2,
        )

    out_mfs = fz.output_mfs()
    for term in ("Secure", "Alert", "Unstable", "Critical"):
        fig.add_trace(
            go.Scatter(
                x=fz.risk_universe,
                y=out_mfs[term],
                name=f"Risk: {term}",
                line=dict(color=STATUS_COLORS[term], width=2.5),
                fill="tozeroy",
                fillcolor=STATUS_RGBA[term],
            ),
            row=1, col=3,
        )

    fig.update_layout(
        height=350,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#151E32",
        legend=dict(orientation="h", y=-0.22),
        margin=dict(l=20, r=20, t=45, b=65),
    )
    fig.update_yaxes(title_text="μ (Keanggotaan)", range=[-0.05, 1.08], row=1, col=1)
    fig.update_yaxes(range=[-0.05, 1.08], row=1, col=2)
    fig.update_yaxes(range=[-0.05, 1.08], row=1, col=3)
    return fig


def plot_convergence_plotly(runs: list, key_best: str, title: str, xlabel: str, ylabel: str):
    fig = go.Figure()
    for r in runs:
        x_vals = list(range(1, len(r["history"]) + 1))
        fig.add_trace(
            go.Scatter(x=x_vals, y=r["history"], mode="lines+markers", name=f"Run {r['run']} ({r[key_best]:.4f})", opacity=0.65)
        )
    mean_curve = np.mean([r["history"] for r in runs], axis=0)
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(mean_curve) + 1)),
            y=mean_curve,
            mode="lines",
            name="Rata-rata Semua Run",
            line=dict(color="#00D4FF", width=3, dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        height=390,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#151E32",
        hovermode="x unified",
    )
    return fig


def find_stabilization_plan(raw_vals: dict, all_feats: list):
    pcts = list(range(5, 96, 5))
    cands = []
    for pct in pcts:
        factor = 1.0 - pct / 100.0
        cand = raw_vals.copy()
        for i in range(1, 5):
            cand[f"tau{i}"] = round(max(0.5, raw_vals[f"tau{i}"] * factor), 2)
            cand[f"g{i}"] = round(max(0.05, raw_vals[f"g{i}"] * factor), 2)
        cands.append(cand)

    df_c = pd.DataFrame(cands)[all_feats]
    sc_c = pd.DataFrame(scaler.transform(df_c), columns=all_feats)
    probs = predict_prob_unstable_batch(model_D, sc_c)

    best_fallback = None
    for pct, cand, p_c in zip(pcts, cands, probs):
        fz_c = fuzzy_engine.evaluate(float(p_c), cand)
        if best_fallback is None or fz_c["risk_score"] < best_fallback[3]["risk_score"]:
            best_fallback = (pct, cand, float(p_c), fz_c)
        if fz_c["decision"] == "Secure":
            return True, pct, cand, float(p_c), fz_c
    return False, *best_fallback


def apply_stabilization_to_sliders(cand: dict):
    for i in range(1, 5):
        st.session_state[f"tau{i}"] = float(np.clip(cand[f"tau{i}"], 0.5, 10.0))
        st.session_state[f"g{i}"] = float(np.clip(cand[f"g{i}"], 0.05, 1.0))
    st.session_state["preset"] = "Manual"


def compute_local_sensitivity(scaled_df: pd.DataFrame, sel_feats: list, base_prob: float) -> pd.DataFrame:
    pert_rows = []
    for f in sel_feats:
        r = scaled_df.iloc[0].copy()
        r[f] = 0.0
        pert_rows.append(r)
    pert_df = pd.DataFrame(pert_rows)
    probs_neutral = predict_prob_unstable_batch(model_D, pert_df)
    rows = [
        {
            "Fitur": SHORT_LABELS.get(f, f),
            "Dampak ke P(Unstable) (pp)": round((base_prob - float(pn)) * 100.0, 2),
        }
        for f, pn in zip(sel_feats, probs_neutral)
    ]
    df_imp = pd.DataFrame(rows)
    df_imp["Abs"] = df_imp["Dampak ke P(Unstable) (pp)"].abs()
    return df_imp.sort_values("Abs", ascending=True).drop(columns="Abs")


def build_sensitivity_sweep(raw_vals: dict, param_name: str, all_feats: list):
    lo, hi = (0.5, 10.0) if param_name.startswith("tau") else (0.05, 1.0)
    grid = np.linspace(lo, hi, 40)
    cands = []
    for val in grid:
        cand = raw_vals.copy()
        cand[param_name] = float(val)
        cands.append(cand)
    df_c = pd.DataFrame(cands)[all_feats]
    sc_c = pd.DataFrame(scaler.transform(df_c), columns=all_feats)
    probs = predict_prob_unstable_batch(model_D, sc_c)
    risks = [fuzzy_engine.evaluate(float(p), c)["risk_score"] for p, c in zip(probs, cands)]
    return grid, probs * 100.0, risks


def build_contour_map(raw_vals: dict, x_param: str, y_param: str, all_feats: list):
    x_lo, x_hi = (0.5, 10.0) if x_param.startswith("tau") else (0.05, 1.0)
    y_lo, y_hi = (0.5, 10.0) if y_param.startswith("tau") else (0.05, 1.0)
    xs = np.linspace(x_lo, x_hi, 22)
    ys = np.linspace(y_lo, y_hi, 22)

    cands = []
    for yv in ys:
        for xv in xs:
            cand = raw_vals.copy()
            cand[x_param] = float(xv)
            cand[y_param] = float(yv)
            cands.append(cand)

    df_c = pd.DataFrame(cands)[all_feats]
    sc_c = pd.DataFrame(scaler.transform(df_c), columns=all_feats)
    probs = predict_prob_unstable_batch(model_D, sc_c)
    z = np.array([fuzzy_engine.evaluate(float(p), c)["risk_score"] for p, c in zip(probs, cands)]).reshape(len(ys), len(xs))

    x_short = SHORT_LABELS.get(x_param, x_param)
    y_short = SHORT_LABELS.get(y_param, y_param)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=xs,
            y=ys,
            z=z,
            colorscale="RdYlGn_r",
            zmin=0,
            zmax=100,
            contours=dict(start=0, end=100, size=10, showlabels=True, labelfont=dict(size=10, color="black")),
            colorbar=dict(title="Risk Score"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[raw_vals[x_param]],
            y=[raw_vals[y_param]],
            mode="markers+text",
            text=["Posisi Saat Ini"],
            textposition="top center",
            textfont=dict(color="white", size=11),
            marker=dict(symbol="star", size=17, color="#00D4FF", line=dict(color="black", width=1.5)),
            name="Titik Operasi",
        )
    )
    fig.update_layout(
        title=f"Peta Kontur Batas Stabilitas 2D ({x_short} vs {y_short})",
        xaxis_title=FEATURE_LABELS.get(x_param, x_short),
        yaxis_title=FEATURE_LABELS.get(y_param, y_short),
        height=400,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#151E32",
        showlegend=False,
    )
    return fig


@st.cache_data
def run_fault_simulation(fault_type: str, severity: float, all_feats_tuple: tuple):
    all_feats = list(all_feats_tuple)
    affected_nodes = {
        "Beban Puncak Serentak (Semua Node)": [1, 2, 3, 4],
        "Keterlambatan Respons Pembangkit (Node 1)": [1],
        "Gangguan Konsumen Tunggal (Konsumen 1 / Node 2)": [2],
        "Kegagalan Ganda (Konsumen 1 & 2 / Node 2 & 3)": [2, 3],
    }[fault_type]

    def build_step_input(lvl_val: float, nodes: list, damped: bool):
        sim = {f"tau{i}": 1.8 for i in range(1, 5)}
        sim.update({f"g{i}": 0.18 for i in range(1, 5)})
        sim.update({"p2": -1.25, "p3": -1.25, "p4": -1.25, "p1": 3.75})
        eff_lvl = lvl_val * 0.48 if (damped and lvl_val > 0.40) else lvl_val
        for n in nodes:
            sim[f"tau{n}"] = 0.5 + eff_lvl * 9.3
            sim[f"g{n}"] = 0.05 + eff_lvl * 0.92
        return sim

    raw_steps, prot_steps, phases = [], [], []
    for t in range(1, 25):
        if t <= 6:
            phase, lvl = "1. Normal", 0.12 + 0.02 * t
        elif t <= 14:
            phase, lvl = "2. Gangguan", min(severity, 0.25 + (severity - 0.25) * ((t - 6) / 8.0))
        else:
            phase, lvl = "3. Pemulihan", max(0.15, severity - (severity - 0.15) * ((t - 14) / 10.0))
        phases.append(phase)
        raw_steps.append(build_step_input(lvl, affected_nodes, damped=False))
        prot_steps.append(build_step_input(lvl, affected_nodes, damped=True))

    p_raw = predict_prob_unstable_batch(model_D, pd.DataFrame(scaler.transform(pd.DataFrame(raw_steps)[all_feats]), columns=all_feats))
    p_prot = predict_prob_unstable_batch(model_D, pd.DataFrame(scaler.transform(pd.DataFrame(prot_steps)[all_feats]), columns=all_feats))

    timeline_rows = []
    for idx in range(24):
        fz_r = fuzzy_engine.evaluate(float(p_raw[idx]), raw_steps[idx])
        fz_p = fuzzy_engine.evaluate(float(p_prot[idx]), prot_steps[idx])
        timeline_rows.append(
            {
                "Waktu (t)": idx + 1,
                "Fase": phases[idx],
                "Risk Tanpa Proteksi": fz_r["risk_score"],
                "Status Tanpa Proteksi": fz_r["decision"],
                "Risk Dengan Proteksi": fz_p["risk_score"],
                "Status Dengan Proteksi": fz_p["decision"],
            }
        )
    return pd.DataFrame(timeline_rows), affected_nodes


def build_incident_report_html(raw_vals: dict, prob_unstable: float, fuzzy_out: dict, cmp_rows: list, stab_summary: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    param_rows = "".join(
        f"<tr><td>{html.escape(SHORT_LABELS.get(k, k))}</td><td>{html.escape(FEATURE_LABELS.get(k, k))}</td><td><b>{raw_vals[k]}</b></td></tr>"
        for k in model_A["selected_features"]
    )
    model_rows = "".join(
        f"<tr><td>{r['Model']}</td><td>{r['Jumlah parameter']}</td><td>{r['P(Unstable)']}</td><td>{r['Prediksi']}</td><td>{r['Keputusan Grid Risk']}</td></tr>"
        for r in cmp_rows
    )
    rule_rows = "".join(
        f"<tr><td>{html.escape(r['Rule'])}</td><td><b>{r['Firing Strength']}</b></td></tr>"
        for r in fuzzy_out["active_rules"]
    )
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><title>Laporan Diagnosa Smart Grid — Kelompok 2 ITK</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 860px; margin: 28px auto; color: #0f172a; line-height: 1.5; }}
h1 {{ border-bottom: 3px solid #0284c7; padding-bottom: 8px; }}
.box {{ background: #f1f5f9; border-left: 5px solid {STATUS_COLORS.get(fuzzy_out['decision'], '#0284c7')}; padding: 12px 16px; margin: 14px 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 12px 0 20px 0; font-size: 13px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
th {{ background: #1e293b; color: white; }}
</style></head><body>
<h1>Laporan Diagnosa Stabilitas Smart Grid (Model E)</h1>
<p><b>Waktu Diagnosa:</b> {now} | <b>Sistem:</b> Hybrid GA–PSO–MLP–Mamdani FIS (Kelompok 2 Teknik Elektro ITK)</p>
<div class="box">
<b>Status Keputusan:</b> {fuzzy_out['decision'].upper()} &nbsp;|&nbsp;
<b>Fuzzy Risk Score:</b> {fuzzy_out['risk_score']} / 100 &nbsp;|&nbsp;
<b>P(Unstable) Model D:</b> {prob_unstable*100:.2f}% &nbsp;|&nbsp;
<b>Indeks Stres Fisik:</b> {fuzzy_out['stress_index']*100:.1f}%<br>
<b>Rekomendasi Operasional:</b> {html.escape(fuzzy_out['action'])}<br>
<b>Auto-Stabilizer:</b> {html.escape(stab_summary)}
</div>
<h3>1. Perbandingan Output Model A–E</h3>
<table><tr><th>Model</th><th>Parameter</th><th>P(Unstable)</th><th>Prediksi</th><th>Grid Risk</th></tr>{model_rows}</table>
<h3>2. Aturan Fuzzy Mamdani yang Aktif</h3>
<table><tr><th>Aturan</th><th>Firing Strength</th></tr>{rule_rows}</table>
<h3>3. Parameter Input Fisik Grid (12 Variabel)</h3>
<table><tr><th>Parameter</th><th>Keterangan & Satuan</th><th>Nilai</th></tr>{param_rows}</table>
</body></html>"""


def load_real_sample(mode: str):
    """Ambil contoh nyata hanya dari data UJI (tidak dipakai melatih model)."""
    if df_test is None or df_test.empty:
        return
    if mode == "stable":
        row = df_test[df_test["stabf"] == "stable"].sample(1).iloc[0]
    elif mode == "unstable":
        row = df_test[df_test["stabf"] == "unstable"].sample(1).iloc[0]
    else:
        idx = (df_test["stab"].abs()).nsmallest(min(50, len(df_test))).sample(1).index[0]
        row = df_test.loc[idx]
    for i in range(1, 5):
        st.session_state[f"tau{i}"] = float(np.clip(round(row[f"tau{i}"], 2), 0.5, 10.0))
        st.session_state[f"g{i}"] = float(np.clip(round(row[f"g{i}"], 2), 0.05, 1.0))
    for i in range(2, 5):
        st.session_state[f"p{i}"] = float(np.clip(round(row[f"p{i}"], 2), -2.0, -0.5))
    st.session_state["p1"] = float(np.clip(round(row["p1"], 2), 1.5, 6.0))
    st.session_state["preset"] = "Manual"


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & REPRODUCIBILITY BADGE
# ---------------------------------------------------------------------------
st.sidebar.title("⚡ Smart Grid Control Room")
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
        "8. Model Comparison (A-E)",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Model Aktif: Hybrid GA–PSO–MLP–Mamdani FIS (Model E)")

env = extra["env"]
if env:
    smoke_warn = "<br><span style='color:#f59e0b;'>⚠️ Mode Uji Cepat (Smoke)</span>" if env.get("smoke_mode") else ""
    st.sidebar.markdown(
        f"""
        <div class="repro-badge">
            <b>🔒 Reproducibility Info</b><br>
            • Eksperimen: <b>{env.get('n_runs', '-')} Run</b> (Seed {env.get('seed', '-')})<br>
            • Python: <code>{env.get('python', '-')}</code><br>
            • scikit-learn: <code>{env.get('scikit-learn', '-')}</code>
            {smoke_warn}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# 1. PROJECT OVERVIEW
# ===========================================================================
if menu == "1. Project Overview":
    st.title("⚡ Smart Grid Stability Assessment (Hybrid GA–PSO–MLP–Fuzzy)")
    st.markdown("**Mata Kuliah:** Kecerdasan Buatan (TE2514031) — Institut Teknologi Kalimantan")

    m_d = model_D["metrics"]
    mean_acc_d, std_acc_d = get_model_multirun_stats(extra["runs"], "D", "accuracy")
    mean_fnr_d, std_fnr_d = get_model_multirun_stats(extra["runs"], "D", "fnr")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Simulasi", "10.000 Sampel", "UCI ID 471 (85:15)", delta_color="off")
    k2.metric("Parameter Terpilih GA", f"{len(model_D['selected_features'])} / 12", "Model D Terdeploy", delta_color="off")
    k3.metric(
        "Accuracy Model D (Terdeploy)",
        f"{m_d['accuracy']*100:.2f}%",
        f"5-run: {mean_acc_d:.2f}±{std_acc_d:.2f}%" if mean_acc_d is not None else f"F1-U {m_d['f1_score']*100:.2f}%",
        delta_color="off",
    )
    k4.metric(
        "FNR Model D (Terdeploy)",
        f"{m_d['fnr']*100:.2f}%",
        f"5-run: {mean_fnr_d:.2f}±{std_fnr_d:.2f}%" if mean_fnr_d is not None else "Unstable Lolos",
        delta_color="off",
    )
    st.caption(
        "Model D yang dideploy adalah run dengan fitness CV tertinggi pada data latih (bukan dipilih dari data uji). "
        "Statistik rata-rata ± std dari seluruh 5 run ditampilkan sebagai pembanding agar konsisten dengan Halaman 8."
    )

    render_key_findings_box()

    col1, col2 = st.columns([1.15, 1])
    with col1:
        st.subheader("👥 Anggota Kelompok 2")
        st.table(
            pd.DataFrame(
                {
                    "NIM": ["04231076", "04231074", "04231031", "04231041"],
                    "Nama Mahasiswa": ["Rehan Gathfan", "Rafi Muhammad Akbar", "Fariz Ridhwan", "Irvan Saputra"],
                }
            )
        )
        st.subheader("🎯 Latar Belakang Masalah & Dataset")
        st.write(
            "Kestabilan jaringan listrik pintar (Smart Grid) 4-node star (1 pembangkit, 3 konsumen) dipengaruhi oleh "
            "waktu reaksi masing-masing node, keseimbangan antara suplai daya pembangkit dan beban konsumen (hukum kekekalan daya), "
            "serta koefisien kepekaan/elastisitas respons tiap node. Dataset UCI ID 471 memiliki 10.000 simulasi dengan ketidakseimbangan "
            "kelas (63.8% Unstable vs 36.2% Stable), sehingga evaluasi mengutamakan Precision, Recall, F1-Score kelas Unstable, dan FNR selain Accuracy."
        )

    with col2:
        st.subheader("🏗️ Diagram Arsitektur Hybrid System (Model E)")
        st.graphviz_chart(
            """
        digraph G {
            bgcolor="transparent";
            rankdir=TB;
            node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
            edge [color="#94A3B8"];
            D [label="1. Dataset UCI ID 471\\n(10.000 sampel, 12 parameter fisik)", fillcolor="#1E3A5F", color="#38BDF8", fontcolor="white"];
            P [label="2. Preprocessing & Splitting\\n(Drop 'stab', Stratified 85:15, StandardScaler)", fillcolor="#14532D", color="#4ADE80", fontcolor="white"];
            GA [label="3. Genetic Algorithm (GA)\\n(Seleksi Parameter Grid Paling Informatif)", fillcolor="#713F12", color="#FACC15", fontcolor="white"];
            PSO [label="4. Particle Swarm Optimization (PSO)\\n(Optimasi Hidden Units, LR & Alpha MLP)", fillcolor="#4C1D95", color="#C084FC", fontcolor="white"];
            NN [label="5. Multi-Layer Perceptron (MLP)\\n(Prediksi Probabilitas Stable vs Unstable)", fillcolor="#7F1D1D", color="#F87171", fontcolor="white"];
            FZ [label="6. Mamdani Fuzzy Inference System\\n(Output: Secure | Alert | Unstable | Critical)", fillcolor="#134E4A", color="#2DD4BF", fontcolor="white"];
            UI [label="7. SCADA Decision Dashboard\\n(Topologi, Peta Kontur 2D, 3D Surface & Auto-Stabilizer)", fillcolor="#1E293B", color="#94A3B8", fontcolor="white"];
            D -> P -> GA -> PSO -> NN -> FZ -> UI;
        }
        """
        )

# ===========================================================================
# 2. DATASET EXPLORER
# ===========================================================================
elif menu == "2. Dataset Explorer":
    st.title("📊 Dataset Explorer — Electrical Grid Stability (UCI ID 471)")
    with st.expander("📖 Kamus 12 Parameter Fisika Smart Grid (UCI ID 471)"):
        st.table(FEATURE_DICT_DF)

    if df_raw is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sampel", f"{df_raw.shape[0]:,}")
        c2.metric("Parameter Input", "12 Variabel")
        c3.metric("Missing Values", int(df_raw.isnull().sum().sum()))
        c4.metric(
            "Rasio Stable / Unstable",
            f"{(df_raw['stabf']=='stable').mean()*100:.1f}% / {(df_raw['stabf']=='unstable').mean()*100:.1f}%",
        )

        st.subheader("Statistik Deskriptif 12 Parameter Fisika")
        desc_df = df_raw.drop(columns=["stab", "stabf"]).describe().T
        desc_df.index = [FEATURE_LABELS.get(idx, idx) for idx in desc_df.index]
        st.dataframe(desc_df, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Distribusi Kondisi Stabilitas")
            counts = df_raw["stabf"].value_counts().reset_index()
            counts.columns = ["Status", "Jumlah"]
            fig_cnt = px.bar(
                counts, x="Status", y="Jumlah", color="Status", text="Jumlah",
                color_discrete_map={"unstable": "#e74c3c", "stable": "#2ecc71"}, template="plotly_dark",
            )
            fig_cnt.update_traces(textposition="outside", cliponaxis=False)
            fig_cnt.update_layout(
                yaxis_range=[0, int(counts["Jumlah"].max()) * 1.15],
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", showlegend=False,
            )
            st.plotly_chart(fig_cnt, width="stretch")

        with col_b:
            st.subheader("Korelasi Antar Parameter")
            corr = df_raw.drop(columns=["stab", "stabf"]).corr()
            corr_named = corr.rename(index=SHORT_LABELS, columns=SHORT_LABELS)
            fig_corr = px.imshow(corr_named, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", template="plotly_dark")
            fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32")
            st.plotly_chart(fig_corr, width="stretch")

        st.subheader("Distribusi Interaktif Parameter Berdasarkan Status Stabilitas")
        feat_list = [c for c in df_raw.columns if c not in ("stab", "stabf")]
        feat_pick = st.selectbox("Pilih parameter fisika:", feat_list, format_func=lambda f: FEATURE_LABELS.get(f, f))
        fig_box = px.box(
            df_raw, x="stabf", y=feat_pick, color="stabf",
            color_discrete_map={"unstable": "#e74c3c", "stable": "#2ecc71"},
            labels={feat_pick: FEATURE_LABELS.get(feat_pick, feat_pick), "stabf": "Status Stabilitas"},
            template="plotly_dark", title=f"Distribusi {FEATURE_LABELS.get(feat_pick, feat_pick)}",
        )
        fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", showlegend=False)
        st.plotly_chart(fig_box, width="stretch")
    else:
        st.warning("File Data_for_UCI_named.csv tidak ditemukan di direktori aplikasi.")

# ===========================================================================
# 3. GA OPTIMIZATION
# ===========================================================================
elif menu == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (GA) — Feature Selection")
    n_ga_runs = len(ga_stats.get("runs", [])) or 1
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Best Fitness ({n_ga_runs} Runs)", f"{ga_stats['best_fitness']:.4f}")
    c2.metric("Mean Fitness", f"{ga_stats['mean_fitness']:.4f}")
    c3.metric("Std Deviation", f"{ga_stats['std_fitness']:.4f}")

    sel_readable = [SHORT_LABELS.get(f, f) for f in ga_stats["selected_features"]]
    elim_readable = [SHORT_LABELS.get(f, f) for f in ga_stats["eliminated_features"]]

    col_p, col_c = st.columns([1, 1.3])
    with col_p:
        st.subheader("Parameter Genetic Algorithm (GA)")
        st.json(ga_stats.get("ga_parameters", {}))
        st.success(f"**Parameter Terpilih ({len(sel_readable)}):** {', '.join(sel_readable)}")
        st.error(
            f"**Parameter Dieliminasi ({len(elim_readable)}):** "
            f"{', '.join(elim_readable) if elim_readable else 'Tidak ada'}"
        )

    with col_c:
        st.subheader("Representasi Kromosom Biner Terbaik")
        all_feats = model_A["selected_features"]
        chrom_df = pd.DataFrame(
            {
                "Parameter": [SHORT_LABELS.get(f, f) for f in all_feats],
                "Keterangan & Satuan": [FEATURE_LABELS.get(f, f) for f in all_feats],
                "Gen": ga_stats["best_chromosome"],
                "Status": ["Terpilih (1)" if g == 1 else "Dieliminasi (0)" for g in ga_stats["best_chromosome"]],
            }
        )
        st.dataframe(chrom_df, width="stretch")

    st.subheader("Kurva Konvergensi Multi-Run GA (Interaktif)")
    if ga_stats.get("runs"):
        st.plotly_chart(
            plot_convergence_plotly(ga_stats["runs"], "best_fitness", f"Kurva Konvergensi GA Multi-Run (n={n_ga_runs})", "Generasi", "Fitness Score"),
            width="stretch",
        )

    if ga_stats.get("feature_selection_frequency"):
        st.subheader("Frekuensi Parameter Terpilih Antar Run GA")
        freq_items = sorted(ga_stats["feature_selection_frequency"].items(), key=lambda kv: (-kv[1], kv[0]))
        df_freq = pd.DataFrame(
            {
                "Parameter": [SHORT_LABELS.get(k, k) for k, _ in freq_items],
                "Proporsi Terpilih": [v for _, v in freq_items],
                "Label": [f"{int(round(v * n_ga_runs))}/{n_ga_runs}" for _, v in freq_items],
                "Status Run Terbaik": ["Terpilih (Run Terbaik)" if k in ga_stats["selected_features"] else "Tidak Terpilih" for k, _ in freq_items],
            }
        )
        fig_fr = px.bar(
            df_freq, x="Parameter", y="Proporsi Terpilih", color="Status Run Terbaik", text="Label",
            color_discrete_map={"Terpilih (Run Terbaik)": "#00D4FF", "Tidak Terpilih": "#475569"}, template="plotly_dark",
        )
        fig_fr.update_traces(textposition="outside", cliponaxis=False)
        fig_fr.update_layout(yaxis_range=[0, 1.15], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32")
        st.plotly_chart(fig_fr, width="stretch")
        st.caption(
            f"Cara membaca: Parameter dengan batang {n_ga_runs}/{n_ga_runs} selalu dibutuhkan di setiap run; parameter dengan proporsi rendah "
            "menandakan kontribusi marginal (sering dieliminasi tanpa menurunkan akurasi). Standar deviasi memakai ddof=1."
        )

# ===========================================================================
# 4. PSO OPTIMIZATION
# ===========================================================================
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
        st.json(pso_stats.get("search_space", {}))
    with col3:
        st.subheader("Hyperparameter Terbaik (Model D)")
        st.json(pso_stats["best_hyperparameters"])

    st.subheader("Kurva Konvergensi Swarm Multi-Run PSO — Model D (Interaktif)")
    if pso_stats.get("runs"):
        st.plotly_chart(
            plot_convergence_plotly(pso_stats["runs"], "global_best_fitness", f"Kurva Konvergensi PSO Multi-Run (Model D, n={len(pso_stats['runs'])})", "Iterasi Swarm", "CV Accuracy (gBest)"),
            width="stretch",
        )

    if extra["pso_C"]:
        with st.expander("PSO untuk Model C (12 parameter penuh) — multi-run"):
            pc = extra["pso_C"]
            k1, k2, k3 = st.columns(3)
            k1.metric("Global Best CV Accuracy", f"{pc['best_fitness']*100:.2f}%")
            k2.metric("Mean CV Accuracy", f"{pc['mean_fitness']*100:.2f}%")
            k3.metric("Std Deviation", f"{pc['std_fitness']*100:.3f}%")
            st.json(pc["best_hyperparameters"])
            if pc.get("runs"):
                st.plotly_chart(
                    plot_convergence_plotly(pc["runs"], "global_best_fitness", f"Kurva Konvergensi PSO Multi-Run (Model C, n={len(pc['runs'])})", "Iterasi Swarm", "CV Accuracy (gBest)"),
                    width="stretch",
                )

# ===========================================================================
# 5. NEURAL NETWORK (MLP)
# ===========================================================================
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

    m_acc, s_acc = get_model_multirun_stats(extra["runs"], "D", "accuracy")
    m_pre, s_pre = get_model_multirun_stats(extra["runs"], "D", "precision")
    m_rec, s_rec = get_model_multirun_stats(extra["runs"], "D", "recall")
    m_f1, s_f1 = get_model_multirun_stats(extra["runs"], "D", "f1_score")
    m_fnr, s_fnr = get_model_multirun_stats(extra["runs"], "D", "fnr")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Parameter", f"{m_d['n_params']:,}", f"{len(model_D['selected_features'])} input grid", delta_color="off")
    c2.metric("Accuracy (Terdeploy)", f"{m_d['accuracy']*100:.2f}%", f"5-run: {m_acc:.2f}±{s_acc:.2f}%" if m_acc is not None else None, delta_color="off")
    c3.metric("Precision-U (Terdeploy)", f"{m_d['precision']*100:.2f}%", f"5-run: {m_pre:.2f}±{s_pre:.2f}%" if m_pre is not None else None, delta_color="off")
    c4.metric("Recall-U (Terdeploy)", f"{m_d['recall']*100:.2f}%", f"5-run: {m_rec:.2f}±{s_rec:.2f}%" if m_rec is not None else None, delta_color="off")
    c5.metric("F1-U (Terdeploy)", f"{m_d['f1_score']*100:.2f}%", f"5-run: {m_f1:.2f}±{s_f1:.2f}%" if m_f1 is not None else None, delta_color="off")
    c6.metric("FNR (Terdeploy)", f"{m_d['fnr']*100:.2f}%", f"5-run: {m_fnr:.2f}±{s_fnr:.2f}%" if m_fnr is not None else None, delta_color="off")
    st.caption(
        "Angka besar = hasil Model D terdeploy (run terbaik menurut CV data latih); label bawah = rata-rata ± std dari 5 run independen. "
        "Kelas positif = Unstable (kelas risiko)."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Training Loss & Validation Curve (Model D)")
        fig = go.Figure()
        epochs = list(range(1, len(m_d["loss_curve"]) + 1))
        fig.add_trace(go.Scatter(x=epochs, y=m_d["loss_curve"], name="Training Loss", line=dict(color="#f59e0b", width=2.5)))
        if m_d.get("val_scores"):
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(m_d["val_scores"]) + 1)),
                    y=m_d["val_scores"],
                    name="Validation Accuracy",
                    yaxis="y2",
                    line=dict(color="#2ecc71", width=2.5, dash="dash"),
                )
            )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
            xaxis_title="Epoch", yaxis=dict(title="Training Loss"),
            yaxis2=dict(title="Validation Accuracy", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12), height=380,
        )
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Confusion Matrix (Model D Terdeploy)")
        cm = np.array(m_d["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True, x=["Unstable", "Stable"], y=["Unstable", "Stable"],
            color_continuous_scale="Blues", labels=dict(x="Prediksi", y="Aktual", color="Jumlah"), template="plotly_dark",
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", height=380)
        st.plotly_chart(fig_cm, width="stretch")

# ===========================================================================
# 6. FUZZY INFERENCE SYSTEM (FULL DARK PLOTLY)
# ===========================================================================
elif menu == "6. Fuzzy Inference System":
    st.title("🎛️ Fuzzy Inference System — Grid Risk Decision Support (Model E)")
    st.markdown(
        """
        - **Linguistic Variables Input 1 (Probabilitas Unstable):** `Low` [0–0.45], `Medium` [0.30–0.70], `High` [0.55–1.0] (dari output probabilitas MLP).
        - **Linguistic Variables Input 2 (Indeks Stres Fisik Jaringan):** `Low` [0–0.45], `Moderate` [0.30–0.75], `High` [0.60–1.0] (gabungan keterlambatan waktu reaksi & kepekaan respons).
        - **Linguistic Variables Output (Tingkat Risiko Grid):** **`Secure`** (0–30), **`Alert`** (30–55), **`Unstable`** (55–78), **`Critical`** (78–100).
        - **Metode Inferensi & Defuzzifikasi:** Mamdani Min-Max Implication dengan defuzzifikasi **Centroid (Center of Gravity)**.
        """
    )

    st.subheader("🌐 3D Fuzzy Control Surface (Pemetaan Risiko Menyeluruh)")
    st.plotly_chart(build_fuzzy_surface(), width="stretch")
    st.caption(
        "Cara membaca: Sumbu datar memetakan Probabilitas Unstable (NN) dan Indeks Stres Fisik Jaringan; tinggi & warna permukaan menunjukkan Risk Score (0–100). "
        "Permukaan yang naik mulus tanpa celah menunjukkan bahwa 9 aturan Mamdani menutup seluruh ruang input pada grid kontrol ini."
    )

    st.subheader("Fungsi Keanggotaan 2D (Interaktif — Tema Gelap)")
    st.plotly_chart(build_fuzzy_mfs_plotly(), width="stretch")

    st.subheader("Fuzzy Rule Base (9 Aturan Mamdani)")
    rules_df = pd.DataFrame(
        [(r[0], r[1], r[2]) for r in fuzzy_engine.rules],
        columns=["IF Probabilitas Unstable", "AND Stres Fisik Jaringan", "THEN Tingkat Risiko Grid"],
    )
    st.table(rules_df)

    fe = extra["fuzzy_eval"]
    if fe:
        st.subheader("Evaluasi Kuantitatif Fuzzy (Model E) pada Seluruh Data Uji")
        st.caption(fe["mapping_rule"])
        _dv = fe["decision_vs_true_label"]
        _mid = sum(_dv[k][c] for k in ("Alert", "Unstable") for c in ("unstable", "stable"))
        _tot = sum(_dv[k][c] for k in _dv for c in ("unstable", "stable"))
        st.info(
            f"Level *Alert* dan *Unstable* hanya terpakai pada {_mid} dari {_tot} sampel uji ({100 * _mid / max(_tot, 1):.1f}%). "
            "Probabilitas keluaran MLP umumnya sangat dekat 0 atau 1, sehingga skala 4 level praktis bekerja sebagai dua level (Secure dan Critical). "
            "Level tengah baru bermakna bila model kurang yakin atau indeks stres fisik bertentangan dengan probabilitas."
        )
        ct = pd.DataFrame(fe["decision_vs_true_label"]).T.rename(
            columns={"unstable": "Label asli: unstable", "stable": "Label asli: stable"}
        )
        ca, cb = st.columns([1, 1.3])
        with ca:
            st.dataframe(ct, width="stretch")
            md, me = fe["model_D_deployed_metrics"], fe["model_E_deployed_metrics"]
            st.table(
                pd.DataFrame(
                    {
                        "Model D (MLP)": [f"{md['accuracy']*100:.2f}%", f"{md['recall']*100:.2f}%", f"{md['fnr']*100:.2f}%"],
                        "Model E (D + Fuzzy)": [f"{me['accuracy']*100:.2f}%", f"{me['recall']*100:.2f}%", f"{me['fnr']*100:.2f}%"],
                    },
                    index=["Accuracy", "Recall (Unstable)", "FNR (Unstable lolos)"],
                )
            )
        with cb:
            levels = ["Secure", "Alert", "Unstable", "Critical"]
            y_u = [fe["decision_vs_true_label"][l]["unstable"] for l in levels]
            y_s = [fe["decision_vs_true_label"][l]["stable"] for l in levels]
            fig_fd = go.Figure()
            fig_fd.add_trace(
                go.Bar(name="Label asli: unstable", x=levels, y=y_u, marker_color="#e74c3c", text=y_u, textposition="outside", cliponaxis=False)
            )
            fig_fd.add_trace(
                go.Bar(name="Label asli: stable", x=levels, y=y_s, marker_color="#2ecc71", text=y_s, textposition="outside", cliponaxis=False)
            )
            fig_fd.update_layout(
                barmode="group", title="Keputusan Fuzzy (Model E) vs Label Asli — Data Uji",
                yaxis_title="Jumlah Sampel Uji", yaxis_range=[0, max(y_u + y_s) * 1.15],
                height=360, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_fd, width="stretch")

        pv = fe.get("post_prediction_validation_stab")
        if pv:
            st.markdown("**Validasi pasca-prediksi terhadap indeks stabilitas asli dataset (tidak dipakai untuk pelatihan)**")
            names = {
                "risk_score_vs_stab": "Risk score fuzzy vs nilai stabilitas asli (seluruh uji)",
                "p_unstable_D_vs_stab": "P(Unstable) Model D vs nilai stabilitas asli",
                "risk_score_vs_stab_within_unstable": "Risk score vs stabilitas asli (khusus kelas unstable)",
                "risk_score_vs_stab_within_stable": "Risk score vs stabilitas asli (khusus kelas stable)",
            }
            st.dataframe(
                pd.DataFrame(
                    [{"Pasangan": names[k], "Pearson": round(v["pearson"], 3), "Spearman": round(v["spearman"], 3)} for k, v in pv["mean_over_runs"].items()]
                ),
                width="stretch",
            )
            _w = pv["mean_over_runs"]
            st.caption(
                f"Cara membaca: korelasi keseluruhan tinggi (Pearson {_w['risk_score_vs_stab']['pearson']:.2f}) karena risk score memisahkan dua kelas. "
                f"Di dalam satu kelas korelasi Spearman mendekati nol ({_w['risk_score_vs_stab_within_unstable']['spearman']:.2f} dan {_w['risk_score_vs_stab_within_stable']['spearman']:.2f}): "
                "risk score tidak mengurutkan tingkat keparahan di dalam kelas, sehingga nilai tambah fuzzy adalah label risiko yang dapat dijelaskan, bukan ukuran seberapa tidak stabil sebuah kasus."
            )

# ===========================================================================
# 7. PREDICTION & SIMULATION (SCADA CONTROL ROOM FINAL)
# ===========================================================================
elif menu == "7. Prediction & Simulation":
    st.title("🔮 SCADA Smart Grid Simulation & Decision Support (Model E)")
    tab1, tab2, tab3 = st.tabs(
        ["🎚️ Simulasi Real-Time", "📂 Batch CSV", "⏱️ Simulasi Gangguan"]
    )

    all_feats = model_A["selected_features"]
    sel_feats = model_D["selected_features"]
    st.session_state.setdefault("scenario_log", [])

    # --- TAB 1 ---
    with tab1:
        with st.expander("📖 Kamus Singkat 12 Parameter Fisika Smart Grid"):
            st.table(FEATURE_DICT_DF)

        PRESETS = {
            "Manual": None,
            "Kondisi Aman (Respons cepat & kepekaan rendah)": (1.5, 0.15),
            "Kondisi Nominal (Operasi standar)": (5.0, 0.5),
            "Beban Stres Tinggi (Respons lambat & kepekaan tinggi)": (9.0, 0.95),
        }

        def apply_preset():
            p = PRESETS[st.session_state["preset"]]
            if p:
                for i in range(1, 5):
                    st.session_state[f"tau{i}"] = float(p[0])
                    st.session_state[f"g{i}"] = float(p[1])

        for i in range(1, 5):
            st.session_state.setdefault(f"tau{i}", 5.0)
            st.session_state.setdefault(f"g{i}", 0.5)
        for i in range(2, 5):
            st.session_state.setdefault(f"p{i}", -1.25)
        st.session_state.setdefault("p1", 3.75)

        st.subheader("Atur Parameter Fisik Smart Grid")
        top_a, top_b = st.columns([1.2, 1.8])
        with top_a:
            st.selectbox("Preset Skenario Cepat", list(PRESETS), key="preset", on_change=apply_preset)
        with top_b:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            if df_test is not None:
                b1.button("🟢 Stable", on_click=load_real_sample, args=("stable",), width="stretch", help="Contoh stable acak dari data uji (tidak dipakai melatih model)")
                b2.button("🟡 Borderline", on_click=load_real_sample, args=("borderline",), width="stretch", help="Contoh dengan |stab| terkecil dari data uji")
                b3.button("🔴 Unstable", on_click=load_real_sample, args=("unstable",), width="stretch", help="Contoh unstable acak dari data uji (tidak dipakai melatih model)")

        auto_balance = st.checkbox("Terapkan Hukum Kekekalan Daya (Suplai Pembangkit = Total Beban Konsumen)", value=True)
        c1, c2, c3 = st.columns(3)
        raw_vals = {}
        with c1:
            st.markdown("**Waktu Reaksi Node (detik)**")
            for i in range(1, 5):
                lbl = "Pembangkit" if i == 1 else f"Konsumen {i-1}"
                raw_vals[f"tau{i}"] = st.slider(f"Waktu Reaksi {lbl} (detik)", 0.5, 10.0, step=0.1, key=f"tau{i}")
        with c2:
            st.markdown("**Suplai & Beban Daya Aktif (MW)**")
            for i in range(2, 5):
                raw_vals[f"p{i}"] = st.slider(f"Beban Konsumen {i-1} (MW)", -2.0, -0.5, step=0.05, key=f"p{i}")
            if auto_balance:
                raw_vals["p1"] = round(-(raw_vals["p2"] + raw_vals["p3"] + raw_vals["p4"]), 4)
                st.metric("Suplai Pembangkit (Otomatis Seimbang)", f"{raw_vals['p1']:.2f} MW")
            else:
                raw_vals["p1"] = st.slider("Suplai Pembangkit (MW)", 1.5, 6.0, step=0.1, key="p1")
        with c3:
            st.markdown("**Kepekaan / Elastisitas Respons (1/detik)**")
            for i in range(1, 5):
                lbl = "Pembangkit" if i == 1 else f"Konsumen {i-1}"
                raw_vals[f"g{i}"] = st.slider(f"Kepekaan {lbl} (1/detik)", 0.05, 1.0, step=0.02, key=f"g{i}")

        input_df = pd.DataFrame([raw_vals])[all_feats]
        scaled_df = pd.DataFrame(scaler.transform(input_df), columns=all_feats)
        prob_unstable = predict_prob_unstable(model_D, scaled_df)
        fuzzy_out = fuzzy_engine.evaluate(prob_unstable, raw_vals)
        decision = fuzzy_out["decision"]

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prediksi NN (Model D)", "UNSTABLE" if prob_unstable >= 0.5 else "STABLE")
        r2.metric("Probabilitas Unstable", f"{prob_unstable*100:.2f}%")
        r3.metric("Fuzzy Risk Score", f"{fuzzy_out['risk_score']} / 100")
        r4.metric("Indeks Stres Fisik", f"{fuzzy_out['stress_index']*100:.1f}%")

        st.markdown(
            f"<div class='status-banner' style='background-color: {STATUS_RGBA[decision]}; border-color: {STATUS_COLORS[decision]}; color: #F8FAFC;'>"
            f"STATUS {decision.upper()}: {fuzzy_out['action']}</div>",
            unsafe_allow_html=True,
        )

        # --- AUTO-STABILIZER 1-KLIK ---
        stab_summary = "Grid sudah berada pada kondisi SECURE; tidak diperlukan intervensi."
        if decision != "Secure":
            reached, pct, cand, p_new, fz_new = find_stabilization_plan(raw_vals, all_feats)
            if reached:
                stab_summary = (
                    f"Percepat waktu reaksi dan turunkan kepekaan respons seluruh node minimal {pct}% "
                    f"untuk mencapai SECURE (Risk Score {fuzzy_out['risk_score']} → {fz_new['risk_score']})."
                )
            else:
                stab_summary = (
                    f"Penurunan waktu reaksi dan kepekaan hingga {pct}% mencapai kondisi terbaik "
                    f"{fz_new['decision'].upper()} (Risk Score {fz_new['risk_score']})."
                )

            with st.expander("🛠️ Auto-Stabilizer (Prescriptive AI) — Rekomendasi Mitigasi 1-Klik", expanded=True):
                if reached:
                    st.success(f"**Solusi Optimal Ditemukan:** {stab_summary}")
                else:
                    st.warning(stab_summary)
                sc1, sc2, sc3, sc4 = st.columns([1, 1, 1, 1.2])
                sc1.metric("P(Unstable) Target", f"{p_new*100:.2f}%", f"{(p_new - prob_unstable)*100:+.2f} pp", delta_color="inverse")
                sc2.metric("Risk Score Target", f"{fz_new['risk_score']} / 100", f"{fz_new['risk_score'] - fuzzy_out['risk_score']:+.1f}", delta_color="inverse")
                sc3.metric(
                    "Rata-rata Reaksi / Kepekaan Baru",
                    f"{np.mean([cand[f'tau{i}'] for i in range(1,5)]):.2f}s / {np.mean([cand[f'g{i}'] for i in range(1,5)]):.2f}",
                )
                with sc4:
                    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
                    st.button(
                        "✅ Terapkan Solusi ke Slider",
                        type="primary",
                        on_click=apply_stabilization_to_sliders,
                        args=(cand,),
                        width="stretch",
                    )

        # --- GAUGE & TOPOLOGY ---
        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(draw_plotly_gauge(fuzzy_out["risk_score"], decision), width="stretch")
        with v2:
            st.plotly_chart(draw_star_topology(raw_vals, decision), width="stretch")

        cmp_rows = []
        for nm, mdl in (("A Baseline", model_A), ("B GA+NN", model_B), ("C PSO+NN", model_C), ("D GA+PSO+NN", model_D)):
            p_m = predict_prob_unstable(mdl, scaled_df)
            cmp_rows.append(
                {
                    "Model": nm,
                    "Jumlah parameter": len(mdl["selected_features"]),
                    "P(Unstable)": f"{p_m*100:.2f}%",
                    "Prediksi": "UNSTABLE" if p_m >= 0.5 else "STABLE",
                    "Keputusan Grid Risk": "—",
                }
            )
        cmp_rows.append(
            {
                "Model": "E D+Fuzzy",
                "Jumlah parameter": len(sel_feats),
                "P(Unstable)": f"{prob_unstable*100:.2f}%",
                "Prediksi": "UNSTABLE" if decision in ("Unstable", "Critical") else "STABLE",
                "Keputusan Grid Risk": decision.upper(),
            }
        )

        # --- 3 SUB-TAB ANALISIS RINGKAS ---
        st_a, st_b, st_c = st.tabs(
            ["🔍 What-If, Kontur 2D & Kontribusi Parameter", "🎛️ Bedah Aturan Fuzzy & Output A–E", "💾 Log Skenario & Laporan"]
        )

        phys_params = [f"tau{i}" for i in range(1, 5)] + [f"g{i}" for i in range(1, 5)]

        with st_a:
            w1, w2 = st.columns(2)
            with w1:
                sweep_param = st.selectbox("Pilih parameter untuk uji sensitivitas 1D:", phys_params, format_func=lambda f: FEATURE_LABELS.get(f, f))
                sweep_short = SHORT_LABELS.get(sweep_param, sweep_param)
                grid_x, sweep_p, sweep_r = build_sensitivity_sweep(raw_vals, sweep_param, all_feats)
                fig_sw = go.Figure()
                fig_sw.add_hrect(y0=55, y1=100, fillcolor="rgba(231, 76, 60, 0.14)", line_width=0, annotation_text="Zona Unstable/Critical")
                fig_sw.add_trace(go.Scatter(x=grid_x, y=sweep_r, name="Fuzzy Risk Score", line=dict(color="#00D4FF", width=3)))
                fig_sw.add_trace(go.Scatter(x=grid_x, y=sweep_p, name="P(Unstable) %", line=dict(color="#f59e0b", width=2, dash="dot")))
                fig_sw.add_vline(x=raw_vals[sweep_param], line_dash="dash", line_color="#FFFFFF", annotation_text="Posisi Saat Ini")
                fig_sw.update_layout(
                    title=f"Sensitivitas Risiko terhadap {sweep_short}",
                    xaxis_title=FEATURE_LABELS.get(sweep_param, sweep_short),
                    yaxis_title="Skor / Probabilitas (0–100)", yaxis_range=[0, 105], height=350,
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_sw, width="stretch")

            with w2:
                st.markdown("<div style='height: 36px;'></div>", unsafe_allow_html=True)
                imp_df = compute_local_sensitivity(scaled_df, sel_feats, prob_unstable)
                vals_imp = imp_df["Dampak ke P(Unstable) (pp)"].values
                max_abs = max(10.0, float(np.max(np.abs(vals_imp))) * 1.28)
                bar_colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in vals_imp]
                fig_imp = go.Figure(
                    go.Bar(
                        x=vals_imp, y=imp_df["Fitur"], orientation="h", marker_color=bar_colors,
                        text=[f"{v:+.1f} pp" for v in vals_imp], textposition="outside", cliponaxis=False,
                    )
                )
                fig_imp.add_vline(x=0, line_color="#94A3B8")
                fig_imp.update_layout(
                    title="Kontribusi Parameter Terpilih GA pada Input Ini",
                    xaxis=dict(title="Pergeseran P(Unstable) vs Rata-rata Latih (pp)", range=[-max_abs, max_abs]),
                    height=350, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
                )
                st.plotly_chart(fig_imp, width="stretch")
            st.caption("Cara membaca Kontribusi Lokal: Batang merah (+) mendorong prediksi ke arah Unstable; batang hijau (−) menstabilkan grid dibandingkan nilai rata-rata data latih.")

            st.divider()
            show_contour = st.toggle("🗺️ Aktifkan Peta Kontur Batas Stabilitas 2D (On-Demand agar Slider Tetap Ringan)", value=False)
            if show_contour:
                k_x, k_y = st.columns(2)
                x_param = k_x.selectbox("Sumbu X:", phys_params, index=0, format_func=lambda f: FEATURE_LABELS.get(f, f), key="cx")
                y_param = k_y.selectbox("Sumbu Y:", phys_params, index=4, format_func=lambda f: FEATURE_LABELS.get(f, f), key="cy")
                if x_param == y_param:
                    st.warning("Pilih dua parameter yang berbeda untuk Sumbu X dan Sumbu Y.")
                else:
                    st.plotly_chart(build_contour_map(raw_vals, x_param, y_param, all_feats), width="stretch")
                    st.caption("Cara membaca Peta Kontur 2D: Area hijau = Secure, kuning = Alert, oranye = Unstable, merah = Critical. Tanda bintang (★) adalah titik operasi slider saat ini; jarak ke garis kontur hijau menunjukkan margin stabilitas.")

        with st_b:
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.subheader("Firing Strength Aturan Fuzzy Aktif")
                if fuzzy_out["active_rules"]:
                    fs = pd.DataFrame(fuzzy_out["active_rules"])
                    fig_fs = go.Figure(
                        go.Bar(
                            x=fs["Firing Strength"], y=[short_rule(r) for r in fs["Rule"]],
                            orientation="h", marker_color="#00D4FF", text=fs["Firing Strength"], textposition="outside", cliponaxis=False,
                        )
                    )
                    fig_fs.update_layout(
                        xaxis=dict(range=[0, 1.18], title="Firing Strength"), yaxis=dict(autorange="reversed"),
                        height=300, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
                    )
                    st.plotly_chart(fig_fs, width="stretch")
                else:
                    st.info("Tidak ada aturan aktif.")

            with col_r2:
                st.subheader("Area Agregasi & Defuzzifikasi Centroid")
                fig_c = go.Figure()
                fig_c.add_trace(
                    go.Scatter(
                        x=fuzzy_engine.risk_universe, y=fuzzy_out["aggregated_mf"],
                        fill="tozeroy", fillcolor="rgba(0, 212, 255, 0.35)", line=dict(color="#00D4FF", width=2),
                    )
                )
                fig_c.add_vline(x=fuzzy_out["risk_score"], line_color="#e74c3c", line_width=3, line_dash="dash", annotation_text=f"Centroid = {fuzzy_out['risk_score']}")
                fig_c.update_layout(
                    xaxis=dict(range=[0, 100], title="Grid Risk Score [0 - 100]"), yaxis=dict(range=[0, 1.12], title="μ (Keanggotaan)"),
                    height=300, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", showlegend=False,
                )
                st.plotly_chart(fig_c, width="stretch")

            st.subheader("Perbandingan Langsung Output Model A–E untuk Input Ini")
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch")
            with st.expander("Detail Teks Lengkap Aturan Fuzzy Aktif"):
                st.table(pd.DataFrame(fuzzy_out["active_rules"]))

        with st_c:
            st.subheader("💾 Log Perbandingan Skenario & Ekspor Laporan Diagnosa")
            lg1, lg2, lg3, lg4 = st.columns([2, 1, 1, 1.3])
            scen_name = lg1.text_input("Nama Skenario", value=f"Skenario {len(st.session_state['scenario_log']) + 1} ({decision})", label_visibility="collapsed")
            if lg2.button("💾 Simpan Skenario", width="stretch"):
                unique_name = make_unique_scenario_name(scen_name, st.session_state["scenario_log"])
                st.session_state["scenario_log"].append(
                    {
                        "Skenario": unique_name,
                        "Rata-rata Waktu Reaksi (s)": round(float(np.mean([raw_vals[f"tau{i}"] for i in range(1, 5)])), 2),
                        "Rata-rata Kepekaan": round(float(np.mean([raw_vals[f"g{i}"] for i in range(1, 5)])), 2),
                        "Suplai Pembangkit (MW)": round(raw_vals["p1"], 2),
                        "P(Unstable) %": round(prob_unstable * 100, 2),
                        "Risk Score": fuzzy_out["risk_score"],
                        "Status": decision.upper(),
                    }
                )
            if lg3.button("🗑️ Reset Log", width="stretch"):
                st.session_state["scenario_log"] = []
            report_html = build_incident_report_html(raw_vals, prob_unstable, fuzzy_out, cmp_rows, stab_summary)
            lg4.download_button(
                "📄 Unduh Laporan (HTML/PDF)",
                data=report_html,
                file_name=f"laporan_smart_grid_{decision.lower()}.html",
                mime="text/html",
                width="stretch",
            )

            if st.session_state["scenario_log"]:
                log_df = pd.DataFrame(st.session_state["scenario_log"])
                st.dataframe(log_df, width="stretch")
                if len(log_df) >= 2:
                    fig_lg = go.Figure()
                    fig_lg.add_trace(go.Bar(name="Risk Score", x=log_df["Skenario"], y=log_df["Risk Score"], marker_color="#00D4FF", text=log_df["Risk Score"], textposition="outside", cliponaxis=False))
                    fig_lg.add_trace(go.Bar(name="P(Unstable) %", x=log_df["Skenario"], y=log_df["P(Unstable) %"], marker_color="#f59e0b", text=log_df["P(Unstable) %"], textposition="outside", cliponaxis=False))
                    fig_lg.update_layout(
                        barmode="group", title="Perbandingan Skenario Tersimpan", yaxis_range=[0, 114], height=320,
                        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
                    )
                    st.plotly_chart(fig_lg, width="stretch")
            else:
                st.info("Klik **Simpan Skenario** untuk mencatat kondisi awal, lalu ubah slider atau jalankan Auto-Stabilizer dan simpan lagi untuk membandingkannya secara berdampingan.")

    # --- TAB 2: BATCH CSV + CONTOH CSV + SPINNER ---
    with tab2:
        st.subheader("Prediksi Batch & Audit Risiko dari File CSV")
        if df_test is not None:
            n_s = min(25, len(df_test))
            sample_csv_df = df_test[all_feats].sample(n_s, random_state=42).reset_index(drop=True)
            st.download_button(
                f"📥 Unduh Contoh CSV Siap Uji ({n_s} Sampel dari Data Uji UCI 471)",
                data=sample_csv_df.to_csv(index=False),
                file_name="contoh_uji_smart_grid_25_sampel.csv",
                mime="text/csv",
            )

        uploaded = st.file_uploader(
            "Upload file CSV dataset jaringan (12 parameter waktu reaksi, daya aktif, dan kepekaan respons)",
            type=["csv"],
        )
        csv_valid = uploaded is not None
        out_df = None
        if csv_valid:
            try:
                batch_df = pd.read_csv(uploaded, encoding="utf-8-sig")
                batch_df.columns = [str(c).lstrip("\ufeff").strip() for c in batch_df.columns]
            except Exception as e:
                st.error(f"Gagal membaca file CSV (file kosong atau format rusak): {e}")
                csv_valid = False
        if csv_valid and batch_df.empty:
            st.warning("File CSV yang diunggah kosong (tidak memiliki baris data).")
            csv_valid = False
        if csv_valid:
            missing_cols = [c for c in all_feats if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_cols)}")
                csv_valid = False
        if csv_valid and len(batch_df) > 25000:
            st.warning(f"CSV memiliki {len(batch_df):,} baris; pemrosesan dibatasi pada 25.000 baris pertama agar dashboard tetap responsif.")
            batch_df = batch_df.head(25000).copy()
        if csv_valid:
            batch_df = batch_df.reset_index(drop=True)
            X_b = batch_df[all_feats].apply(pd.to_numeric, errors="coerce")
            bad_cols = [c for c in all_feats if not np.isfinite(X_b[c].to_numpy(dtype=float)).all()]
            if bad_cols:
                st.error(
                    f"Ditemukan nilai kosong (NaN), non-numerik, atau tak-hingga pada kolom: {', '.join(bad_cols)}. "
                    "Lengkapi atau bersihkan data sebelum mengunggah kembali."
                )
                csv_valid = False
        if csv_valid:
            lo_hi = {"tau": (0.5, 10.0), "p1": (1.5, 6.0), "p": (-2.0, -0.5), "g": (0.05, 1.0)}
            oob = []
            for c in all_feats:
                lo, hi = lo_hi["p1"] if c == "p1" else lo_hi["tau"] if c.startswith("tau") else lo_hi["g"] if c.startswith("g") else lo_hi["p"]
                if (X_b[c] < lo).any() or (X_b[c] > hi).any():
                    oob.append(f"{c} [{lo}..{hi}]")
            if oob:
                st.warning("Sebagian nilai di luar rentang simulasi UCI 471 (prediksi tetap dihitung sebagai ekstrapolasi): " + ", ".join(oob))
            with st.spinner("Memproses prediksi Model D & evaluasi Mamdani Fuzzy..."):
                X_b_scaled = pd.DataFrame(scaler.transform(X_b), columns=all_feats)
                probs = predict_prob_unstable_batch(model_D, X_b_scaled)
                decisions, scores = [], []
                for p_i, row_dict in zip(probs, X_b.to_dict("records")):
                    res_f = fuzzy_engine.evaluate(float(p_i), row_dict)
                    scores.append(res_f["risk_score"])
                    decisions.append(res_f["decision"])
                out_df = batch_df.copy()
                out_df["Model_D_Prediction"] = np.where(probs >= 0.5, "unstable", "stable")
                out_df["Prob_Unstable (%)"] = np.round(probs * 100, 2)
                out_df["Fuzzy_Risk_Score"] = scores
                out_df["Fuzzy_Grid_Risk"] = decisions
                out_df["Model_E_Binary"] = np.where(out_df["Fuzzy_Grid_Risk"].isin(["Unstable", "Critical"]), "unstable", "stable")
        if csv_valid and out_df is not None:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Baris", f"{len(out_df):,}")
            k2.metric("Secure", int((out_df["Fuzzy_Grid_Risk"] == "Secure").sum()))
            k3.metric("Alert", int((out_df["Fuzzy_Grid_Risk"] == "Alert").sum()))
            k4.metric("Unstable", int((out_df["Fuzzy_Grid_Risk"] == "Unstable").sum()))
            k5.metric("Critical", int((out_df["Fuzzy_Grid_Risk"] == "Critical").sum()))

            dist_df = out_df["Fuzzy_Grid_Risk"].value_counts().reindex(["Secure", "Alert", "Unstable", "Critical"], fill_value=0).reset_index()
            dist_df.columns = ["Level Risiko", "Jumlah"]
            fig_pie = px.pie(
                dist_df, names="Level Risiko", values="Jumlah", hole=0.52, color="Level Risiko",
                color_discrete_map=STATUS_COLORS, template="plotly_dark", title="Distribusi Level Risiko Grid (Batch CSV)",
            )
            fig_pie.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, width="stretch")

            only_danger = st.checkbox("Tampilkan hanya kasus Unstable & Critical")
            view_df = out_df[out_df["Fuzzy_Grid_Risk"].isin(["Unstable", "Critical"])] if only_danger else out_df
            st.dataframe(view_df.head(100), width="stretch")
            st.download_button("Unduh Hasil Prediksi CSV", out_df.to_csv(index=False), "hasil_prediksi_smart_grid.csv", "text/csv")

    # --- TAB 3: FAULT INJECTION (CACHED) ---
    with tab3:
        st.subheader("⏱️ Simulasi Injeksi Gangguan (Fault Injection) & Proteksi Otomatis")
        fc1, fc2, fc3 = st.columns([1.6, 1.2, 1.2])
        fault_type = fc1.selectbox(
            "Jenis Skenario Gangguan:",
            [
                "Beban Puncak Serentak (Semua Node)",
                "Keterlambatan Respons Pembangkit (Node 1)",
                "Gangguan Konsumen Tunggal (Konsumen 1 / Node 2)",
                "Kegagalan Ganda (Konsumen 1 & 2 / Node 2 & 3)",
            ],
        )
        severity = fc2.slider("Intensitas Gangguan Puncak", 0.55, 1.0, 0.92, 0.05)
        auto_protect = fc3.checkbox("🛡️ Aktifkan Proteksi Otomatis (Auto-Droop)", value=True)

        tl_df, affected_nodes = run_fault_simulation(fault_type, severity, tuple(all_feats))

        m1, m2, m3 = st.columns(3)
        peak_raw = float(tl_df["Risk Tanpa Proteksi"].max())
        peak_prot = float(tl_df["Risk Dengan Proteksi"].max())
        m1.metric("Puncak Risiko (Tanpa Proteksi)", f"{peak_raw:.1f} / 100")
        m2.metric("Puncak Risiko (Dengan Proteksi)", f"{peak_prot:.1f} / 100", f"{peak_prot - peak_raw:+.1f}", delta_color="inverse")
        m3.metric("Node Terdampak", ", ".join("Pembangkit (Node 1)" if n == 1 else f"Konsumen {n-1}" for n in affected_nodes))

        fig_tl = go.Figure()
        fig_tl.add_hrect(y0=0, y1=30, fillcolor="rgba(46,204,113,0.10)", line_width=0)
        fig_tl.add_hrect(y0=30, y1=55, fillcolor="rgba(241,196,15,0.10)", line_width=0)
        fig_tl.add_hrect(y0=55, y1=78, fillcolor="rgba(230,126,34,0.10)", line_width=0)
        fig_tl.add_hrect(y0=78, y1=100, fillcolor="rgba(231,76,60,0.14)", line_width=0)
        fig_tl.add_trace(
            go.Scatter(
                x=tl_df["Waktu (t)"], y=tl_df["Risk Tanpa Proteksi"], mode="lines+markers",
                name="Tanpa Proteksi", line=dict(color="#e74c3c", width=2.5, dash="dash" if auto_protect else "solid"),
                marker=dict(size=7, color=[STATUS_COLORS[s] for s in tl_df["Status Tanpa Proteksi"]]),
            )
        )
        if auto_protect:
            fig_tl.add_trace(
                go.Scatter(
                    x=tl_df["Waktu (t)"], y=tl_df["Risk Dengan Proteksi"], mode="lines+markers",
                    name="Dengan Proteksi Otomatis (Auto-Droop)", line=dict(color="#00D4FF", width=3),
                    marker=dict(size=8, color=[STATUS_COLORS[s] for s in tl_df["Status Dengan Proteksi"]]),
                )
            )
        fig_tl.update_layout(
            title=f"Simulasi Gangguan: {fault_type}", xaxis_title="Langkah Waktu (t)",
            yaxis_title="Fuzzy Risk Score (0–100)", yaxis_range=[0, 105], height=420,
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
            hovermode="x unified", legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_tl, width="stretch")
        st.caption(
            "Catatan: Skenario proteksi Auto-Droop adalah simulasi ilustratif di sisi dashboard (meredam lonjakan stres sekitar 52% saat gangguan melewati ambang) "
            "untuk mendemonstrasikan respons Model E, terpisah dari evaluasi benchmark ilmiah A–E di Halaman 8."
        )
        st.dataframe(tl_df, width="stretch")

# ===========================================================================
# 8. MODEL COMPARISON (A–E) + SUMMARY + RADAR + EFFICIENCY + FNR CALCULATOR
# ===========================================================================
elif menu == "8. Model Comparison (A-E)":
    st.title("📈 Perbandingan Eksperimen Wajib (Model A vs B vs C vs D vs E)")
    runs_df = extra["runs"]
    n_runs = int(runs_df["Run"].max()) if runs_df is not None else 1
    st.markdown(
        f"Setiap model dijalankan **{n_runs} kali independen** (seed berbeda); tabel menampilkan **rata-rata ± standar deviasi "
        f"(ddof=1)**. Kelas positif = Unstable. Model B/C/D dipilih untuk dashboard berdasarkan fitness CV data train, bukan data uji."
    )

    render_key_findings_box()
    st.dataframe(comp_df, width="stretch")

    if runs_df is not None:
        st.subheader("Perbandingan Performa Multi-Run (Interaktif — Mean ± Std)")
        metric_map = {
            "Accuracy (%)": "accuracy",
            "F1-Unstable (%)": "f1_score",
            "Recall-Unstable (%)": "recall",
            "Precision-Unstable (%)": "precision",
            "FNR-Unstable (%)": "fnr",
            "ROC-AUC (%)": "roc_auc",
            "PR-AUC (%)": "pr_auc",
        }
        chosen_lbl = st.selectbox("Pilih metrik perbandingan:", list(metric_map.keys()), index=1)
        m_col = metric_map[chosen_lbl]

        fig_cmp = go.Figure()
        for mid in "ABCDE":
            vals = runs_df.loc[runs_df["Model"] == mid, m_col].values * 100
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            fig_cmp.add_trace(
                go.Bar(
                    x=[MODEL_FULL_NAMES[mid]], y=[mean_v], error_y=dict(type="data", array=[std_v], visible=True, color="#F8FAFC"),
                    marker_color=MODEL_COLORS[mid], name=mid, text=[f"{mean_v:.2f}±{std_v:.2f}%"],
                    textposition="outside", cliponaxis=False, showlegend=False,
                )
            )
            fig_cmp.add_trace(
                go.Scatter(
                    x=[MODEL_FULL_NAMES[mid]] * len(vals), y=vals, mode="markers",
                    marker=dict(color="#FFFFFF", size=6, line=dict(color="#0B1120", width=1)),
                    name=f"Run {mid}", showlegend=False, hovertemplate=f"{MODEL_FULL_NAMES[mid]}<br>Nilai Run: %{{y:.2f}}%<extra></extra>",
                )
            )
        y_lo = max(0.0, float(np.floor(runs_df[m_col].min() * 100 - 2.0))) if m_col != "fnr" else 0.0
        y_hi = min(104.0, float(np.ceil(runs_df[m_col].max() * 100 + 3.0)))
        fig_cmp.update_layout(
            title=f"{chosen_lbl} — Rata-rata ± Std ({n_runs} Run) & Sebaran Tiap Run",
            yaxis_title=chosen_lbl, yaxis_range=[y_lo, y_hi], height=410,
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
        )
        st.plotly_chart(fig_cmp, width="stretch")

        st.subheader("Profil Multi-Dimensi (Radar) & Efisiensi Model")
        rc1, rc2 = st.columns(2)
        with rc1:
            radar_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
            radar_names = ["Accuracy", "Precision-U", "Recall-U", "F1-U", "ROC-AUC", "PR-AUC"]
            fig_rad = go.Figure()
            for mid in "ABCDE":
                sub = runs_df[runs_df["Model"] == mid]
                r_vals = [float(sub[c].mean() * 100) for c in radar_cols]
                fig_rad.add_trace(
                    go.Scatterpolar(
                        r=r_vals + [r_vals[0]], theta=radar_names + [radar_names[0]],
                        name=f"Model {mid}", line=dict(color=MODEL_COLORS[mid], width=2.2),
                    )
                )
            r_min = max(0.0, float(np.floor(runs_df[radar_cols].min().min() * 100 - 2.0)))
            fig_rad.update_layout(
                title="Radar Profil Performa (Zoomed)",
                polar=dict(bgcolor="#151E32", radialaxis=dict(visible=True, range=[r_min, 100])),
                height=390, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.12),
            )
            st.plotly_chart(fig_rad, width="stretch")
            st.caption("Cara membaca: Skala radius di-zoom agar perbedaan tipis antar model terlihat jelas; garis makin keluar menandakan skor lebih tinggi.")

        with rc2:
            eff_rows = []
            for mid in "ABCDE":
                sub = runs_df[runs_df["Model"] == mid]
                eff_rows.append(
                    {
                        "Model": f"Model {mid}",
                        "ID": mid,
                        "Params": float(sub["Params"].mean()),
                        "F1": float(sub["f1_score"].mean() * 100),
                        "Fitur": float(sub["N_Fitur"].mean()),
                    }
                )
            eff_df = pd.DataFrame(eff_rows).set_index("ID")
            d_higher = eff_df.loc["D", "F1"] >= eff_df.loc["E", "F1"]
            pos_map = {
                "A": "top center",
                "B": "top center",
                "C": "top center",
                "D": "top left" if d_higher else "bottom left",
                "E": "bottom right" if d_higher else "top right",
            }
            fig_eff = go.Figure()
            for mid in "ABCDE":
                r = eff_df.loc[mid]
                fig_eff.add_trace(
                    go.Scatter(
                        x=[r["Params"]],
                        y=[r["F1"]],
                        mode="markers+text",
                        text=[r["Model"]],
                        textposition=pos_map[mid],
                        marker=dict(size=max(16, r["Fitur"] * 2.2), color=MODEL_COLORS[mid], line=dict(color="#F8FAFC", width=1.5)),
                        hovertemplate=(
                            f"<b>{MODEL_FULL_NAMES[mid]}</b><br>"
                            f"Bobot MLP: {r['Params']:,.0f}<br>"
                            f"F1-Unstable: {r['F1']:.2f}%<br>"
                            f"Rata-rata Parameter Input: {r['Fitur']:.1f}<extra></extra>"
                        ),
                        showlegend=False,
                    )
                )
            p_min, p_max = float(eff_df["Params"].min()), float(eff_df["Params"].max())
            p_pad = max(300.0, (p_max - p_min) * 0.18)
            f_min, f_max = float(eff_df["F1"].min()), float(eff_df["F1"].max())
            f_pad = max(0.6, (f_max - f_min) * 0.35)
            fig_eff.update_layout(
                title="Efisiensi Kompleksitas Model vs F1-Unstable",
                xaxis=dict(title="Jumlah Bobot MLP (rata-rata)", range=[max(0, p_min - p_pad), p_max + p_pad]),
                yaxis=dict(title="F1-Unstable (%)", range=[max(0, f_min - f_pad), min(100.5, f_max + f_pad)]),
                height=390, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32",
            )
            st.plotly_chart(fig_eff, width="stretch")
            st.caption("Cara membaca: Posisi makin ke kiri-atas (bobot lebih sedikit, F1 lebih tinggi) menandakan arsitektur paling efisien; ukuran titik menunjukkan jumlah parameter input.")

        st.subheader("💰 Kalkulator Dampak Operasional & Risiko Biaya FNR (Unstable Lolos)")
        st.caption(
            "Simulasi operasional tambahan berbasis rata-rata FNR 5 run: mengukur potensi kerugian jika kondisi Unstable lolos terdeteksi sebagai Stable."
        )
        fc_a, fc_b = st.columns(2)
        n_events = fc_a.number_input("Estimasi kejadian instabilitas per tahun", min_value=10, max_value=5000, value=200, step=10)
        cost_m = fc_b.number_input("Estimasi biaya kerugian per pemadaman/blackout (Juta Rp)", min_value=1.0, max_value=10000.0, value=50.0, step=5.0)

        fnr_rows = []
        for mid in "ABCDE":
            mean_fnr = float(runs_df.loc[runs_df["Model"] == mid, "fnr"].mean())
            missed = n_events * mean_fnr
            loss_m = missed * cost_m
            fnr_rows.append(
                {
                    "Model": MODEL_FULL_NAMES[mid],
                    "ID": mid,
                    "Rata-rata FNR (%)": round(mean_fnr * 100, 2),
                    "Estimasi Insiden Lolos / Tahun": round(missed, 2),
                    "Potensi Kerugian (Juta Rp / Tahun)": round(loss_m, 1),
                    "Label": f"Rp {loss_m:,.1f} Jt",
                }
            )
        fnr_df = pd.DataFrame(fnr_rows)
        st.dataframe(fnr_df.drop(columns=["ID", "Label"]), width="stretch")
        fig_fnr = px.bar(
            fnr_df, x="Model", y="Potensi Kerugian (Juta Rp / Tahun)", color="ID",
            color_discrete_map=MODEL_COLORS, text="Label", template="plotly_dark",
            title="Estimasi Eksposur Kerugian Tahunan Akibat False Negative (Makin Rendah Makin Baik)",
        )
        fig_fnr.update_traces(textposition="outside", cliponaxis=False)
        fig_fnr.update_layout(
            height=350, yaxis_range=[0, float(fnr_df["Potensi Kerugian (Juta Rp / Tahun)"].max()) * 1.18 + 1],
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", showlegend=False,
        )
        st.plotly_chart(fig_fnr, width="stretch")
    else:
        st.image("artifacts/figures/model_pipeline_comparison.png", width="stretch")

    st.subheader("Best / Mean / Std per Metrik")
    if extra["summary"] is not None:
        metric_pick = st.selectbox("Metrik", extra["summary"]["Metric"].unique())
        st.dataframe(extra["summary"][extra["summary"]["Metric"] == metric_pick].drop(columns="Metric"), width="stretch")

    st.subheader("Confusion Matrix Model Terdeploy (A–E)")
    fe = extra["fuzzy_eval"]
    cm_models = [
        ("Model A", model_A["metrics"]["confusion_matrix"], model_A["metrics"]["fnr"]),
        ("Model B", model_B["metrics"]["confusion_matrix"], model_B["metrics"]["fnr"]),
        ("Model C", model_C["metrics"]["confusion_matrix"], model_C["metrics"]["fnr"]),
        ("Model D", model_D["metrics"]["confusion_matrix"], model_D["metrics"]["fnr"]),
    ]
    if fe and "model_E_deployed_metrics" in fe:
        cm_models.append(("Model E", fe["model_E_deployed_metrics"]["confusion_matrix"], fe["model_E_deployed_metrics"]["fnr"]))

    fig_cms = make_subplots(
        rows=1, cols=len(cm_models),
        subplot_titles=[f"{nm}<br>FNR={fnr*100:.2f}%" for nm, _, fnr in cm_models],
    )
    for idx_m, (nm, cm_val, _) in enumerate(cm_models, start=1):
        arr = np.array(cm_val)
        fig_cms.add_trace(
            go.Heatmap(
                z=arr, x=["Unstable", "Stable"], y=["Unstable", "Stable"],
                colorscale="Blues", showscale=False,
                text=arr.astype(str), texttemplate="%{text}", textfont={"size": 12},
                hovertemplate=f"<b>{nm}</b><br>Aktual: %{{y}}<br>Prediksi: %{{x}}<br>Jumlah: %{{z}}<extra></extra>",
            ),
            row=1, col=idx_m,
        )
        fig_cms.update_yaxes(autorange="reversed", row=1, col=idx_m)
        fig_cms.update_xaxes(title_text="Prediksi", row=1, col=idx_m)
    fig_cms.update_yaxes(title_text="Aktual", row=1, col=1)
    fig_cms.update_layout(height=325, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151E32", margin=dict(l=20, r=20, t=55, b=35))
    st.plotly_chart(fig_cms, width="stretch")

    with st.expander("Lihat Kurva ROC / Precision-Recall & Confusion Matrix Agregat Seluruh Run (Gambar Laporan)"):
        if os.path.exists("artifacts/figures/roc_pr_curves.png"):
            st.image("artifacts/figures/roc_pr_curves.png", width="stretch")
        if os.path.exists("artifacts/figures/confusion_matrices_pooled.png"):
            st.image("artifacts/figures/confusion_matrices_pooled.png", width="stretch")

    st.subheader("Uji Signifikansi Statistik")
    st.caption(
        "Cara membaca: Perbedaan dua model dianggap signifikan secara statistik bila p-value terkoreksi Holm (p_ttest_holm atau p_holm) < 0,05. "
        "Catatan khusus: dengan n = 5 run, uji Wilcoxon exact dua sisi secara matematis memiliki batas bawah p = 0,0625 sehingga tidak mungkin < 0,05."
    )
    if extra["paired"] is not None:
        st.markdown("**Uji berpasangan antar run** (seed yang sama; p-value dikoreksi Holm).")
        metric_stat = st.selectbox("Metrik uji", extra["paired"]["Metrik"].unique(), key="stat_metric")
        st.dataframe(extra["paired"][extra["paired"]["Metrik"] == metric_stat].drop(columns="Metrik").round(4), width="stretch")
    if extra["mcnemar"] is not None:
        st.markdown("**McNemar exact** pada prediksi data uji model yang dideploy (p-value dikoreksi Holm).")
        st.dataframe(extra["mcnemar"].round(4), width="stretch")
    if extra["mcnemar_runs"] is not None:
        with st.expander("McNemar per run"):
            st.dataframe(extra["mcnemar_runs"].round(4), width="stretch")

    if runs_df is not None:
        with st.expander("Hasil setiap run (data mentah multi-run)"):
            st.dataframe(runs_df, width="stretch")

    st.info(
        "Selisih antar model yang lebih kecil dari standar deviasi antar-run tidak dapat dianggap perbedaan nyata. "
        "Model E menambahkan lapisan keputusan fuzzy (4 level risiko) di atas Model D; metriknya dihitung dengan "
        "pemetaan {Unstable, Critical} → unstable."
    )
