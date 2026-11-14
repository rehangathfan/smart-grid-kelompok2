"""Grafik siap-laporan: ROC, Precision-Recall, frekuensi fitur GA, confusion matrix agregat."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

COLORS = {"A": "#95a5a6", "B": "#3498db", "C": "#9b59b6", "D": "#27ae60", "E": "#e67e22"}
NAMES = {"A": "A Baseline", "B": "B GA+NN", "C": "C PSO+NN", "D": "D GA+PSO+NN", "E": "E D+Fuzzy"}


def roc_pr_figure(y_pos, scores: dict, path, show=True):
    """y_pos: 1 untuk Unstable (kelas positif). scores: {model: skor risiko Unstable}."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, s in scores.items():
        fpr, tpr, _ = roc_curve(y_pos, s)
        axes[0].plot(fpr, tpr, color=COLORS[k], lw=2, label=f"{NAMES[k]} (AUC={roc_auc_score(y_pos, s):.4f})")
        pr, rc, _ = precision_recall_curve(y_pos, s)
        axes[1].plot(rc, pr, color=COLORS[k], lw=2, label=f"{NAMES[k]} (AP={average_precision_score(y_pos, s):.4f})")
    axes[0].plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall Unstable)")
    axes[0].set_title("Kurva ROC (kelas positif = Unstable)", fontweight="bold")
    axes[0].set_xlim(0, 0.25)        # zoom: semua kurva berada dekat pojok kiri atas
    axes[0].set_ylim(0.85, 1.005)
    axes[1].set_xlabel("Recall (Unstable)")
    axes[1].set_ylabel("Precision (Unstable)")
    axes[1].set_title("Kurva Precision-Recall", fontweight="bold")
    axes[1].set_xlim(0.85, 1.005)
    axes[1].set_ylim(0.85, 1.005)
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left", fontsize=8)
    fig.text(0.5, 0.005, "Sumbu di-zoom ke area kurva; Model E memakai risk score fuzzy sebagai skor.", ha="center", fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close()


def feature_frequency_figure(freq: dict, n_runs, selected_best, path, show=True):
    """Proporsi run GA yang memilih tiap fitur (fitur terpilih pada run terbaik diberi warna tegas)."""
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    cols = ["#2a78d6" if n in selected_best else "#b9c4d0" for n in names]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{int(round(v * n_runs))}/{n_runs}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Proporsi run yang memilih fitur")
    ax.set_title(f"Frekuensi Seleksi Fitur GA ({n_runs} run independen)", fontweight="bold")
    ax.text(0.99, 0.95, "biru = terpilih pada run GA terbaik", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close()


def pooled_confusion_figure(cms: dict, path, show=True):
    """cms: {model: jumlah confusion matrix seluruh run (urutan [Unstable, Stable])}. Ditampilkan sebagai % per baris."""
    fig, axes = plt.subplots(1, len(cms), figsize=(3.5 * len(cms), 3.7))
    for ax, (k, cm) in zip(axes, cms.items()):
        cm = np.asarray(cm, dtype=float)
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        sns.heatmap(pct, annot=[[f"{v:.1f}%\n(n={int(c)})" for v, c in zip(rp, rc)] for rp, rc in zip(pct, cm)], fmt="",
                    cmap="Blues", vmin=0, vmax=100, cbar=False, xticklabels=["Unstable", "Stable"],
                    yticklabels=["Unstable", "Stable"], ax=ax)
        ax.set_title(f"Model {k}\nFNR={pct[0, 1]:.2f}%", fontweight="bold", fontsize=10)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    fig.suptitle("Confusion Matrix agregat seluruh run (persen per baris)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
