import os

_BASE_DIR = "/content" if os.path.exists("/content") else "."
DATA_SET_PATH = os.path.join(_BASE_DIR, "Data_for_UCI_named.csv")

ARTIFACT_DIRS = {
    "models": "artifacts/models",
    "scalers": "artifacts/scalers",
    "results": "artifacts/results",
    "figures": "artifacts/figures"
}

# ---------------------------------------------------------------------------
# Reproducibility: satu seed global. Run independen ke-i memakai SEED + i * RUN_SEED_STEP
# (run 1 = seed 42, identik dengan notebook sebelumnya).
# ---------------------------------------------------------------------------
SEED = 42
RUN_SEED_STEP = 10

# Jumlah run independen untuk SEMUA eksperimen stokastik (GA, PSO, dan pelatihan model A-E).
# Dokumen tugas (Bagian 6): hasil GA/PSO tidak boleh disimpulkan dari satu run.
N_RUNS = 5

MODEL_CONFIG = {
    "test_size": 0.15,
    "random_state": SEED,
    "max_iter": 500
}

# Encoding label dipertahankan dari notebook sebelumnya agar dashboard tidak berubah:
# unstable = 0, stable = 1  ->  predict_proba[:, 0] adalah P(Unstable).
# Semua metrik (Precision/Recall/F1/FNR) dihitung untuk kelas Unstable (kelas risiko).
UNSTABLE = 0
STABLE = 1

GA_DEFAULTS: dict = {
    "population_size": 15,
    "n_generations": 10,
    "crossover_rate": 0.8,
    "mutation_rate": 0.05,
    "tournament_size": 3,
    "elitism": 2,
    "cv_folds": 2,
    "feature_penalty": 0.01,
    "n_runs": N_RUNS
}

# Fase 2 - fitness PSO diselaraskan dengan pelatihan akhir. Dasar pemilihan (24 konfigurasi acak, referensi = 3-fold,
# max_iter=500): konfigurasi lama (2-fold, 40 iterasi) meremehkan akurasi rata-rata 1,86 pp (Spearman 0,77);
# 3-fold, 60 iterasi, patience 8 -> selisih 0,28 pp (Spearman 0,81). Lihat artifacts/results/pso_fidelity.json
# jika scripts/check_pso_fidelity.py dijalankan.
PSO_DEFAULTS: dict = {
    "n_particles": 12,
    "n_iterations": 10,
    "w": 0.7,
    "c1": 1.5,
    "c2": 1.5,
    "cv_folds": 3,
    "fitness_max_iter": 60,
    "fitness_n_iter_no_change": 8,
    "log_scale_params": ["learning_rate_init", "alpha"],
    "n_runs": N_RUNS
}

# learning_rate_init dan alpha disampel log-uniform (rentang melintasi beberapa orde besar)
PSO_PARAM_BOUNDS = {
    "hidden_layer_1": (16, 128),
    "hidden_layer_2": (8, 64),
    "learning_rate_init": (0.0002, 0.03),
    "alpha": (0.00001, 0.1)
}

# Mode uji cepat (hanya untuk memeriksa bahwa kode berjalan; BUKAN untuk hasil laporan).
# Aktif jika variabel lingkungan SMARTGRID_SMOKE=1.
SMOKE_MODE = os.environ.get("SMARTGRID_SMOKE") == "1"
if SMOKE_MODE:
    N_RUNS = 2
    GA_DEFAULTS.update(population_size=6, n_generations=3, n_runs=N_RUNS)
    PSO_DEFAULTS.update(n_particles=5, n_iterations=3, n_runs=N_RUNS)
