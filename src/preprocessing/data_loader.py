import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import DATA_SET_PATH, MODEL_CONFIG, ARTIFACT_DIRS, UNSTABLE, STABLE


@dataclass
class DataBundle:
    """Semua keluaran preprocessing dalam satu objek.

    *_raw  : fitur ASLI (belum di-scaling). Dipakai GA/PSO agar scaling dilakukan DI DALAM tiap
             fold cross-validation (tanpa kebocoran statistik fold validasi).
    X_*    : fitur ter-scaling (scaler di-fit HANYA pada data train). Dipakai untuk model akhir.
    """
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list
    scaler: StandardScaler
    # Nilai kontinu `stab` baris uji. HANYA untuk validasi pasca-prediksi (mis. korelasi risk score fuzzy);
    # tidak pernah masuk fitur, scaler, GA, PSO, maupun pelatihan.
    stab_test: np.ndarray = None


def verify_no_leakage(b: DataBundle) -> None:
    """Pemeriksaan otomatis anti-leakage; menghentikan program jika ada pelanggaran."""
    assert not ({"stab", "stabf"} & set(b.feature_names)), "Kolom target/turunan target masuk ke fitur"
    assert b.scaler.n_samples_seen_ == len(b.X_train_raw), "Scaler tidak di-fit tepat pada data train"
    assert np.allclose(b.X_train.mean().values, 0.0, atol=1e-8), "Rata-rata train ter-scaling harus 0"
    assert np.allclose(b.X_train.std(ddof=0).values, 1.0, atol=1e-8), "Std train ter-scaling harus 1"
    assert np.allclose(b.scaler.transform(b.X_test_raw), b.X_test.values), "Test harus memakai scaler train"
    assert len(b.X_train) == len(b.y_train) and len(b.X_test) == len(b.y_test)
    # proporsi kelas pada train/test harus (hampir) sama -> stratified
    gap = abs((b.y_train == UNSTABLE).mean() - (b.y_test == UNSTABLE).mean())
    assert gap < 0.01, f"Split tidak stratified (selisih proporsi {gap:.4f})"


def load_data_bundle(save_scaler: bool = True) -> DataBundle:
    if not os.path.exists(DATA_SET_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan di '{DATA_SET_PATH}'. Jalankan Tahap 0 terlebih dahulu!")

    df = pd.read_csv(DATA_SET_PATH)

    # Hapus kolom kontinu 'stab' untuk mencegah data leakage; gunakan label biner 'stabf'
    X = df.drop(columns=['stab', 'stabf'])
    y = df['stabf'].map({'unstable': UNSTABLE, 'stable': STABLE})
    assert y.notna().all(), "Label stabf harus 'stable' atau 'unstable'"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=MODEL_CONFIG["test_size"],
        random_state=MODEL_CONFIG["random_state"],
        stratify=y
    )

    # Fit StandardScaler hanya pada data training agar bebas data leakage (Bagian 6 PDF)
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    if save_scaler:
        os.makedirs(ARTIFACT_DIRS["scalers"], exist_ok=True)
        joblib.dump(scaler, os.path.join(ARTIFACT_DIRS["scalers"], "scaler.joblib"))

    bundle = DataBundle(
        X_train_raw=X_train.reset_index(drop=True),
        X_test_raw=X_test.reset_index(drop=True),
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=X.columns.tolist(),
        scaler=scaler,
        stab_test=df.loc[X_test.index, "stab"].to_numpy(),
    )
    verify_no_leakage(bundle)
    return bundle


def load_and_preprocess_data():
    """Antarmuka lama (kompatibel): (X_train_scaled, X_test_scaled, y_train, y_test, feature_names)."""
    b = load_data_bundle()
    return b.X_train, b.X_test, b.y_train, b.y_test, b.feature_names
