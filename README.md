# Smart Grid Stability Assessment (Hybrid GA - PSO - MLP - Fuzzy Logic)
**Tugas Besar Kecerdasan Buatan (TE2514031) — Kelompok 2 (Institut Teknologi Kalimantan)**
Pengampu: Ir. Muhammad Ridho Dewanto, S.T., M.T. · Semester Gasal 2026/2027

## Anggota Kelompok 2
- **Rehan Gathfan** (04231076)
- **Rafi Muhammad Akbar** (04231074)
- **Fariz Ridhwan** (04231031)
- **Irvan Saputra** (04231041)

## Ringkasan
Sistem memprediksi apakah smart grid **Stable** atau **Unstable** dari 12 parameter simulasi (`tau1-4`, `p1-4`, `g1-4`)
pada dataset UCI ID 471 (10.000 baris, 63,8% Unstable).

```
Dataset UCI -> Preprocessing -> GA (seleksi fitur) -> PSO (hyperparameter MLP) -> MLP -> Fuzzy Mamdani (Secure/Alert/Unstable/Critical) -> Streamlit
```

| Model | Komponen |
|---|---|
| A | Baseline MLP |
| B | GA + MLP |
| C | PSO + MLP |
| D | GA + PSO + MLP |
| E | D + Fuzzy Inference System (keputusan 4 level) |

## Cara menjalankan
Semua perintah dijalankan dari folder akar proyek.

```bash
pip install -r requirements.txt
python scripts/run_full_benchmark.py      # latih A-E (5 run independen), uji statistik, simpan artefak ke artifacts/ (±20-30 menit)
python scripts/make_report_assets.py      # kumpulkan tabel + grafik + ringkasan untuk laporan PDF dan video demo
streamlit run app.py                      # dashboard 8 halaman
python scripts/check_pso_fidelity.py      # (opsional, ±4 menit) uji kesesuaian fitness PSO dengan pelatihan akhir
```

Dataset: letakkan `Data_for_UCI_named.csv` di folder akar (atau `/content` di Google Colab) bila unduhan otomatis di notebook gagal.
Uji cepat kode (bukan untuk laporan): `SMARTGRID_SMOKE=1 python scripts/run_full_benchmark.py` (anggaran GA/PSO sangat kecil, 2 run).

## Keputusan metodologi
| Aspek | Keputusan |
|---|---|
| Kebocoran target | Kolom `stab` dibuang (`stab > 0` identik dengan `unstable`) |
| Split | Stratified train/test 85:15, seed 42 |
| Scaling | `StandardScaler` di-fit **hanya** pada data train untuk model akhir. Pada GA/PSO, scaler dilatih ulang **di dalam tiap fold** cross-validation (Pipeline), sehingga statistik fold validasi tidak bocor |
| Metrik | Accuracy, Precision, Recall, F1 untuk **kelas Unstable** (kelas risiko), F1-macro, FNR (Unstable yang lolos terprediksi Stable) dan confusion matrix. Accuracy tidak dipakai sendirian karena kelas tidak seimbang |
| Eksperimen stokastik | Semua model A-E dijalankan `N_RUNS = 5` kali independen (seed `42 + 10*i`); dilaporkan **Best / Mean / Std (ddof=1)**. GA 5 run, PSO 5 run untuk Model C dan 5 run untuk Model D |
| Replikasi Model D | Run ke-i memakai fitur hasil GA run ke-i, lalu PSO run ke-i pada fitur tersebut (variasi GA + PSO ikut terukur) |
| Model untuk dashboard | B, C, D = run dengan fitness CV tertinggi pada data train; **tidak** dipilih dari data uji |
| Fitness PSO | `learning_rate_init` dan `alpha` disampel **log-uniform**. CV 3-fold, `max_iter=60`, `n_iter_no_change=8` dengan scaler per fold. Dipilih dari uji fidelitas (24 konfigurasi acak vs pelatihan akhir): konfigurasi lama (2-fold, 40 iterasi) meremehkan akurasi rata-rata 1,86 pp dan korelasi peringkat Spearman hanya 0,77; konfigurasi baru 0,28 pp dan 0,81 |
| Uji signifikansi | Paired t-test dan Wilcoxon antar run (seed berpasangan) + McNemar exact pada prediksi uji; p-value dikoreksi Holm. Dengan n = 5, Wilcoxon exact tidak dapat menghasilkan p < 0,0625 |
| Metrik tambahan | ROC-AUC dan PR-AUC (kelas Unstable); Model E memakai risk score fuzzy sebagai skor |
| Validasi Model E | Distribusi keputusan 4 level vs label asli pada seluruh data uji, dan korelasi risk score dengan `stab` asli. `stab` dipakai **hanya setelah prediksi**, bukan untuk pelatihan, seleksi, atau tuning |
| Model E | Probabilitas Unstable dari Model D + indeks stres fisik (tau, g) -> Mamdani, centroid. Pemetaan ke biner: {Unstable, Critical} -> unstable, ditetapkan sebelum evaluasi dan tidak disetel pada data uji |

## Struktur
```
config.py                      # seed, jumlah run, parameter GA/PSO, ruang pencarian
src/preprocessing/data_loader.py   # split, scaler, verifikasi anti-leakage
src/optimization/ga_selector.py    # GA seleksi fitur (scaler per fold)
src/optimization/pso_optimizer.py  # PSO hyperparameter MLP
src/fuzzy/grid_fuzzy.py            # Mamdani FIS (9 aturan, defuzzifikasi centroid)
src/evaluation/stats_tests.py      # paired t-test, Wilcoxon, McNemar exact, koreksi Holm
src/evaluation/report_plots.py     # ROC/PR, frekuensi fitur GA, confusion matrix agregat
scripts/run_full_benchmark.py      # eksperimen A-E multi-run + uji statistik + artefak
scripts/make_report_assets.py      # paket tabel/grafik/ringkasan untuk laporan
scripts/check_pso_fidelity.py      # uji fidelitas fitness PSO (opsional)
app.py                             # dashboard Streamlit 8 halaman
artifacts/                         # model, scaler, hasil JSON/CSV, grafik
```

## Reproducibility
- Seed tunggal di `config.py`; versi library saat training tersimpan di `artifacts/results/environment.json`.
- Model disimpan dengan `joblib` (pickle) dan **bergantung pada versi scikit-learn**. `requirements.txt` dibuat otomatis dari versi yang dipakai saat training (sel Tahap 4 pada notebook); dashboard menampilkan peringatan bila versinya berbeda.
- Jika instalasi versi persis gagal di Streamlit Cloud, pertahankan `scikit-learn` dan `numpy` pada versi training dan longgarkan paket lain.

## Deploy ke Streamlit Community Cloud (URL publik)
1. Buat repositori GitHub **publik**; unggah isi `Smart_Grid_Kelompok2_Deploy.zip` (ekstrak, lalu unggah ke akar repositori: `app.py`, `requirements.txt`, `artifacts/`, `src/`, dst.).
2. Di https://share.streamlit.io pilih *New app* → repositori tersebut → *Main file path* `app.py`.
3. Pada *Advanced settings* pilih versi Python yang sama dengan Colab (lihat `artifacts/results/environment.json`, kunci `python`).
4. Bila instalasi versi persis gagal, pertahankan `scikit-learn` dan `numpy` pada versi training dan longgarkan paket lain.
5. Buka URL aplikasi dari jendela privat untuk memastikan dapat diakses tanpa login.

## Dashboard
Halaman 7 menyediakan preset skenario, gauge Grid Risk Score, firing strength aturan aktif, dan perbandingan langsung output Model A–E untuk input yang sama. Halaman 8 memuat tabel multi-run, ROC/PR, confusion matrix, dan uji signifikansi.

## Status deliverable (dokumen Bagian 8)
| Deliverable | Status |
|---|---|
| Kode modular + README + requirements.txt | Ada |
| Artefak model untuk dashboard | Dihasilkan oleh `run_full_benchmark.py` |
| URL Streamlit publik | Belum (deploy ke Streamlit Community Cloud dari repositori GitHub publik) |
| Laporan PDF | Belum |
| Video demo | Belum |
