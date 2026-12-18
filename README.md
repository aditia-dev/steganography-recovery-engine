# Steganography Recovery Engine

Mesin pemulihan kredensial *passwordless* berbasis steganografi hibrida adaptif **2-level DWT-DCT (`db4`) + Scalar QIM**, enkripsi terotentikasi **AES-256-GCM**, dan koreksi galat **Reed-Solomon**.

Proyek ini dirancang untuk menyisipkan token pemulihan akun ke dalam citra *grayscale* 512×512 agar tetap tahan terhadap kompresi *lossy* (JPEG), derau, dan *cropping*, sekaligus mampu mendeteksi manipulasi bit (*tampering*), token kedaluwarsa, dan pengiriman ulang (*replay attack*). Proyek juga menyertakan pembanding *baseline* **1-LSB statis** serta *pipeline* evaluasi otomatis (CSV, grafik 300 DPI, dan laporan HTML).

---

## Cara Kerja Singkat

```text
[Token JSON] -> [AES-256-GCM] -> [Reed-Solomon] -> [DWT-DCT + QIM] -> [Stego Image]
                                                                            |
                                                               (Kompresi / Serangan)
                                                                            v
[Token Valid] <- [Cek Waktu/Nonce] <- [Cek Tag GCM] <- [Koreksi RS] <- [Ekstraksi]
```

Empat modul utama di `src/`:
- **`token_builder.py`** — Menyusun token JSON kanonikal (`version`, `account_pubkey_id`, `bio_id_hash`, `timestamp`, `nonce`, `expiry_time`) dan memvalidasi masa berlaku serta *anti-replay*.
- **`crypto_ecc.py`** — Enkripsi AES-256-GCM (`AAD = user_id|v{version}`) + *balanced chunking* Reed-Solomon pada GF(2⁸) dengan tiga profil paritas: `LIGHT` (2t=32), `MEDIUM` (2t=64), dan `HIGH` (2t=128).
- **`stego_dwtdct.py`** — Dekomposisi 2-level `db4` DWT (`LH2`, `HL2`) + DCT 2×2 pada top 20% blok 8×8 bertekstur tertinggi (819 byte kapasitas), *byte-level interleaving*, dan Scalar QIM (`delta = 51.0`).
- **`recovery_engine.py`** — Orkestrator siklus `enroll()` dan `recover()` beserta pencatatan waktu komputasi dan status keputusan (`SUCCESS`, `DETECTED_FAILURE`, `REJECTED_TAMPERING`, `REJECTED_EXPIRED`, `REJECTED_REPLAY`).

---

## Struktur Direktori

```text
steganography-recovery-engine/
├── src/
│   ├── config.py                     # Parameter default (stego, AEAD, RS, serangan, target)
│   ├── token_builder.py              # Pembuatan & validasi token + anti-replay
│   ├── crypto_ecc.py                 # AES-256-GCM + Reed-Solomon balanced chunking
│   ├── stego_dwtdct.py               # Steganografi adaptif 2-level DWT-DCT + QIM
│   ├── recovery_engine.py            # Orkestrator end-to-end enroll() & recover()
│   ├── attacks.py                    # Simulator serangan S0–S7b
│   ├── metrics.py                    # Kalkulasi MSE, PSNR, SSIM, BER, SER, R_succ
│   ├── baseline_lsb.py               # Pembanding 1-LSB statis (tanpa ECC/tag/nonce)
│   └── dataset_loader.py             # Pemindai & stratified sampler dataset 512x512
├── experiments/
│   ├── tune_qim_delta.py             # Grid search nilai QIM delta pada citra pilot
│   ├── diagnose_qim_coefficients.py  # Diagnostik error per koefisien DCT
│   ├── compare_wavelets_qim.py       # Komparasi mother wavelet 2-level DWT
│   ├── run_benchmark.py              # Runner benchmark paralel (pilot / dir / manifest)
│   ├── generate_reports.py           # Pembuat tabel (CSV/MD) & grafik fig1–fig5
│   ├── analyze_strata_and_ablation.py# Analisis per stratum tekstur & perbandingan delta
│   ├── export_visual_comparison.py   # Ekspor gambar Cover vs Stego vs Difference Map
│   └── export_step_by_step_report.py # Ekspor laporan HTML polos alur step-by-step
├── tests/                            # 48 unit & integration test (pytest)
├── data/                             # Folder lokal dataset & file manifes CSV
├── requirements.txt
└── README.md
```

---

## Instalasi Lokal

Kebutuhan: **Python 3.10+** (direkomendasikan menggunakan *virtual environment*).

### Opsi 1: Menggunakan `uv` (Direkomendasikan)

```bash
git clone <url-repositori-anda>
cd steganography-recovery-engine

uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Opsi 2: Menggunakan `venv` dan `pip`

```bash
git clone <url-repositori-anda>
cd steganography-recovery-engine

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> Pada Windows PowerShell, aktifkan environment dengan `.venv\Scripts\Activate.ps1`.

### Verifikasi Instalasi

Jalankan seluruh pengujian otomatis untuk memastikan lingkungan sudah siap:

```bash
pytest -v
```

Jika seluruh 48 tes berstatus `PASSED`, semua modul dan *pipeline* siap digunakan.

---

## Panduan Eksekusi Step-by-Step

Pastikan `.venv` sudah aktif dan perintah dijalankan dari direktori *root* repositori.

### Alur A — Coba Cepat Tanpa Dataset Eksternal

Cocok untuk langsung memahami sistem tanpa perlu menyiapkan folder dataset besar.

1. **Uji coba mesin inti (demo singkat 1 citra standar):**
   ```bash
   python -m src.recovery_engine
   ```
   Menampilkan hasil `enroll`, `recover`, blokir *replay*, dan waktu eksekusi untuk profil `LIGHT`, `MEDIUM`, dan `HIGH`.

2. **Jalankan benchmark cepat pada 12 citra pilot (`scikit-image`):**
   ```bash
   python -m experiments.run_benchmark \
       --mode pilot \
       --output-dir experiments/results/pilot
   ```
   Menghasilkan `raw_trials.csv`, `security_checks.csv`, dan `run_metadata.json`.

3. **Buat tabel dan grafik dari hasil benchmark pilot:**
   ```bash
   python -m experiments.generate_reports \
       --input-dir experiments/results/pilot
   ```
   Cek hasilnya di `experiments/results/pilot/tables/` dan `experiments/results/pilot/figures/`.

4. **Buat laporan HTML *step-by-step* menggunakan gambar bebas (opsional):**
   ```bash
   python -m experiments.export_step_by_step_report \
       --image-path /path/ke/gambar_anda.jpg
   ```
   Buka file `.html` yang dihasilkan di `experiments/results/demo_reports/` menggunakan browser. Gambar RGB/ukuran bebas otomatis dikonversi ke *grayscale* dan *center-crop* ke 512×512.

---

### Alur B — Eksperimen Penuh Dengan Dataset Citra (512×512 Grayscale)

Digunakan untuk evaluasi berskala besar (misalnya BOSSbase 1.01 berisi 10.000 citra `.pgm` atau `.png`).

1. **Siapkan folder dataset:**
   Letakkan seluruh berkas citra *lossless* 8-bit *grayscale* 512×512 (`.pgm`, `.png`, `.bmp`, `.tif`, `.tiff`) ke dalam `data/bossbase/`. Pemindaian dilakukan secara rekursif, jadi subfolder di dalamnya tetap terbaca.

2. **Buat manifes sampel acak terstratifikasi (500 citra, 5 strata tekstur):**
   ```bash
   python -m src.dataset_loader \
       --data-dir data/bossbase \
       --sample-size 500 \
       --strata 5 \
       --seed 42 \
       --output-manifest data/bossbase_500_manifest.csv
   ```
   Langkah ini hanya perlu dilakukan sekali agar daftar sampel tersimpan dan konsisten untuk run berikutnya.

3. **Jalankan benchmark utama (`delta = 51.0`):**
   ```bash
   python -m experiments.run_benchmark \
       --mode manifest \
       --manifest data/bossbase_500_manifest.csv \
       --data-dir data/bossbase \
       --output-dir experiments/results/bossbase_500
   ```
   *(Opsional: tambahkan `--limit 10` untuk tes cepat sebelum menjalankan seluruh 500 citra.)*

4. **Buat tabel dan grafik utama (`table1`–`table4`, `fig1`–`fig5`):**
   ```bash
   python -m experiments.generate_reports \
       --input-dir experiments/results/bossbase_500
   ```

5. **(Opsional) Jalankan benchmark pembanding/ablasi dengan `delta = 54.0`:**
   ```bash
   python -m experiments.run_benchmark \
       --mode manifest \
       --manifest data/bossbase_500_manifest.csv \
       --data-dir data/bossbase \
       --delta 54.0 \
       --output-dir experiments/results/bossbase_500_d54

   python -m experiments.generate_reports \
       --input-dir experiments/results/bossbase_500_d54
   ```

6. **Jalankan analisis per stratum tekstur dan perbandingan ablasi (`table5`–`table6`, `fig6`–`fig7`):**
   ```bash
   python -m experiments.analyze_strata_and_ablation \
       --primary-dir experiments/results/bossbase_500 \
       --ablation-dir experiments/results/bossbase_500_d54 \
       --manifest data/bossbase_500_manifest.csv \
       --output-dir experiments/results/bossbase_500_analysis
   ```
   *(Jika tidak menjalankan langkah 5, cukup hapus baris `--ablation-dir`.)*

7. **(Opsional) Inspeksi visual satu citra dari manifes:**
   ```bash
   # Ekspor gambar perbandingan Cover | Stego | Difference Map (300 DPI)
   python -m experiments.export_visual_comparison \
       --image-id 1158 \
       --delta 51.0 \
       --include-attacks

   # Ekspor laporan HTML polos step-by-step untuk citra yang sama
   python -m experiments.export_step_by_step_report \
       --image-id 1158 \
       --delta 51.0
   ```

---

## Daftar Lengkap Command & Parameter

Semua perintah dijalankan dari *root* proyek dengan format `python -m <modul> [parameter]`.

### 1. `src.dataset_loader` — Sampling Dataset & Pembuatan Manifes CSV

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--data-dir` | **Wajib** | Folder *root* berisi citra *lossless* 512×512 *grayscale* (`.pgm`/`.png`/`.bmp`/`.tif`/`.tiff`). |
| `--sample-size` | `500` | Jumlah citra sampel yang diambil dari populasi. |
| `--strata` | `5` | Jumlah kelompok kuantil berdasarkan skor tekstur (rata-rata varians lokal 3×3). |
| `--seed` | `42` | *Random seed* agar hasil sampling dapat direproduksi ulang. |
| `--workers` | otomatis (`core - 1`) | Jumlah proses paralel CPU saat memindai berkas citra. |
| `--output-manifest` | `data/bossbase_500_manifest.csv` | Lokasi berkas manifes CSV keluaran. |

### 2. `experiments.run_benchmark` — Eksekusi Benchmark Paralel (S0–S7b)

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--mode` | `pilot` | Sumber citra: `pilot` (12 citra `scikit-image`), `dir` (baca langsung folder), atau `manifest` (baca daftar CSV terstratifikasi). |
| `--data-dir` | `None` | Folder dataset 512×512. **Wajib** jika `--mode dir` atau `--mode manifest`. |
| `--manifest` | `None` | Jalur berkas CSV manifes. **Wajib** jika `--mode manifest`. |
| `--limit` | `None` | Batasi jumlah citra yang diproses (berguna untuk uji cepat). |
| `--output-dir` | `experiments/results/pilot` | Folder keluaran untuk `raw_trials.csv`, `security_checks.csv`, dan `run_metadata.json`. |
| `--workers` | otomatis (`core - 1`) | Jumlah proses paralel CPU saat menjalankan benchmark. |
| `--wavelet` | `db4` | *Override* jenis *mother wavelet* (mis. `haar`, `db2`, `db4`, `sym4`, `bior4.4`). |
| `--delta` | `51.0` | *Override* langkah kuantisasi Scalar QIM (`delta`). |
| `--seed` | `42` | *Random seed* eksperimen untuk serangan yang bersifat acak. |

### 3. `experiments.generate_reports` — Pembuat Tabel & Grafik Utama

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--input-dir` | `experiments/results/pilot` | Folder hasil `run_benchmark` yang berisi `raw_trials.csv`, `security_checks.csv`, dan `run_metadata.json`. |
| `--output-dir` | sama dengan `--input-dir` | Folder tujuan pembuatan subdirektori `tables/` dan `figures/`. |

### 4. `experiments.analyze_strata_and_ablation` — Analisis Stratum & Uji Ablasi

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--primary-dir` | `experiments/results/bossbase_500` | Folder hasil benchmark utama (mis. `delta = 51.0`). |
| `--ablation-dir` | `None` | Folder hasil benchmark pembanding (mis. `delta = 54.0`). Opsional; jika diisi akan menghasilkan `table6` dan `fig7`. |
| `--manifest` | `data/bossbase_500_manifest.csv` | Berkas manifes CSV untuk menggabungkan label stratum tekstur. |
| `--output-dir` | `experiments/results/bossbase_500_analysis` | Folder keluaran subdirektori `tables/` dan `figures/`. |

### 5. `experiments.export_visual_comparison` — Gambar Cover vs Stego vs Difference Map

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--image-id` | `1158` | ID citra pada berkas manifes. |
| `--manifest` | `data/bossbase_500_manifest.csv` | Berkas manifes sampel CSV. |
| `--data-dir` | `data/bossbase` | Folder *root* dataset citra. |
| `--delta` | `51.0` | Langkah kuantisasi Scalar QIM. |
| `--profile` | `HIGH` | Profil paritas Reed-Solomon: `LIGHT`, `MEDIUM`, atau `HIGH`. |
| `--diff-vmax` | otomatis (persentil 99,5) | Batas atas *colorbar* pada panel *Difference Map*. |
| `--seed` | `42` | *Seed* deterministik untuk kunci, IV, dan *interleaving*. |
| `--include-attacks` | nonaktif (`False`) | *Flag* tambahan untuk menampilkan baris kedua berisi masker 20%, JPEG Q50, dan Crop 10%. |
| `--output` | otomatis di `bossbase_500_analysis/figures/` | Jalur berkas PNG keluaran kustom. |

### 6. `experiments.export_step_by_step_report` — Laporan HTML Alur Step-by-Step

| Parameter | Wajib / Default | Penjelasan |
| :--- | :--- | :--- |
| `--image-id` | `1158` (jika `--image-path` kosong) | ID citra dari manifes dataset (tidak dapat digabung dengan `--image-path`). |
| `--image-path` | `None` | Jalur file gambar bebas (PNG/JPG/PGM/BMP, RGB/*grayscale*, ukuran bebas; otomatis disesuaikan ke 512×512 *grayscale*). Tidak dapat digabung dengan `--image-id`. |
| `--manifest` | `data/bossbase_500_manifest.csv` | Berkas manifes sampel CSV (dipakai saat mode `--image-id`). |
| `--data-dir` | `data/bossbase` | Folder *root* dataset (dipakai saat mode `--image-id`). |
| `--delta` | `51.0` | Langkah kuantisasi Scalar QIM. |
| `--profile` | `HIGH` | Profil paritas Reed-Solomon: `LIGHT`, `MEDIUM`, atau `HIGH`. |
| `--focus-scenario` | `S3_JPEG_50` | Skenario acuan untuk menampilkan token akhir: `NONE`, `S1_JPEG_90`, `S2_JPEG_75`, `S3_JPEG_50`, `S4_JPEG_30`, `S5_GAUSSIAN_NOISE`, `S6_CROP_10`, `S7A_BITFLIP_5`, `S7B_TAMPER_1BIT`. Jika gagal pulih, fallback ke `NONE`. |
| `--seed` | `42` | *Seed* deterministik agar hasil laporan konsisten saat dijalankan ulang. |
| `--output` | otomatis di `experiments/results/demo_reports/` | Jalur berkas HTML keluaran kustom. |

### 7. Command Tanpa Parameter (Demo, Diagnostik, & Tes)

| Command | Fungsi |
| :--- | :--- |
| `pytest -v` | Menjalankan seluruh 48 *unit* dan *integration test*. |
| `python -m src.stego_dwtdct` | Verifikasi singkat proses *embed* & *extract* modul DWT-DCT. |
| `python -m src.recovery_engine` | Demo *end-to-end* `enroll`, `recover`, *anti-replay*, dan waktu proses. |
| `python -m experiments.tune_qim_delta` | *Grid search* nilai `qim_delta` (24–60) pada 12 citra pilot. |
| `python -m experiments.diagnose_qim_coefficients` | Diagnostik BER & galat P90 per posisi koefisien DCT (`LH2`/`HL2`). |
| `python -m experiments.compare_wavelets_qim` | Komparasi *wavelet* (`haar`, `db2`, `db4`, `sym4`, `bior2.2`, `bior4.4`). |

---

## Ringkasan Skenario Uji (`S0`–`S7b`) & Parameter Default

| Parameter | Nilai Default |
| :--- | :--- |
| Dimensi Citra Pembawa | 512×512 piksel, 8-bit *grayscale* *lossless* |
| Transformasi & Kuantisasi | 2-level `db4` (`LH2`, `HL2`) + DCT 2×2 + Scalar QIM (`delta = 51.0`) |
| Seleksi Adaptif & Kapasitas | Top 20% varians lokal 3×3 (819 blok 8×8 = 819 byte) |
| Enkripsi AEAD | AES-256-GCM (Key 256-bit, IV 96-bit, Tag 128-bit, `AAD = user_id\|v1`) |
| Profil Reed-Solomon | `LIGHT` (2t=32, t=16), `MEDIUM` (2t=64, t=32), `HIGH` (2t=128, t=64) |
| Target Evaluasi | PSNR ≥ 40 dB, SSIM ≥ 0.98, `T_total` ≤ 1600 ms, 0% *silent corruption* |

Skenario serangan yang dijalankan di `run_benchmark` dan `export_step_by_step_report`:
- `NONE` (`S0_NO_ATTACK`) — tanpa serangan (*lossless*).
- `S1_JPEG_90` — kompresi JPEG Q=90.
- `S2_JPEG_75` — kompresi JPEG Q=75.
- `S3_JPEG_50` — kompresi JPEG Q=50.
- `S4_JPEG_30` — kompresi JPEG Q=30.
- `S5_GAUSSIAN_NOISE` — *Additive Gaussian Noise* (`sigma = 0.01`).
- `S6_CROP_10` — *border zero-masking cropping* 10% tepi.
- `S7A_BITFLIP_5` — *random bit-flipping* 5% pra-RS (uji deteksi kegagalan `RS > t`).
- `S7B_TAMPER_1BIT` — manipulasi 1 bit *ciphertext* pasca-RS (uji penolakan tag GCM).

---

## Output yang Dihasilkan

- **Dari `run_benchmark`:** `raw_trials.csv`, `security_checks.csv`, `run_metadata.json`.
- **Dari `generate_reports`:**
  - `tables/table1_imperceptibility_overhead.{csv,md}` — PSNR, SSIM, `T_embed`, `T_recover`, `T_total`.
  - `tables/table2_robustness_summary.{csv,md}` — `R_succ`, *Raw BER*, *Raw SER*, *Post-RS BER*, *Detected Fail*, *Tamper Reject*, *Silent Corrupt*.
  - `tables/table3_security_functional.{csv,md}` — hasil uji *Expired Token*, *Anti-Replay*, dan *Cross-Account*.
  - `tables/table4_bonneau_mapping.md` — ringkasan pemetaan kriteria pemulihan kredensial terhadap *baseline*.
  - `figures/fig1_recovery_success_rate.png` s.d. `fig5_computational_overhead.png` (300 DPI).
- **Dari `analyze_strata_and_ablation`:**
  - `tables/table5_stratum_texture_analysis.{csv,md}` dan `table5b_stratum_all_profiles.{csv,md}`.
  - `tables/table6_ablation_delta_comparison.{csv,md}` (jika `--ablation-dir` diberikan).
  - `figures/fig6_stratum_texture_analysis.png` dan `fig7_ablation_delta_comparison.png` (300 DPI).
- **Dari `export_visual_comparison`:** satu berkas PNG 300 DPI (`fig8_visual_*.png`).
- **Dari `export_step_by_step_report`:** satu berkas HTML mandiri *offline* (`report_*.html`) siap dibuka atau dicetak dari browser.

---

## Catatan `.gitignore`

Pastikan direktori sementara dan data besar tidak ikut masuk ke repositori Git:

```text
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
data/
experiments/results/
```

*(Opsional: tambahkan `!data/*_manifest.csv` di baris paling bawah bila ingin melacak berkas manifes CSV di Git tanpa menyertakan file citra.)*
