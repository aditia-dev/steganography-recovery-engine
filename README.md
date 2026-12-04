# Steganography Recovery Engine

**Rekayasa Mekanisme Pemulihan Kredensial Passwordless Tahan Kompresi Berbasis Steganografi Hibrida Adaptif DWT-DCT dan Kode Reed-Solomon**

Repositori ini berisi implementasi mesin inti protokol (*protocol security engine*), simulator serangan, pembanding *baseline* (Sesame Auth 1-LSB), serta *pipeline* evaluasi eksperimental untuk penelitian Tesis Program Studi Magister Teknik Informatika (S-2), Universitas Pamulang.

- **Peneliti:** Aditia (241012000166)
- **Tahun:** 2026

---

## Ringkasan Arsitektur

Mekanisme pemulihan akun dirancang untuk mengatasi kerapuhan skema pemulihan berbasis steganografi LSB statis terhadap kompresi *lossy* (JPEG), derau saluran, pemotongan citra (*cropping*), manipulasi bit (*tampering*), dan *replay attack*. Sistem mengintegrasikan empat modul terpisah:

1. **Modul 1 — Pembentukan & Validasi Token (`src/token_builder.py`)**
   Menyusun *Structured Recovery Token* dalam format JSON kanonikal ($\pm 272$ byte) memuat `version`, `account_pubkey_id` (SHA-256 *fingerprint* RSA-2048), `bio_id_hash` (SHA-256 dari simulasi UUID *Typing ID*), `timestamp`, `nonce` (128-bit CSPRNG), dan `expiry_time`, dilengkapi validasi jendela temporal serta penyimpanan riwayat *nonce* (*anti-replay*).
2. **Modul 2 — Kriptografi AEAD & Koreksi Galat (`src/crypto_ecc.py`)**
   Mengamankan token dengan primitif AEAD tunggal **AES-256-GCM** (kunci 256-bit, IV acak 96-bit, *authentication tag* 128-bit, serta pengikat konteks `AAD = "{user_id}|v{version}"`), diikuti *balanced chunking* dan pengkodean **Reed-Solomon** pada $GF(2^8)$ dengan tiga profil paritas: `LIGHT` ($2t=32$), `MEDIUM` ($2t=64$), dan `HIGH` ($2t=128$).
3. **Modul 3 — Steganografi Hibrida Adaptif DWT-DCT (`src/stego_dwtdct.py`)**
   Menerapkan dekomposisi 2-level 2D-DWT (`db4`, `mode="periodization"`) pada sub-band frekuensi menengah `LH` dan `HL`, 2D-DCT ortonormal blok $2\times 2$ (sejajar 1-ke-1 dengan grid blok JPEG $8\times 8$), seleksi adaptif top 20% wilayah bertekstur tertinggi berbasis varians lokal $3\times 3$ (819 wilayah = 1.638 blok DCT, kapasitas efektif 819 byte), *byte-level interleaving* berbasis `stego-key`, serta penyisipan/ekstraksi **Scalar QIM** ($\Delta = 51{,}0$).
4. **Modul 4 — Orkestrator Pemulihan & Verifikasi (`src/recovery_engine.py`)**
   Menghubungkan seluruh siklus `enroll()` dan `recover()`, mengukur *computational overhead* ($T_{embed}$ dan $T_{recover}$), serta mengklasifikasikan status keputusan secara tegas (`SUCCESS`, `DETECTED_FAILURE`, `REJECTED_TAMPERING`, `REJECTED_REPLAY`, `REJECTED_EXPIRED`) dengan jaminan 0% *silent corruption*.

---

## Struktur Direktori

```text
steganography-recovery-engine/
├── src/
│   ├── config.py                    # Pusat parameter immutable (token, AEAD, RS, DWT-DCT, uji)
│   ├── token_builder.py             # Modul 1: Structured Recovery Token JSON & Anti-Replay
│   ├── crypto_ecc.py                # Modul 2: AES-256-GCM (AAD) + Reed-Solomon Balanced Chunking
│   ├── stego_dwtdct.py              # Modul 3: 2-Level DWT-DCT Adaptif + Byte Interleaving + QIM
│   ├── recovery_engine.py           # Modul 4: Orkestrator End-to-End & pencatat overhead waktu
│   ├── attacks.py                   # Simulator serangan S0–S7b (JPEG, Noise, Crop, Bit-Flip, Tamper)
│   ├── metrics.py                   # Kalkulator MSE, PSNR, SSIM, Raw/Post-RS BER, SER, R_succ
│   ├── baseline_lsb.py              # Implementasi pembanding Sesame Auth (1-LSB statis)
│   └── dataset_loader.py            # Pemindai & stratified random sampler BOSSbase 1.01
├── experiments/
│   ├── tune_qim_delta.py            # Grid search parameter langkah kuantisasi QIM (delta)
│   ├── diagnose_qim_coefficients.py # Diagnostik distribusi galat per posisi koefisien DCT
│   ├── compare_wavelets_qim.py      # Komparasi mother wavelet (haar, db2, db4, sym4, bior)
│   ├── run_benchmark.py             # Runner eksperimen batch paralel (pilot / dir / manifest)
│   └── generate_reports.py          # Generator 4 tabel (CSV/MD) & 5 grafik 300 DPI untuk Bab IV
├── tests/                           # 48 unit & integration test otomatis (pytest)
├── data/                            # Folder lokal dataset BOSSbase 1.01 & file manifes CSV
├── requirements.txt
└── README.md
```
---

## Parameter Utama & Target Evaluasi

| Parameter / Metrik | Nilai Terkonfigurasi / Target |
| --- | --- |
| Format Citra Pembawa | $512\times 512$ piksel, 8-bit *grayscale* *lossless* (PGM/PNG) |
| Transformasi DWT-DCT | 2-Level `db4` (`LH2`, `HL2`) + $2\times 2$ Orthonormal DCT |
| Seleksi Adaptif & Kapasitas | Top 20% varians lokal $3\times 3$ (819 slot byte / 6.552 bit) |
| Modulasi Penyisipan | Scalar QIM ($\Delta = 51{,}0$) + *Byte-Level Interleaving* |
| Profil Reed-Solomon ($GF(2^8)$) | `LIGHT` ($2t=32, t=16$), `MEDIUM` ($2t=64, t=32$), `HIGH` ($2t=128, t=64$) |
| Kriptografi AEAD | AES-256-GCM (Key 256-bit, IV 96-bit, Tag 128-bit, AAD terikat akun) |
| Target Imperseptibilitas | $\text{PSNR} \ge 40\text{ dB}$ dan $\text{SSIM} \ge 0{,}98$ |
| Target Keandalan & Keamanan | $\text{BER}_{\text{post-RS}} = 0$ ($e \le t$), 0% *silent corruption*, 100% blokir *tampering* & *replay* |
| Target Efisiensi Komputasi | $\overline{T}_{total} = \overline{T}_{embed} + \overline{T}_{recover} \le 1600\text{ ms}$ |

---

## Instalasi Lingkungan

Memerlukan **Python 3.10+** (teruji pada Linux Ubuntu dengan Python 3.12–3.13).

### Menggunakan `uv` (Direkomendasikan)

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

```

### Menggunakan `venv` dan `pip` Standar

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

```

---

## Verifikasi & Pengujian Otomatis

Jalankan seluruh 48 *unit test* dan *integration test* untuk memastikan semua modul berfungsi normal:

```bash
pytest -v

```

---

## Panduan Menjalankan Eksperimen

### 1. *Dry-Run* Cepat (12 Citra Pilot `scikit-image`)

Dapat dijalankan kapan saja tanpa dataset BOSSbase 1.01:

```bash
python -m experiments.run_benchmark \
    --mode pilot \
    --output-dir experiments/results/pilot

python -m experiments.generate_reports \
    --input-dir experiments/results/pilot

```

### 2. Eksperimen Penuh Dataset BOSSbase 1.01 (500 Citra Terstratifikasi)

Ekstrak arsip citra BOSSbase 1.01 (format `.pgm`/`.png` $512\times 512$ 8-bit *grayscale*) ke folder `data/bossbase/`, lalu jalankan tiga perintah berikut secara berurutan:

```bash
# Tahap A: Pindai populasi & buat manifes 500 sampel acak terstratifikasi (5 strata tekstur)
python -m src.dataset_loader \
    --data-dir data/bossbase \
    --sample-size 500 \
    --strata 5 \
    --seed 42 \
    --output-manifest data/bossbase_500_manifest.csv

# Tahap B: Jalankan benchmark paralel penuh (S0-S7b + uji keamanan fungsional)
python -m experiments.run_benchmark \
    --mode manifest \
    --manifest data/bossbase_500_manifest.csv \
    --data-dir data/bossbase \
    --output-dir experiments/results/bossbase_500

# Tahap C: Hasilkan seluruh tabel & grafik 300 DPI untuk Bab IV
python -m experiments.generate_reports \
    --input-dir experiments/results/bossbase_500

```

> **Override Parameter Cepat:** Untuk menguji ulang variasi parameter (misalnya membandingkan $\Delta = 51{,}0$ vs $\Delta = 54{,}0$ atau *wavelet* lain) tanpa mengedit `src/config.py`, gunakan argumen `--wavelet` dan `--delta` pada `experiments.run_benchmark`.

### 3. Skrip Diagnostik & *Tuning* Parameter

```bash
python -m experiments.tune_qim_delta
python -m experiments.diagnose_qim_coefficients
python -m experiments.compare_wavelets_qim

```

---

## Luaran Laporan & Grafik Bab IV

Setiap eksekusi `experiments.generate_reports` menghasilkan struktur luaran berikut di dalam direktori hasil:

* **`tables/table1_imperceptibility_overhead.{csv,md}`** — Statistik PSNR, SSIM, $T_{embed}$, $T_{recover}$, dan $T_{total}$.
* **`tables/table2_robustness_summary.{csv,md}`** — Ringkasan $R_{succ}$, *Raw BER*, *Raw SER*, *Post-RS BER*, *Detected Failure*, *Tamper Reject*, dan *Silent Corruption* untuk S0–S7b.
* **`tables/table3_security_functional.{csv,md}`** — Hasil validasi *Expired Token*, *Anti-Replay*, dan *Cross-Account Substitution*.
* **`tables/table4_bonneau_mapping.md`** — Pemetaan empiris terhadap kerangka kerja Bonneau et al. (2012) dan Keil & Zugenmaier (2024).
* **`figures/fig1_recovery_success_rate.png`** — Perbandingan $R_{succ}$ lintas skenario S0–S6 (300 DPI).
* **`figures/fig2_ber_comparison.png`** — Perbandingan *Raw BER* vs *Post-RS BER* (300 DPI).
* **`figures/fig3_imperceptibility_tradeoff.png`** — *Boxplot* distribusi PSNR dan SSIM antar profil RS (300 DPI).
* **`figures/fig4_security_outcomes_s7.png`** — Proporsi klasifikasi keputusan pada serangan S7a & S7b (300 DPI).
* **`figures/fig5_computational_overhead.png`** — Perbandingan *overhead* komputasi rata-rata terhadap batas acuan $1600\text{ ms}$ (300 DPI).


---

### Catatan Tambahan untuk `.gitignore`

Pastikan berkas `.gitignore` di *root* proyek Anda minimal memuat baris berikut agar dataset BOSSbase, hasil eksperimen mentah, dan *cache* Python tidak ikut masuk ke *commit* Git:

```text
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
data/
experiments/results/

```

*(Jika Anda ingin menyimpan berkas `data/bossbase_500_manifest.csv` ke Git sebagai catatan sampel tesis tanpa mengikutsertakan file citranya, cukup tambahkan pengecualian `!data/*_manifest.csv` di baris paling bawah `.gitignore`.)*
