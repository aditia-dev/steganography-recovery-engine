# Tabel 4: Pemetaan Empiris Kerangka Bonneau et al. (2012) & Keil–Zugenmaier (2024)

- Dataset: `pilot_skimage_12` (N = 12 citra)
- Parameter Stego: `db4` level 2, $\Delta$ = 51.0

| Kriteria Evaluasi                                                   | Sesame Auth (Baseline 1-LSB)                   | Skema Usulan (RS-HIGH)                            |
| ------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------- |
| Easy-Recovery-from-Loss (Saluran Lossless)                          | Terpenuhi (R_succ=100.0%)                      | Terpenuhi (R_succ=100.0%)                         |
| Ketersediaan Pasca Kompresi Cloud/Sosmed (Q90 / Q75 / Q50)          | Gagal Total (0.0% / 0.0% / 0.0%)               | Tangguh (100.0% / 100.0% / 75.0%)                 |
| Ketahanan Derau & Cropping 10% (S5 / S6)                            | Gagal (0.0% / 0.0%)                            | Tangguh (100.0% / 100.0%)                         |
| Integritas & Anti-Tampering (S7b & Silent Corruption)               | Rentan (Silent Corrupt Q90=100.0%, S7b=100.0%) | Terjamin (Tolak S7b=100.0%, Silent Corrupt=0.0%)  |
| Anti-Replay & Batas Temporal (Keil & Zugenmaier)                    | Rentan (Blokir Replay=0.0%)                    | Terjamin (Blokir Replay=100.0%)                   |
| Imperseptibilitas & Efisiensi (PSNR>=40 dB, SSIM>=0.98, T<=1600 ms) | PSNR tinggi, tetapi tanpa proteksi kanal       | Terpenuhi (PSNR=41.31 dB, SSIM=0.9816, T=93.9 ms) |
