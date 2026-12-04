# Tabel 1: Imperseptibilitas Visual dan Computational Overhead

| Skema / Profil             | Mean PSNR (dB) | Std PSNR (dB) | Min PSNR (dB) | Mean SSIM | Min SSIM | Mean T_embed (ms) | Mean T_recover (ms) | Mean T_total (ms) |
| -------------------------- | -------------- | ------------- | ------------- | --------- | -------- | ----------------- | ------------------- | ----------------- |
| Baseline 1-LSB             | 71.1           | 0.08          | 70.92         | 1.0       | 1.0      | 0.09              | 0.02                | 0.11              |
| Proposed RS-LIGHT (2t=32)  | 43.99          | 0.39          | 42.89         | 0.9897    | 0.9639   | 61.46             | 15.45               | 76.9              |
| Proposed RS-MEDIUM (2t=64) | 43.34          | 0.37          | 42.25         | 0.9882    | 0.9605   | 55.78             | 21.89               | 77.68             |
| Proposed RS-HIGH (2t=128)  | 41.31          | 0.35          | 40.31         | 0.9816    | 0.9404   | 55.88             | 38.0                | 93.88             |
