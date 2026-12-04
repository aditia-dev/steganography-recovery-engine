# Tabel 3: Validasi Keamanan Fungsional (Anti-Replay, Temporal, AAD)

| Skema           | Uji Keamanan Fungsional     | Jumlah Sampel | Berhasil Diblokir (%) | Lulus Uji (%) |
| --------------- | --------------------------- | ------------- | --------------------- | ------------- |
| Baseline 1-LSB  | ANTI_REPLAY_DUPLICATE_NONCE | 12            | 0.0                   | 0.0           |
| Proposed (HIGH) | ANTI_REPLAY_DUPLICATE_NONCE | 12            | 100.0                 | 100.0         |
| Proposed (HIGH) | CROSS_ACCOUNT_SUBSTITUTION  | 12            | 100.0                 | 100.0         |
| Proposed (HIGH) | EXPIRED_TOKEN_REJECTION     | 12            | 100.0                 | 100.0         |
