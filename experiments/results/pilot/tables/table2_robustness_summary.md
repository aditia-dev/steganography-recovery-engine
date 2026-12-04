# Tabel 2: Ringkasan Ketahanan Pemulihan Kredensial (S0–S7b)

| Skenario        | Skema / Profil             | R_succ (%) | Raw BER | Raw SER | Post-RS BER | Detected Fail (%) | Tamper Reject (%) | Silent Corrupt (%) |
| --------------- | -------------------------- | ---------- | ------- | ------- | ----------- | ----------------- | ----------------- | ------------------ |
| S0: Lossless    | Baseline 1-LSB             | 100.0      | 0.0     | 0.0     | 0.00000     | 0.0               | 0.0               | 0.0                |
| S0: Lossless    | Proposed RS-LIGHT (2t=32)  | 100.0      | 3e-05   | 0.00023 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S0: Lossless    | Proposed RS-MEDIUM (2t=64) | 100.0      | 0.00017 | 0.00117 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S0: Lossless    | Proposed RS-HIGH (2t=128)  | 100.0      | 0.00014 | 0.00073 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S1: JPEG Q90    | Baseline 1-LSB             | 0.0        | 0.49334 | 0.99697 | 0.49334     | 0.0               | 0.0               | 100.0              |
| S1: JPEG Q90    | Proposed RS-LIGHT (2t=32)  | 100.0      | 0.00031 | 0.00206 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S1: JPEG Q90    | Proposed RS-MEDIUM (2t=64) | 100.0      | 0.00054 | 0.00292 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S1: JPEG Q90    | Proposed RS-HIGH (2t=128)  | 100.0      | 0.00043 | 0.00244 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S2: JPEG Q75    | Baseline 1-LSB             | 0.0        | 0.50158 | 0.99596 | 0.50158     | 0.0               | 0.0               | 100.0              |
| S2: JPEG Q75    | Proposed RS-LIGHT (2t=32)  | 100.0      | 0.00132 | 0.00893 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S2: JPEG Q75    | Proposed RS-MEDIUM (2t=64) | 100.0      | 0.00146 | 0.00896 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S2: JPEG Q75    | Proposed RS-HIGH (2t=128)  | 100.0      | 0.00122 | 0.00841 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S3: JPEG Q50    | Baseline 1-LSB             | 0.0        | 0.46944 | 0.99848 | 0.46944     | 0.0               | 0.0               | 100.0              |
| S3: JPEG Q50    | Proposed RS-LIGHT (2t=32)  | 0.0        | 0.02928 | 0.20879 | -           | 100.0             | 0.0               | 0.0                |
| S3: JPEG Q50    | Proposed RS-MEDIUM (2t=64) | 0.0        | 0.02969 | 0.21009 | -           | 100.0             | 0.0               | 0.0                |
| S3: JPEG Q50    | Proposed RS-HIGH (2t=128)  | 75.0       | 0.02813 | 0.19993 | 0.00000     | 25.0              | 0.0               | 0.0                |
| S4: JPEG Q30    | Baseline 1-LSB             | 0.0        | 0.4953  | 0.99823 | 0.49530     | 0.0               | 0.0               | 100.0              |
| S4: JPEG Q30    | Proposed RS-LIGHT (2t=32)  | 0.0        | 0.14643 | 0.71451 | -           | 100.0             | 0.0               | 0.0                |
| S4: JPEG Q30    | Proposed RS-MEDIUM (2t=64) | 0.0        | 0.14345 | 0.70366 | -           | 100.0             | 0.0               | 0.0                |
| S4: JPEG Q30    | Proposed RS-HIGH (2t=128)  | 0.0        | 0.14292 | 0.70188 | -           | 100.0             | 0.0               | 0.0                |
| S5: Noise       | Baseline 1-LSB             | 0.0        | 0.50136 | 0.9952  | 0.50136     | 0.0               | 0.0               | 100.0              |
| S5: Noise       | Proposed RS-LIGHT (2t=32)  | 100.0      | 0.0004  | 0.00275 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S5: Noise       | Proposed RS-MEDIUM (2t=64) | 100.0      | 0.00073 | 0.00409 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S5: Noise       | Proposed RS-HIGH (2t=128)  | 100.0      | 0.00065 | 0.00439 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S6: Crop 10%    | Baseline 1-LSB             | 0.0        | 0.39097 | 1.0     | 0.39097     | 0.0               | 0.0               | 100.0              |
| S6: Crop 10%    | Proposed RS-LIGHT (2t=32)  | 33.33      | 0.04481 | 0.1131  | 0.00000     | 66.67             | 0.0               | 0.0                |
| S6: Crop 10%    | Proposed RS-MEDIUM (2t=64) | 75.0       | 0.04142 | 0.10826 | 0.00000     | 25.0              | 0.0               | 0.0                |
| S6: Crop 10%    | Proposed RS-HIGH (2t=128)  | 100.0      | 0.04351 | 0.11148 | 0.00000     | 0.0               | 0.0               | 0.0                |
| S7a: BitFlip 5% | Baseline 1-LSB             | 0.0        | 0.05    | 0.33434 | 0.05000     | 0.0               | 0.0               | 100.0              |
| S7a: BitFlip 5% | Proposed RS-LIGHT (2t=32)  | 0.0        | 0.05017 | 0.33997 | -           | 100.0             | 0.0               | 0.0                |
| S7a: BitFlip 5% | Proposed RS-MEDIUM (2t=64) | 0.0        | 0.05011 | 0.34112 | -           | 100.0             | 0.0               | 0.0                |
| S7a: BitFlip 5% | Proposed RS-HIGH (2t=128)  | 0.0        | 0.05021 | 0.33784 | -           | 100.0             | 0.0               | 0.0                |
| S7b: Tamper 1b  | Baseline 1-LSB             | 0.0        | 0.00038 | 0.00303 | 0.00038     | 0.0               | 0.0               | 100.0              |
| S7b: Tamper 1b  | Proposed RS-LIGHT (2t=32)  | 0.0        | 3e-05   | 0.00023 | 0.00042     | 0.0               | 100.0             | 0.0                |
| S7b: Tamper 1b  | Proposed RS-MEDIUM (2t=64) | 0.0        | 0.00017 | 0.00117 | 0.00042     | 0.0               | 100.0             | 0.0                |
| S7b: Tamper 1b  | Proposed RS-HIGH (2t=128)  | 0.0        | 0.00014 | 0.00073 | 0.00042     | 0.0               | 100.0             | 0.0                |
