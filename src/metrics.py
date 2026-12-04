"""Kalkulasi metrik kualitas citra, keandalan transmisi, dan efisiensi komputasi.

Mengimplementasikan formulasi matematis MSE, PSNR, SSIM, Bit Error Rate (BER),
Symbol Error Rate (SER), Extraction Success Rate (R_succ), dan rata-rata waktu
komputasi (T_total) sesuai Subbab 2.2.5 dan 3.3.2 proposal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


def compute_mse(
    original: NDArray[np.uint8],
    stego: NDArray[np.uint8],
) -> float:
    """Menghitung Mean Squared Error (MSE) dalam presisi float64."""
    if original.shape != stego.shape:
        raise ValueError(f"Dimensi citra tidak cocok: {original.shape} vs {stego.shape}.")
    diff = original.astype(np.float64) - stego.astype(np.float64)
    return float(np.mean(diff * diff))


def compute_psnr(
    original: NDArray[np.uint8],
    stego: NDArray[np.uint8],
    *,
    max_pixel: float = 255.0,
) -> float:
    """Menghitung Peak Signal-to-Noise Ratio (dB); bernilai inf jika citra identik."""
    mse = compute_mse(original, stego)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((max_pixel * max_pixel) / mse))


def compute_ssim(
    original: NDArray[np.uint8],
    stego: NDArray[np.uint8],
    *,
    data_range: int = 255,
) -> float:
    """Menghitung Structural Similarity Index Measure (SSIM) terstandar."""
    if original.shape != stego.shape:
        raise ValueError(f"Dimensi citra tidak cocok: {original.shape} vs {stego.shape}.")
    return float(structural_similarity(original, stego, data_range=data_range))


def compute_ber(expected_bytes: bytes, actual_bytes: bytes) -> float:
    """Menghitung proporsi bit rusak: sum(|b_i - b_hat_i|) / N_b."""
    if len(expected_bytes) == 0:
        raise ValueError("expected_bytes tidak boleh kosong.")
    if len(expected_bytes) != len(actual_bytes):
        raise ValueError(
            f"Panjang byte tidak sama untuk kalkulasi BER: "
            f"{len(expected_bytes)} vs {len(actual_bytes)}."
        )
    a = np.frombuffer(expected_bytes, dtype=np.uint8)
    b = np.frombuffer(actual_bytes, dtype=np.uint8)
    diff_bits = int(np.unpackbits(np.bitwise_xor(a, b)).sum())
    return diff_bits / (len(expected_bytes) * 8)


def compute_ser(expected_bytes: bytes, actual_bytes: bytes) -> float:
    """Menghitung proporsi simbol byte (GF(2^8)) yang rusak sebelum koreksi RS."""
    if len(expected_bytes) == 0:
        raise ValueError("expected_bytes tidak boleh kosong.")
    if len(expected_bytes) != len(actual_bytes):
        raise ValueError(
            f"Panjang byte tidak sama untuk kalkulasi SER: "
            f"{len(expected_bytes)} vs {len(actual_bytes)}."
        )
    a = np.frombuffer(expected_bytes, dtype=np.uint8)
    b = np.frombuffer(actual_bytes, dtype=np.uint8)
    diff_symbols = int(np.count_nonzero(a != b))
    return diff_symbols / len(expected_bytes)


def compute_recovery_success_rate(num_success: int, num_total: int) -> float:
    """Menghitung R_succ = (N_sukses / N_total) * 100%."""
    if num_total <= 0:
        raise ValueError("num_total harus bernilai positif.")
    if not (0 <= num_success <= num_total):
        raise ValueError(f"num_success ({num_success}) harus di antara 0 dan {num_total}.")
    return (num_success / num_total) * 100.0


@dataclass(frozen=True)
class TrialRecord:
    """Catatan metrik satu kali eksekusi uji coba (1 citra x 1 skenario x 1 profil)."""

    image_id: str
    scheme: str
    rs_profile: str
    scenario: str
    psnr_db: float
    ssim: float
    raw_ber: float
    raw_ser: float
    post_rs_ber: float|None  # None apabila RS gagal (detected failure)
    status: str
    success: bool
    silent_corruption: bool
    embed_time_ms: float
    recover_time_ms: float

    @property
    def total_time_ms(self) -> float:
        return self.embed_time_ms + self.recover_time_ms


def summarize_trials(records: Sequence[TrialRecord]) -> dict[str, float]:
    """Menghitung agregasi statistik (mean PSNR/SSIM/BER/SER, R_succ, waktu rata-rata)."""
    if not records:
        raise ValueError("Daftar records tidak boleh kosong.")

    n_total = len(records)
    n_success = sum(1 for r in records if r.success)
    n_silent = sum(1 for r in records if r.silent_corruption)

    psnr_finite = [r.psnr_db for r in records if math.isfinite(r.psnr_db)]
    post_rs_vals = [r.post_rs_ber for r in records if r.post_rs_ber is not None]

    return {
        "n_total": float(n_total),
        "n_success": float(n_success),
        "r_succ_pct": compute_recovery_success_rate(n_success, n_total),
        "silent_corruption_pct": compute_recovery_success_rate(n_silent, n_total),
        "mean_psnr_db": float(np.mean(psnr_finite)) if psnr_finite else float("inf"),
        "mean_ssim": float(np.mean([r.ssim for r in records])),
        "mean_raw_ber": float(np.mean([r.raw_ber for r in records])),
        "mean_raw_ser": float(np.mean([r.raw_ser for r in records])),
        "mean_post_rs_ber": float(np.mean(post_rs_vals)) if post_rs_vals else float("nan"),
        "mean_embed_ms": float(np.mean([r.embed_time_ms for r in records])),
        "mean_recover_ms": float(np.mean([r.recover_time_ms for r in records])),
        "mean_total_ms": float(np.mean([r.total_time_ms for r in records])),
    }
