"""Simulator skenario serangan dan manipulasi citra uji (S1-S7).

Menyediakan fungsi perturbasi citra dan bitstream yang deterministik
(berbasis seed) untuk mengevaluasi ketahanan kompresi, derau, cropping,
serta deteksi tampering pada mesin pemulihan akun.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.config import DEFAULT_CONFIG, AttackConfig

ByteHook = Callable[[bytes], bytes]


class AttackScenario(str, Enum):
    """Daftar kode skenario uji sesuai Matriks Tabel 3.3 proposal."""

    NONE = "S0_NO_ATTACK"
    S1_JPEG_90 = "S1_JPEG_Q90"
    S2_JPEG_75 = "S2_JPEG_Q75"
    S3_JPEG_50 = "S3_JPEG_Q50"
    S4_JPEG_30 = "S4_JPEG_Q30"
    S5_GAUSSIAN_NOISE = "S5_GAUSSIAN_NOISE"
    S6_CROP_10 = "S6_CROP_10PCT"
    S7A_BITFLIP_5 = "S7A_BITFLIP_5PCT"
    S7B_TAMPER_1BIT = "S7B_TAMPER_1BIT"


@dataclass(frozen=True)
class PreparedAttack:
    """Hasil persiapan skenario serangan yang siap diumpankan ke engine.recover()."""

    scenario: AttackScenario
    attacked_image: NDArray[np.uint8]
    pre_rs_hook: ByteHook|None = None
    post_rs_hook: ByteHook|None = None


# ---------------------------------------------------------------------------
# Primitif Serangan Citra (S1-S6) & Kanal Bitstream (S7a-S7b)
# ---------------------------------------------------------------------------

def _validate_grayscale_u8(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Citra masukan serangan harus berupa 2D numpy.ndarray bertipe uint8.")
    return image


def apply_jpeg_compression(image: NDArray[np.uint8], quality: int) -> NDArray[np.uint8]:
    """S1-S4: Kompresi lossy JPEG in-memory dengan faktor kualitas Q (1..100)."""
    img = _validate_grayscale_u8(image)
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality harus berada pada rentang 1..100, diterima {quality}.")

    buf = BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"), dtype=np.uint8)


def apply_gaussian_noise(
    image: NDArray[np.uint8],
    sigma: float = DEFAULT_CONFIG.attacks.gaussian_noise_sigma,
    *,
    seed: int|None = None,
) -> NDArray[np.uint8]:
    """S5: Penambahan Additive Gaussian Noise dengan standar deviasi sigma pada skala [0, 1]."""
    img = _validate_grayscale_u8(image)
    if sigma < 0.0:
        raise ValueError("sigma Gaussian noise tidak boleh negatif.")
    if sigma == 0.0:
        return img.copy()

    rng = np.random.default_rng(seed)
    normalized = img.astype(np.float64) / 255.0
    noisy = normalized + rng.normal(loc=0.0, scale=sigma, size=img.shape)
    clipped = np.clip(noisy, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8)


def apply_border_crop(
    image: NDArray[np.uint8],
    crop_ratio: float = DEFAULT_CONFIG.attacks.crop_border_ratio,
) -> NDArray[np.uint8]:
    """S6: Border zero-masking sebesar crop_ratio dari total luas citra (grid tetap terjaga)."""
    img = _validate_grayscale_u8(image)
    if not (0.0 < crop_ratio < 1.0):
        raise ValueError("crop_ratio harus berada pada rentang (0.0, 1.0).")

    h, w = img.shape
    keep_scale = float(np.sqrt(1.0 - crop_ratio))
    margin_h = max(1, round((h * (1.0 - keep_scale)) / 2.0))
    margin_w = max(1, round((w * (1.0 - keep_scale)) / 2.0))

    cropped = img.copy()
    cropped[:margin_h, :] = 0
    cropped[h - margin_h :, :] = 0
    cropped[:, :margin_w] = 0
    cropped[:, w - margin_w :] = 0
    return cropped


def apply_random_bit_flip(
    data: bytes,
    flip_ratio: float = DEFAULT_CONFIG.attacks.bit_flip_ratio,
    *,
    seed: int|None = None,
) -> bytes:
    """S7a: Membalikkan bit secara acak tanpa pengembalian pada bitstream pra-RS."""
    if not data:
        raise ValueError("data bitstream tidak boleh kosong.")
    if not (0.0 < flip_ratio < 1.0):
        raise ValueError("flip_ratio harus berada pada rentang (0.0, 1.0).")

    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").copy()
    rng = np.random.default_rng(seed)
    flip_count = max(1, round(len(bits) * flip_ratio))
    flip_indices = rng.choice(len(bits), size=flip_count, replace=False)
    bits[flip_indices] ^= 1
    return np.packbits(bits, bitorder="big").tobytes()


def apply_ciphertext_tamper(
    encrypted_blob: bytes,
    num_bits: int = DEFAULT_CONFIG.attacks.tamper_flip_bits,
    *,
    seed: int|None = None,
) -> bytes:
    """S7b: Manipulasi aktif num_bits pada IV/ciphertext/tag pasca-RS untuk uji tag GCM."""
    if not encrypted_blob:
        raise ValueError("encrypted_blob tidak boleh kosong.")
    total_bits = len(encrypted_blob) * 8
    if not (1 <= num_bits <= total_bits):
        raise ValueError(f"num_bits harus berada pada rentang 1..{total_bits}.")

    bits = np.unpackbits(np.frombuffer(encrypted_blob, dtype=np.uint8), bitorder="big").copy()
    if seed is None and num_bits == 1:
        # Deterministik di tengah payload jika seed tidak disuplai
        bits[total_bits // 2] ^= 1
    else:
        rng = np.random.default_rng(seed)
        indices = rng.choice(total_bits, size=num_bits, replace=False)
        bits[indices] ^= 1
    return np.packbits(bits, bitorder="big").tobytes()


# ---------------------------------------------------------------------------
# Orkestrator Skenario Serangan Terpadu
# ---------------------------------------------------------------------------

ALL_ROBUSTNESS_SCENARIOS: tuple[AttackScenario, ...] = (
    AttackScenario.NONE,
    AttackScenario.S1_JPEG_90,
    AttackScenario.S2_JPEG_75,
    AttackScenario.S3_JPEG_50,
    AttackScenario.S4_JPEG_30,
    AttackScenario.S5_GAUSSIAN_NOISE,
    AttackScenario.S6_CROP_10,
    AttackScenario.S7A_BITFLIP_5,
    AttackScenario.S7B_TAMPER_1BIT,
)


def prepare_attack(
    stego_image: NDArray[np.uint8],
    scenario: AttackScenario,
    *,
    config: AttackConfig = DEFAULT_CONFIG.attacks,
    seed: int|None = None,
) -> PreparedAttack:
    """Menyiapkan citra hasil perturbasi beserta hook kanal untuk skenario tertentu."""
    img = _validate_grayscale_u8(stego_image)

    if scenario == AttackScenario.NONE:
        return PreparedAttack(scenario=scenario, attacked_image=img.copy())
    if scenario == AttackScenario.S1_JPEG_90:
        return PreparedAttack(scenario=scenario, attacked_image=apply_jpeg_compression(img, 90))
    if scenario == AttackScenario.S2_JPEG_75:
        return PreparedAttack(scenario=scenario, attacked_image=apply_jpeg_compression(img, 75))
    if scenario == AttackScenario.S3_JPEG_50:
        return PreparedAttack(scenario=scenario, attacked_image=apply_jpeg_compression(img, 50))
    if scenario == AttackScenario.S4_JPEG_30:
        return PreparedAttack(scenario=scenario, attacked_image=apply_jpeg_compression(img, 30))
    if scenario == AttackScenario.S5_GAUSSIAN_NOISE:
        return PreparedAttack(
            scenario=scenario,
            attacked_image=apply_gaussian_noise(img, sigma=config.gaussian_noise_sigma, seed=seed),
        )
    if scenario == AttackScenario.S6_CROP_10:
        return PreparedAttack(
            scenario=scenario,
            attacked_image=apply_border_crop(img, crop_ratio=config.crop_border_ratio),
        )
    if scenario == AttackScenario.S7A_BITFLIP_5:
        return PreparedAttack(
            scenario=scenario,
            attacked_image=img.copy(),
            pre_rs_hook=lambda b: apply_random_bit_flip(b, flip_ratio=config.bit_flip_ratio, seed=seed),
        )
    if scenario == AttackScenario.S7B_TAMPER_1BIT:
        return PreparedAttack(
            scenario=scenario,
            attacked_image=img.copy(),
            post_rs_hook=lambda b: apply_ciphertext_tamper(b, num_bits=config.tamper_flip_bits, seed=seed),
        )

    raise ValueError(f"Skenario serangan tidak dikenal: {scenario}")

"""
== Engineering Remarks ==
1. Mengapa compute_ser() ditambahkan selain compute_ber()?:
    Reed-Solomon beroperasi pada simbol 8-bit ($GF(2^8)$), bukan bit individual. Dua skenario dengan raw BER sama-sama 4% bisa menghasilkan nasib berbeda total: jika kesalahan terkumpul dalam satu byte (misalnya akibat cropping), SER-nya rendah ($\approx 10%$) dan mudah pulih; jika tersebar acak per bit (seperti S7a bit-flipping 5%), SER-nya melonjak ke $\approx 33{,}7%$ dan melampaui kapasitas $t$. Menyertakan SER di metrics.py akan membuat analisis Bab IV Anda jauh lebih tajam saat menjelaskan batas kegagalan RS.
2. Keadilan pembanding SesameBaselineEngine:
    Pada implementasi baseline LSB statis, panjang payload disimpan di sisi server (tidak menanamkan header panjang di citra yang bisa memicu crash prematur), sehingga kita mendapatkan perbandingan metrik raw_ber, psnr_db, silent_corruption, dan waktu komputasi yang benar-benar adil terhadap skema usulan.
3. Langkah berikutnya setelah hasil tuning keluar:
    Bagikan hasil tabel output dari python -m experiments.tune_qim_delta. Dari tabel tersebut, kita langsung melihat secara objektif nilai qim_delta mana yang memberi kombinasi terbaik—apakah tetap 36.0 atau naik ke 42.0/48.0 agar ketahanan terhadap JPEG Q=50 (dan bahkan Q=30 pada profil HIGH) maksimal sambil tetap menjaga $PSNR ge 40\text{ dB}$ dan $SSIM ge 0{,}98$—lalu kita siap membangun skrip batch eksperimen 500 citra BOSSbase + generator tabel/grafik Bab IV!
"""
