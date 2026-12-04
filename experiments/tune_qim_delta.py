"""Skrip pilot tuning parameter langkah kuantisasi Scalar QIM (delta).

Mengevaluasi trade-off imperseptibilitas (PSNR >= 40 dB, SSIM >= 0.98)
melawan ketahanan kompresi JPEG (Q90, Q75, Q50, Q30), Gaussian Noise, dan
Cropping 10% pada sekumpulan citra uji 512x512 bawaan scikit-image.

Cara menjalankan dari root proyek:
    python -m experiments.tune_qim_delta
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage import data as skdata

from src.attacks import AttackScenario, prepare_attack
from src.config import DEFAULT_CONFIG, RSProfile
from src.metrics import compute_psnr, compute_ssim
from src.recovery_engine import PasswordlessRecoveryEngine
from src.token_builder import generate_simulated_biometric_uuid

SAMPLE_PUBKEY = b"SIMULATED-RSA-2048-PUBLIC-KEY-DER-BYTES" * 8


def _to_512_gray_u8(arr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Konversi aman citra grayscale/RGB berukuran sembarang ke 512x512 uint8 grayscale."""
    pil_img = Image.fromarray(arr).convert("L")
    if pil_img.size != (512, 512):
        pil_img = pil_img.resize((512, 512), resample=Image.Resampling.BICUBIC)
    return np.array(pil_img, dtype=np.uint8)


def load_pilot_images() -> List[Tuple[str, NDArray[np.uint8]]]:
    """Memuat citra standar lokal dari skimage.data (aman offline tanpa unduhan)."""
    loaders = (
        ("camera", skdata.camera),
        ("coins", skdata.coins),
        ("moon", skdata.moon),
        ("page", skdata.page),
        ("clock", skdata.clock),
        ("text", skdata.text),
        ("astronaut", skdata.astronaut),
        ("chelsea", skdata.chelsea),
        ("coffee", skdata.coffee),
        ("brick", skdata.brick),
        ("grass", skdata.grass),
        ("gravel", skdata.gravel),
    )
    images: List[Tuple[str, NDArray[np.uint8]]] = []
    for name, fn in loaders:
        try:
            raw = fn()
            images.append((name, _to_512_gray_u8(np.asarray(raw, dtype=np.uint8))))
        except Exception:
            # Lewati otomatis jika citra membutuhkan unduhan eksternal
            continue

    if not images:
        raise RuntimeError("Tidak ada citra pilot yang berhasil dimuat dari skimage.data.")
    return images


def run_delta_grid_search(
    deltas: Tuple[float, ...] = (24.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0),
    profiles: Tuple[RSProfile, ...] = (RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH),
) -> None:
    images = load_pilot_images()
    scenarios = (
        AttackScenario.S1_JPEG_90,
        AttackScenario.S2_JPEG_75,
        AttackScenario.S3_JPEG_50,
        AttackScenario.S4_JPEG_30,
        AttackScenario.S5_GAUSSIAN_NOISE,
        AttackScenario.S6_CROP_10,
    )

    print(f"=== Pilot Tuning QIM Delta pada {len(images)} Citra 512x512 Grayscale ===")
    print("Citra pilot:", ", ".join(name for name, _ in images))
    print(f"Target Visual: PSNR >= {DEFAULT_CONFIG.evaluation.min_psnr_db:.1f} dB | SSIM >= {DEFAULT_CONFIG.evaluation.min_ssim:.2f}\n")

    for profile in profiles:
        print(f"--- Profil Reed-Solomon: {profile.name} (2t={int(profile)}, t={int(profile)//2}) ---")
        header = (
            f"{'Delta':>6} | {'PSNR(dB)':>8} | {'SSIM':>7} | "
            f"{'Q90':>5} | {'Q75':>5} | {'Q50':>5} | {'Q30':>5} | "
            f"{'Noise':>5} | {'Crop':>5} | {'Visual?':>7}"
        )
        print(header)
        print("-" * len(header))

        for delta in deltas:
            tuned_cfg = replace(
                DEFAULT_CONFIG,
                stego=replace(DEFAULT_CONFIG.stego, qim_delta=delta),
            )
            engine = PasswordlessRecoveryEngine(config=tuned_cfg)

            psnr_vals: List[float] = []
            ssim_vals: List[float] = []
            succ_counts: Dict[AttackScenario, int] = {sc: 0 for sc in scenarios}
            issued = 1_750_000_000

            for idx, (img_name, cover) in enumerate(images):
                uid = f"pilot_{img_name}_{idx}"
                enroll_res = engine.enroll(
                    uid,
                    SAMPLE_PUBKEY,
                    generate_simulated_biometric_uuid(),
                    cover,
                    rs_profile=profile,
                    issued_at=issued,
                )
                psnr_vals.append(compute_psnr(cover, enroll_res.stego_image))
                ssim_vals.append(compute_ssim(cover, enroll_res.stego_image))

                for sc_idx, sc in enumerate(scenarios):
                    atk = prepare_attack(
                        enroll_res.stego_image,
                        sc,
                        config=tuned_cfg.attacks,
                        seed=42 + idx * 100 + sc_idx,
                    )
                    outcome = engine.recover(
                        uid,
                        atk.attacked_image,
                        now=issued + 30,
                        consume_nonce=False,
                        pre_rs_hook=atk.pre_rs_hook,
                        post_rs_hook=atk.post_rs_hook,
                    )
                    if outcome.success:
                        succ_counts[sc] += 1

            mean_psnr = float(np.mean(psnr_vals))
            mean_ssim = float(np.mean(ssim_vals))
            visual_ok = (
                mean_psnr >= tuned_cfg.evaluation.min_psnr_db
                and mean_ssim >= tuned_cfg.evaluation.min_ssim
            )
            pct = lambda sc: (succ_counts[sc] / len(images)) * 100.0

            print(
                f"{delta:6.1f} | {mean_psnr:8.2f} | {mean_ssim:7.4f} | "
                f"{pct(AttackScenario.S1_JPEG_90):4.0f}% | "
                f"{pct(AttackScenario.S2_JPEG_75):4.0f}% | "
                f"{pct(AttackScenario.S3_JPEG_50):4.0f}% | "
                f"{pct(AttackScenario.S4_JPEG_30):4.0f}% | "
                f"{pct(AttackScenario.S5_GAUSSIAN_NOISE):4.0f}% | "
                f"{pct(AttackScenario.S6_CROP_10):4.0f}% | "
                f"{'OK' if visual_ok else 'LOW':>7}"
            )
        print()


if __name__ == "__main__":
    run_delta_grid_search()
