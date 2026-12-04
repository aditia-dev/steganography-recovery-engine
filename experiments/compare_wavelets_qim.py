"""Komparasi mother wavelet 2-level DWT (haar, db2, db4, sym4, bior2.2, bior4.4)
serta evaluasi Asymmetric Frequency-Weighted QIM terhadap JPEG Q50/Q30.

Menampilkan MeanPSNR, MinPSNR, MeanSSIM, MinSSIM, serta R_succ untuk Q90, Q75,
Q50, Q30, Noise, dan Crop 10% pada profil MEDIUM dan HIGH.

Cara menjalankan dari root proyek:
    python -m experiments.compare_wavelets_qim
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pywt
from numpy.typing import NDArray

from experiments.tune_qim_delta import SAMPLE_PUBKEY, load_pilot_images
from src.attacks import AttackScenario, prepare_attack
from src.config import DEFAULT_CONFIG, RSProfile
from src.crypto_ecc import CryptoECCModule, build_aad, generate_recovery_key
from src.metrics import compute_psnr, compute_ssim
from src.recovery_engine import PasswordlessRecoveryEngine
from src.stego_dwtdct import (
    compute_spatial_block_variances,
    dct2_batch,
    idct2_batch,
    qim_embed_scalar,
    qim_extract_scalar,
)
from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid

SCENARIOS: tuple[AttackScenario, ...] = (
    AttackScenario.S1_JPEG_90,
    AttackScenario.S2_JPEG_75,
    AttackScenario.S3_JPEG_50,
    AttackScenario.S4_JPEG_30,
    AttackScenario.S5_GAUSSIAN_NOISE,
    AttackScenario.S6_CROP_10,
)


def evaluate_uniform_wavelet(
    images: list[tuple[str, NDArray[np.uint8]]],
    wavelet: str,
    delta: float,
    profile: RSProfile,
) -> tuple[float, float, float, float, dict[AttackScenario, float]]:
    """Mengevaluasi kombinasi (wavelet, uniform delta, RS profile) lewat engine utama."""
    cfg = replace(
        DEFAULT_CONFIG,
        stego=replace(DEFAULT_CONFIG.stego, wavelet=wavelet, qim_delta=delta),
    )
    engine = PasswordlessRecoveryEngine(config=cfg)

    psnrs: list[float] = []
    ssims: list[float] = []
    succ: dict[AttackScenario, int] = {sc: 0 for sc in SCENARIOS}
    issued = 1_750_000_000

    for idx, (name, cover) in enumerate(images):
        uid = f"cmp_{wavelet}_{idx}"
        enroll_res = engine.enroll(
            uid,
            SAMPLE_PUBKEY,
            generate_simulated_biometric_uuid(),
            cover,
            rs_profile=profile,
            issued_at=issued,
        )
        psnrs.append(compute_psnr(cover, enroll_res.stego_image))
        ssims.append(compute_ssim(cover, enroll_res.stego_image))

        for sc_idx, sc in enumerate(SCENARIOS):
            atk = prepare_attack(
                enroll_res.stego_image,
                sc,
                config=cfg.attacks,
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
                succ[sc] += 1

    n = len(images)
    rates = {sc: (succ[sc] / n) * 100.0 for sc in SCENARIOS}
    return (
        float(np.mean(psnrs)),
        float(np.min(psnrs)),
        float(np.mean(ssims)),
        float(np.min(ssims)),
        rates,
    )


def evaluate_asymmetric_weighted(
    images: list[tuple[str, NDArray[np.uint8]]],
    wavelet: str,
    deltas: Sequence[float],
    profile: RSProfile,
) -> tuple[float, float, float, float, dict[AttackScenario, float]]:
    """Mengevaluasi vektor 8 bobot QIM asimetris untuk wavelet tertentu."""
    cfg = DEFAULT_CONFIG.stego
    delta_vec = np.asarray(deltas, dtype=np.float64).reshape(1, 8)
    grid = cfg.subband_size // cfg.dct_block_size
    b = cfg.dct_block_size
    spatial_block = b * (2 ** cfg.dwt_level)
    sel_count = cfg.selected_block_count // len(cfg.subbands)
    pos_r = np.array([r for r, _ in cfg.embed_positions], dtype=np.intp)
    pos_c = np.array([c for _, c in cfg.embed_positions], dtype=np.intp)

    crypto_ecc = CryptoECCModule()
    token_builder = TokenBuilder()

    psnrs: list[float] = []
    ssims: list[float] = []
    succ: dict[AttackScenario, int] = {sc: 0 for sc in SCENARIOS}

    for idx, (_name, cover) in enumerate(images):
        token = token_builder.build(
            SAMPLE_PUBKEY,
            generate_simulated_biometric_uuid(),
            issued_at=1_750_000_000,
        )
        plaintext = token.to_canonical_json_bytes()
        k_rec = generate_recovery_key()
        aad = build_aad(f"asym_{idx}", token.version)
        protected = crypto_ecc.protect(plaintext, k_rec, aad, profile=profile)

        # Seleksi top 20% wilayah
        bvars = compute_spatial_block_variances(
            cover,
            window_size=cfg.variance_window,
            spatial_block_size=spatial_block,
        )
        sp_idx = np.sort(np.argsort(-bvars.ravel(), kind="mergesort")[:sel_count])

        # Embed
        coeffs = pywt.wavedec2(cover.astype(np.float64), wavelet=wavelet, level=cfg.dwt_level, mode="periodization")
        lh, hl, hh = coeffs[1]
        details = {"LH": lh, "HL": hl, "HH": hh}
        dct_map: dict[str, NDArray[np.float64]] = {}
        cube = np.empty((sel_count, 2, 4), dtype=np.float64)
        for s_i, s_name in enumerate(cfg.subbands):
            blks = details[s_name].reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(-1, b, b)[sp_idx].copy()
            s_dct = dct2_batch(blks)
            dct_map[s_name] = s_dct
            cube[:, s_i, :] = s_dct[:, pos_r, pos_c]

        slots = cube.reshape(sel_count, 8)
        rng = np.random.default_rng(300 + idx)
        t_slots = rng.permutation(sel_count)[: len(protected.rs_bitstream)]
        bits = np.unpackbits(np.frombuffer(protected.rs_bitstream, dtype=np.uint8), bitorder="big").reshape(-1, 8)
        slots[t_slots] = qim_embed_scalar(slots[t_slots], bits, delta=delta_vec)  # type: ignore[arg-type]

        upd_cube = slots.reshape(sel_count, 2, 4)
        mod_details = dict(details)
        for s_i, s_name in enumerate(cfg.subbands):
            s_dct = dct_map[s_name]
            s_dct[:, pos_r, pos_c] = upd_cube[:, s_i, :]
            all_b = details[s_name].reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(-1, b, b).copy()
            all_b[sp_idx] = idct2_batch(s_dct)
            mod_details[s_name] = all_b.reshape(grid, grid, b, b).transpose(0, 2, 1, 3).reshape(grid * b, grid * b)

        upd_coeffs = list(coeffs)
        upd_coeffs[1] = (mod_details["LH"], mod_details["HL"], mod_details["HH"])
        stego = np.clip(np.rint(pywt.waverec2(upd_coeffs, wavelet=wavelet, mode="periodization")), 0, 255).astype(np.uint8)

        psnrs.append(compute_psnr(cover, stego))
        ssims.append(compute_ssim(cover, stego))

        # Uji seluruh skenario
        for sc_idx, sc in enumerate(SCENARIOS):
            atk = prepare_attack(stego, sc, seed=42 + idx * 100 + sc_idx)
            ac = pywt.wavedec2(atk.attacked_image.astype(np.float64), wavelet=wavelet, level=cfg.dwt_level, mode="periodization")
            ad = {"LH": ac[1][0], "HL": ac[1][1]}
            ecube = np.empty((sel_count, 2, 4), dtype=np.float64)
            for s_i, s_name in enumerate(cfg.subbands):
                blks = ad[s_name].reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(-1, b, b)[sp_idx]
                ecube[:, s_i, :] = dct2_batch(blks)[:, pos_r, pos_c]
            eslots = ecube.reshape(sel_count, 8)[t_slots]
            ebits = qim_extract_scalar(eslots, delta=delta_vec)  # type: ignore[arg-type]
            ebytes = np.packbits(ebits.reshape(-1), bitorder="big").tobytes()
            try:
                rec, _ = crypto_ecc.recover(
                    ebytes,
                    k_rec,
                    aad,
                    encrypted_len=protected.encrypted_len,
                    nsym=protected.rs_nsym,
                )
                if rec == plaintext:
                    succ[sc] += 1
            except Exception:
                pass

    n = len(images)
    rates = {sc: (succ[sc] / n) * 100.0 for sc in SCENARIOS}
    return (
        float(np.mean(psnrs)),
        float(np.min(psnrs)),
        float(np.mean(ssims)),
        float(np.min(ssims)),
        rates,
    )


def main() -> None:
    images = load_pilot_images()
    wavelets = ("haar", "db2", "db4", "sym4", "bior2.2", "bior4.4")
    deltas = (36.0, 42.0, 48.0, 54.0)

    print(f"=== Komparasi Mother Wavelet 2-Level DWT pada {len(images)} Citra Pilot 512x512 ===")
    print("Target: MeanPSNR >= 40.0 dB | MeanSSIM >= 0.9800\n")

    for profile in (RSProfile.MEDIUM, RSProfile.HIGH):
        print(f"--- Profil Reed-Solomon: {profile.name} (2t={int(profile)}, t={int(profile)//2}) ---")
        header = (
            f"{'Wavelet':<9} | {'Delta':>5} | {'MeanPSNR':>8} | {'MinPSNR':>7} | "
            f"{'MeanSSIM':>8} | {'Q90':>4} | {'Q75':>4} | {'Q50':>4} | {'Q30':>4} | {'Nois':>4} | {'Crop':>4}"
        )
        print(header)
        print("-" * len(header))

        for w in wavelets:
            for d in deltas:
                mpsnr, minp, mssim, _mins, r = evaluate_uniform_wavelet(images, w, d, profile)
                print(
                    f"{w:<9} | {d:5.1f} | {mpsnr:8.2f} | {minp:7.2f} | {mssim:8.4f} | "
                    f"{r[AttackScenario.S1_JPEG_90]:3.0f}% | "
                    f"{r[AttackScenario.S2_JPEG_75]:3.0f}% | "
                    f"{r[AttackScenario.S3_JPEG_50]:3.0f}% | "
                    f"{r[AttackScenario.S4_JPEG_30]:3.0f}% | "
                    f"{r[AttackScenario.S5_GAUSSIAN_NOISE]:3.0f}% | "
                    f"{r[AttackScenario.S6_CROP_10]:3.0f}%"
                )
            print("-" * len(header))
        print()

    # Uji tambahan: Asymmetric Weighted QIM pada Haar (tanpa paksa simetri LH==HL^T)
    # P90 Q50 asli Bagian 1: (8.12, 10.63, 7.88, 9.88, 10.75, 8.50, 13.62, 10.00)
    raw_p90 = np.array([8.12, 10.63, 7.88, 9.88, 10.75, 8.50, 13.62, 10.00], dtype=np.float64)
    print("--- Uji Tambahan: Haar + Asymmetric Weighted QIM (Profil HIGH) ---")
    header = (
        f"{'Skema':<16} | {'MeanPSNR':>8} | {'MinPSNR':>7} | {'MeanSSIM':>8} | "
        f"{'Q90':>4} | {'Q75':>4} | {'Q50':>4} | {'Q30':>4} | {'Nois':>4} | {'Crop':>4}"
    )
    print(header)
    print("-" * len(header))
    for target_rms in (46.0, 50.0, 54.0, 58.0):
        vec = raw_p90 * (target_rms / float(np.sqrt(np.mean(raw_p90 ** 2))))
        mpsnr, minp, mssim, _mins, r = evaluate_asymmetric_weighted(images, "haar", vec, RSProfile.HIGH)
        print(
            f"Asym RMS={target_rms:<7.1f} | {mpsnr:8.2f} | {minp:7.2f} | {mssim:8.4f} | "
            f"{r[AttackScenario.S1_JPEG_90]:3.0f}% | "
            f"{r[AttackScenario.S2_JPEG_75]:3.0f}% | "
            f"{r[AttackScenario.S3_JPEG_50]:3.0f}% | "
            f"{r[AttackScenario.S4_JPEG_30]:3.0f}% | "
            f"{r[AttackScenario.S5_GAUSSIAN_NOISE]:3.0f}% | "
            f"{r[AttackScenario.S6_CROP_10]:3.0f}%"
        )


if __name__ == "__main__":
    main()
