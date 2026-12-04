"""Unit test untuk Tahap 6 (attacks.py, metrics.py, dan baseline_lsb.py)."""

import math

import numpy as np
import pytest
from skimage.data import camera

from src.attacks import (
    ALL_ROBUSTNESS_SCENARIOS,
    AttackScenario,
    apply_border_crop,
    apply_ciphertext_tamper,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_random_bit_flip,
    prepare_attack,
)
from src.baseline_lsb import SesameBaselineEngine, StaticLSBStego
from src.metrics import (
    TrialRecord,
    compute_ber,
    compute_mse,
    compute_psnr,
    compute_recovery_success_rate,
    compute_ser,
    compute_ssim,
    summarize_trials,
)


def test_metrics_exact_formulas() -> None:
    img = camera()
    # Citra identik -> MSE=0, PSNR=inf, SSIM=1.0
    assert compute_mse(img, img) == 0.0
    assert math.isinf(compute_psnr(img, img))
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-6)

    # Geser seluruh piksel tepat +1 -> MSE=1.0, PSNR=20*log10(255) ~= 48.1308 dB
    base = np.full((64, 64), 100, dtype=np.uint8)
    shifted = np.full((64, 64), 101, dtype=np.uint8)
    assert compute_mse(base, shifted) == pytest.approx(1.0)
    assert compute_psnr(base, shifted) == pytest.approx(48.1308036, abs=1e-4)

    # BER & SER eksak: ubah tepat 1 bit pada 1 dari 2 byte -> BER=1/16, SER=1/2
    assert compute_ber(b"\x00\x00", b"\x01\x00") == pytest.approx(1.0 / 16.0)
    assert compute_ser(b"\x00\x00", b"\x01\x00") == pytest.approx(0.5)
    assert compute_recovery_success_rate(450, 500) == pytest.approx(90.0)


def test_attack_primitives_properties_and_determinism() -> None:
    img = camera()

    # S1-S4: JPEG menjaga shape & dtype, kualitas lebih rendah menaikkan distorsi (PSNR turun)
    j90 = apply_jpeg_compression(img, 90)
    j30 = apply_jpeg_compression(img, 30)
    assert j90.shape == img.shape and j90.dtype == np.uint8
    assert compute_psnr(img, j90) > compute_psnr(img, j30)

    # S5: Gaussian noise deterministik dengan seed identik
    n1 = apply_gaussian_noise(img, sigma=0.01, seed=7)
    n2 = apply_gaussian_noise(img, sigma=0.01, seed=7)
    assert np.array_equal(n1, n2)
    assert not np.array_equal(img, n1)

    # S6: Border crop 10% menolkan ~10% luas piksel tepi & membiarkan area tengah utuh
    cropped = apply_border_crop(img, crop_ratio=0.10)
    assert cropped.shape == img.shape
    assert np.all(cropped[:13, :] == 0)
    assert np.array_equal(cropped[20:-20, 20:-20], img[20:-20, 20:-20])

    # S7a: Random bit-flip 5% tepat membalik ~5% bit
    payload = bytes(range(200))
    flipped = apply_random_bit_flip(payload, flip_ratio=0.05, seed=11)
    assert compute_ber(payload, flipped) == pytest.approx(0.05, abs=0.002)

    # S7b: Tamper 1 bit tepat membalik 1 bit
    tampered = apply_ciphertext_tamper(payload, num_bits=1)
    assert compute_ber(payload, tampered) == pytest.approx(1.0 / (len(payload) * 8))


def test_prepare_attack_covers_all_scenarios() -> None:
    img = camera()
    for sc in ALL_ROBUSTNESS_SCENARIOS:
        prep = prepare_attack(img, sc, seed=42)
        assert prep.scenario == sc
        assert prep.attacked_image.shape == img.shape
        if sc == AttackScenario.S7A_BITFLIP_5:
            assert prep.pre_rs_hook is not None and prep.post_rs_hook is None
        elif sc == AttackScenario.S7B_TAMPER_1BIT:
            assert prep.post_rs_hook is not None and prep.pre_rs_hook is None
        else:
            assert prep.pre_rs_hook is None and prep.post_rs_hook is None


def test_baseline_lsb_succeeds_lossless_but_collapses_on_jpeg_and_tamper() -> None:
    """Membuktikan kelemahan empiris Sesame Auth: gagal total di JPEG Q90 & silent corruption."""
    cover = camera()
    raw_payload = b"RSA-2048-PUBKEY-RAW-BYTES" * 12  # 300 byte (setara encrypted token)
    baseline = SesameBaselineEngine()

    enroll_res = baseline.enroll("sesame_user", raw_payload, cover)
    # 1-LSB pada payload kecil memiliki PSNR sangat tinggi (> 50 dB) tanpa serangan
    assert compute_psnr(cover, enroll_res.stego_image) > 50.0

    # Tanpa serangan (lossless): sukses 100%
    ok = baseline.recover("sesame_user", enroll_res.stego_image)
    assert ok.success is True
    assert ok.silent_corruption is False
    assert ok.raw_ber == 0.0

    # Kompresi JPEG Q=90 (kompresi paling ringan S1): 1-LSB hancur & silent corruption
    jpeg_q90 = apply_jpeg_compression(enroll_res.stego_image, 90)
    failed = baseline.recover("sesame_user", jpeg_q90)
    assert failed.success is False
    assert failed.silent_corruption is True
    assert failed.raw_ber > 0.15

    # Manipulasi 1 bit: tidak ada tag otentikasi -> silent corruption
    tampered = baseline.recover(
        "sesame_user",
        enroll_res.stego_image,
        pre_extract_bit_hook=lambda b: apply_ciphertext_tamper(b, num_bits=1),
    )
    assert tampered.success is False
    assert tampered.silent_corruption is True


def test_static_lsb_rejects_oversized_payload() -> None:
    tiny = np.zeros((8, 8), dtype=np.uint8)  # Kapasitas 64 bit = 8 byte
    with pytest.raises(ValueError):
        StaticLSBStego().embed(tiny, b"123456789")


def test_summarize_trials_aggregates_metrics() -> None:
    trials = [
        TrialRecord("img1", "proposed", "HIGH", "S1", 44.0, 0.992, 0.01, 0.05, 0.0, "SUCCESS", True, False, 10.0, 12.0),
        TrialRecord("img2", "proposed", "HIGH", "S1", 46.0, 0.996, 0.03, 0.15, None, "DETECTED_FAILURE", False, False, 14.0, 16.0),
    ]
    summary = summarize_trials(trials)
    assert summary["r_succ_pct"] == pytest.approx(50.0)
    assert summary["silent_corruption_pct"] == pytest.approx(0.0)
    assert summary["mean_psnr_db"] == pytest.approx(45.0)
    assert summary["mean_post_rs_ber"] == pytest.approx(0.0)
    assert summary["mean_total_ms"] == pytest.approx(26.0)
