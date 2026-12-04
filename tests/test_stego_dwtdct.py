"""Unit test untuk Modul 3 (Adaptive Hybrid DWT-DCT Steganography + Scalar QIM)."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from skimage.data import camera
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.config import DEFAULT_CONFIG, RSProfile
from src.crypto_ecc import CryptoECCModule, build_aad, generate_recovery_key
from src.stego_dwtdct import (
    AdaptiveDWTDCTStego,
    StegoCapacityError,
    StegoImageError,
    StegoKey,
    qim_embed_scalar,
    qim_extract_scalar,
)
from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid


def _build_protected_payload(profile: RSProfile):
    token = TokenBuilder().build(
        b"RSA-2048-PUBLIC-KEY-FOR-STEGO-TEST" * 8,
        generate_simulated_biometric_uuid(),
        issued_at=1_750_000_000,
    )
    plaintext = token.to_canonical_json_bytes()
    key = generate_recovery_key()
    aad = build_aad("user_stego", version=1)
    crypto_ecc = CryptoECCModule()
    protected = crypto_ecc.protect(plaintext, key, aad, profile=profile)
    return plaintext, key, aad, crypto_ecc, protected


def test_qim_scalar_roundtrip_and_noise_margin() -> None:
    rng = np.random.default_rng(123)
    coeffs = rng.normal(0.0, 25.0, size=1000)
    bits = rng.integers(0, 2, size=1000, dtype=np.uint8)
    delta = 18.0

    embedded = qim_embed_scalar(coeffs, bits, delta=delta)
    # Tanpa gangguan -> 100% cocok
    assert np.array_equal(qim_extract_scalar(embedded, delta=delta), bits)

    # Gangguan kecil (< delta/4 = 4.5) tetap terbaca 100% benar
    small_noise = rng.uniform(-4.0, 4.0, size=1000)
    assert np.array_equal(qim_extract_scalar(embedded + small_noise, delta=delta), bits)


@pytest.mark.parametrize("profile", [RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH])
def test_embed_extract_imperceptibility_and_zero_error_no_attack(profile: RSProfile) -> None:
    cover = camera()
    plaintext, key, aad, crypto_ecc, protected = _build_protected_payload(profile)
    stego = AdaptiveDWTDCTStego()

    result = stego.embed(cover, protected.rs_bitstream)
    extracted = stego.extract(result.stego_image, result.stego_key)

    # Target kualitas visual sesuai proposal: PSNR >= 40 dB dan SSIM >= 0.98
    psnr_val = peak_signal_noise_ratio(cover, result.stego_image, data_range=255)
    ssim_val = structural_similarity(cover, result.stego_image, data_range=255)
    assert psnr_val >= DEFAULT_CONFIG.evaluation.min_psnr_db
    assert ssim_val >= DEFAULT_CONFIG.evaluation.min_ssim

    # Pemulihan penuh (RS + AES-GCM) harus 100% eksak
    recovered_plaintext, _rs_res = crypto_ecc.recover(
        extracted,
        key,
        aad,
        encrypted_len=protected.encrypted_len,
        nsym=protected.rs_nsym,
    )
    assert recovered_plaintext == plaintext


# def test_adaptive_selection_leaves_non_selected_80_percent_untouched() -> None:
#     """1-level Haar + blok 4x4 menjamin 80% wilayah homogen bebas distorsi sama sekali."""
#     cover = camera()
#     _pt, _key, _aad, _ce, protected = _build_protected_payload(RSProfile.HIGH)
#     stego = AdaptiveDWTDCTStego()
#
#     result = stego.embed(cover, protected.rs_bitstream)
#     assert result.stego_key.selected_spatial_count == 819  # 20% dari 4096 blok 8x8
#
#     # Rekonstruksi peta piksel 512x512 dari spatial_mask
#     mask_bits = np.unpackbits(
#         np.frombuffer(result.stego_key.spatial_mask, dtype=np.uint8),
#         bitorder="big",
#     )[:4096].reshape(64, 64)
#     pixel_mask = np.repeat(np.repeat(mask_bits, 8, axis=0), 8, axis=1).astype(np.bool_)
#
#     # Seluruh piksel di luar 20% wilayah terpilih harus 100% identik dengan cover
#     assert np.array_equal(cover[~pixel_mask], result.stego_image[~pixel_mask])


def test_adaptive_selection_concentrates_distortion_in_textured_20_percent() -> None:
    """Memastikan energi penyisipan terkonsentrasi kuat di top 20% wilayah bertekstur."""
    cover = camera()
    _pt, _key, _aad, _ce, protected = _build_protected_payload(RSProfile.HIGH)

    # 1. Pengujian pada konfigurasi default (db4): MSE di area 20% jauh lebih besar dari area 80%
    stego_db4 = AdaptiveDWTDCTStego()
    res_db4 = stego_db4.embed(cover, protected.rs_bitstream)
    assert res_db4.stego_key.selected_spatial_count == 819  # 20% dari 4096 blok 8x8

    mask_bits = np.unpackbits(
        np.frombuffer(res_db4.stego_key.spatial_mask, dtype=np.uint8),
        bitorder="big",
    )[:4096].reshape(64, 64)
    pixel_mask = np.repeat(np.repeat(mask_bits, 8, axis=0), 8, axis=1).astype(np.bool_)

    sq_err = (cover.astype(np.float64) - res_db4.stego_image.astype(np.float64)) ** 2
    mse_textured = float(sq_err[pixel_mask].mean())
    mse_homogeneous = float(sq_err[~pixel_mask].mean())
    # Konsentrasi distorsi pada area bertekstur harus minimal 3x lebih tinggi daripada area homogen
    assert mse_textured > 3.0 * mse_homogeneous

    # 2. Verifikasi isolasi spasial mutlak (0 piksel berubah) tetap terjaga pada wavelet Haar
    haar_cfg = replace(DEFAULT_CONFIG.stego, wavelet="haar")
    res_haar = AdaptiveDWTDCTStego(haar_cfg).embed(cover, protected.rs_bitstream)
    assert np.array_equal(cover[~pixel_mask], res_haar.stego_image[~pixel_mask])


def test_stego_key_serialization_roundtrip_and_wrong_seed_fails() -> None:
    cover = camera()
    _pt, _key, _aad, _ce, protected = _build_protected_payload(RSProfile.MEDIUM)
    stego = AdaptiveDWTDCTStego()

    result = stego.embed(cover, protected.rs_bitstream)
    restored_key = StegoKey.from_dict(result.stego_key.to_dict())
    assert restored_key == result.stego_key

    extracted_ok = stego.extract(result.stego_image, restored_key)
    assert extracted_ok == protected.rs_bitstream

    # Seed salah menghasilkan urutan byte acak yang tidak cocok
    wrong_key = StegoKey(
        seed=bytes([b ^ 0xFF for b in restored_key.seed]),
        spatial_mask=restored_key.spatial_mask,
        payload_len=restored_key.payload_len,
        qim_delta=restored_key.qim_delta,
        variance_threshold=restored_key.variance_threshold,
        selected_spatial_count=restored_key.selected_spatial_count,
    )
    extracted_wrong = stego.extract(result.stego_image, wrong_key)
    assert extracted_wrong != protected.rs_bitstream


def test_smoke_resilience_jpeg_q90_and_border_crop_10_percent() -> None:
    """Smoke test: kombinasi DWT-DCT + Byte-Level Interleaving + RS HIGH bertahan dari JPEG Q90 & Crop 10%."""
    cover = camera()
    plaintext, key, aad, crypto_ecc, protected = _build_protected_payload(RSProfile.HIGH)
    stego = AdaptiveDWTDCTStego()
    result = stego.embed(cover, protected.rs_bitstream)

    # 1. Simulasi kompresi JPEG Q=90 (S1)
    buf = BytesIO()
    Image.fromarray(result.stego_image, mode="L").save(buf, format="JPEG", quality=90)
    buf.seek(0)
    jpeg_img = np.array(Image.open(buf).convert("L"), dtype=np.uint8)

    extracted_jpeg = stego.extract(jpeg_img, result.stego_key)
    recovered_jpeg, _ = crypto_ecc.recover(
        extracted_jpeg,
        key,
        aad,
        encrypted_len=protected.encrypted_len,
        nsym=protected.rs_nsym,
    )
    assert recovered_jpeg == plaintext

    # 2. Simulasi border zero-masking 10% luas tepi citra (S6)
    cropped = result.stego_image.copy()
    # 10% luas tepi -> margin ~13 piksel di setiap sisi (512^2 - 486^2 ~= 10% luas)
    margin = round((512 * (1.0 - np.sqrt(0.90))) / 2.0)
    cropped[:margin, :] = 0
    cropped[-margin:, :] = 0
    cropped[:, :margin] = 0
    cropped[:, -margin:] = 0

    extracted_crop = stego.extract(cropped, result.stego_key)
    recovered_crop, _ = crypto_ecc.recover(
        extracted_crop,
        key,
        aad,
        encrypted_len=protected.encrypted_len,
        nsym=protected.rs_nsym,
    )
    assert recovered_crop == plaintext


def test_validation_rejects_bad_image_and_oversized_payload() -> None:
    stego = AdaptiveDWTDCTStego()

    # Citra RGB 3 kanal harus ditolak
    rgb_img = np.zeros((512, 512, 3), dtype=np.uint8)
    with pytest.raises(StegoImageError):
        stego.embed(rgb_img, b"abc")  # type: ignore[arg-type]

    # Dimensi salah harus ditolak
    small_img = np.zeros((256, 256), dtype=np.uint8)
    with pytest.raises(StegoImageError):
        stego.embed(small_img, b"abc")

    # Payload > 819 byte harus ditolak
    cover = camera()
    with pytest.raises(StegoCapacityError):
        stego.embed(cover, b"x" * 820)
