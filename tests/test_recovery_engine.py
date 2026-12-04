"""Unit test end-to-end untuk Modul 4 (PasswordlessRecoveryEngine)."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from skimage.data import camera

from src.config import DEFAULT_CONFIG, RSProfile
from src.recovery_engine import PasswordlessRecoveryEngine, RecoveryStatus
from src.token_builder import generate_simulated_biometric_uuid

SAMPLE_PUBKEY = b"RSA-2048-PUBLIC-KEY-END-TO-END-TESTING" * 7


def _flip_random_bits(data: bytes, ratio: float, seed: int = 42) -> bytes:
    """Helper simulasi S7a: membalikkan bit acak dengan proporsi tertentu."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").copy()
    rng = np.random.default_rng(seed)
    flip_count = max(1, round(len(bits) * ratio))
    flip_idx = rng.choice(len(bits), size=flip_count, replace=False)
    bits[flip_idx] ^= 1
    return np.packbits(bits, bitorder="big").tobytes()


@pytest.mark.parametrize("profile", [RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH])
def test_end_to_end_happy_path_and_timing_budget(profile: RSProfile) -> None:
    cover = camera()
    engine = PasswordlessRecoveryEngine()
    bio_uuid = generate_simulated_biometric_uuid()
    issued = 1_750_000_000

    enroll_res = engine.enroll(
        "aditia",
        SAMPLE_PUBKEY,
        bio_uuid,
        cover,
        rs_profile=profile,
        issued_at=issued,
        ttl_seconds=3600,
    )
    outcome = engine.recover("aditia", enroll_res.stego_image, now=issued + 60)

    assert outcome.success is True
    assert outcome.status == RecoveryStatus.SUCCESS
    assert outcome.recovered_token == enroll_res.token
    assert outcome.account_pubkey_bytes == SAMPLE_PUBKEY
    assert outcome.rs_decoded_blob == enroll_res.protected_payload.encrypted_blob
    # Efisiensi komputasi harus jauh di bawah batas 1600 ms
    total_ms = enroll_res.embed_time_ms + outcome.recover_time_ms
    assert total_ms <= DEFAULT_CONFIG.evaluation.max_total_time_ms


def test_end_to_end_anti_replay_and_expiry_branches() -> None:
    cover = camera()
    engine = PasswordlessRecoveryEngine()
    issued = 1_750_000_000

    enroll_res = engine.enroll(
        "user_replay",
        SAMPLE_PUBKEY,
        generate_simulated_biometric_uuid(),
        cover,
        issued_at=issued,
        ttl_seconds=600,
    )

    # 1. Token kadaluarsa -> REJECTED_EXPIRED (nonce tidak boleh dikonsumsi)
    expired = engine.recover("user_replay", enroll_res.stego_image, now=issued + 601)
    assert expired.success is False
    assert expired.status == RecoveryStatus.REJECTED_EXPIRED

    # 2. Pemulihan valid dalam jendela waktu -> SUCCESS
    valid = engine.recover("user_replay", enroll_res.stego_image, now=issued + 100)
    assert valid.success is True
    assert valid.status == RecoveryStatus.SUCCESS

    # 3. Pengiriman ulang citra stego identik -> REJECTED_REPLAY
    replayed = engine.recover("user_replay", enroll_res.stego_image, now=issued + 120)
    assert replayed.success is False
    assert replayed.status == RecoveryStatus.REJECTED_REPLAY


def test_end_to_end_s7a_detected_failure_and_s7b_tampering_detection() -> None:
    cover = camera()
    engine = PasswordlessRecoveryEngine()
    issued = 1_750_000_000

    enroll_res = engine.enroll(
        "user_sec",
        SAMPLE_PUBKEY,
        generate_simulated_biometric_uuid(),
        cover,
        rs_profile=RSProfile.HIGH,
        issued_at=issued,
    )

    # S7a: 5% random bit-flip sebelum RS decoding (~33.7% byte rusak > t=64)
    # Wajib gagal terdeteksi (DETECTED_FAILURE atau REJECTED_TAMPERING), nol silent corruption
    s7a = engine.recover(
        "user_sec",
        enroll_res.stego_image,
        now=issued + 10,
        pre_rs_hook=lambda b: _flip_random_bits(b, ratio=0.05, seed=99),
    )
    assert s7a.success is False
    assert s7a.status in (RecoveryStatus.DETECTED_FAILURE, RecoveryStatus.REJECTED_TAMPERING)
    assert s7a.extracted_rs_bitstream is not None

    # S7b: Manipulasi 1 bit pada ciphertext pasca-RS -> wajib ditolak oleh tag AES-256-GCM
    def _flip_one_bit(blob: bytes) -> bytes:
        arr = bytearray(blob)
        arr[len(arr) // 2] ^= 0x01
        return bytes(arr)

    s7b = engine.recover(
        "user_sec",
        enroll_res.stego_image,
        now=issued + 10,
        post_rs_hook=_flip_one_bit,
    )
    assert s7b.success is False
    assert s7b.status == RecoveryStatus.REJECTED_TAMPERING


def test_end_to_end_cross_account_unknown_user_and_bad_image() -> None:
    cover = camera()
    engine = PasswordlessRecoveryEngine()
    issued = 1_750_000_000

    alice = engine.enroll("alice", SAMPLE_PUBKEY, "bio-alice", cover, issued_at=issued)
    _bob = engine.enroll("bob", b"BOB-KEY" * 32, "bio-bob", cover, issued_at=issued)

    # 1. Akun tidak terdaftar
    unknown = engine.recover("charlie", alice.stego_image, now=issued + 10)
    assert unknown.status == RecoveryStatus.ACCOUNT_NOT_FOUND

    # 2. Dimensi citra tidak sesuai
    bad_img = engine.recover("alice", np.zeros((128, 128), dtype=np.uint8), now=issued + 10)
    assert bad_img.status == RecoveryStatus.REJECTED_INVALID_IMAGE

    # 3. Stego-image milik Alice diajukan ke akun Bob -> wajib gagal (tidak pernah sukses)
    cross = engine.recover("bob", alice.stego_image, now=issued + 10)
    assert cross.success is False
    assert cross.status in (RecoveryStatus.DETECTED_FAILURE, RecoveryStatus.REJECTED_TAMPERING)


def test_end_to_end_recovery_under_jpeg_q75_and_crop_10_percent() -> None:
    """Verifikasi end-to-end pemulihan utuh di bawah JPEG Q=75 (S2) dan Cropping 10% (S6)."""
    cover = camera()
    engine = PasswordlessRecoveryEngine()
    issued = 1_750_000_000

    enroll_res = engine.enroll(
        "user_robust",
        SAMPLE_PUBKEY,
        generate_simulated_biometric_uuid(),
        cover,
        rs_profile=RSProfile.HIGH,
        issued_at=issued,
    )

    # 1. JPEG Q=75 (consume_nonce=False agar citra uji kedua tetap bisa diverifikasi)
    buf = BytesIO()
    Image.fromarray(enroll_res.stego_image, mode="L").save(buf, format="JPEG", quality=75)
    buf.seek(0)
    jpeg_q75 = np.array(Image.open(buf).convert("L"), dtype=np.uint8)

    res_jpeg = engine.recover("user_robust", jpeg_q75, now=issued + 10, consume_nonce=False)
    assert res_jpeg.success is True
    assert res_jpeg.status == RecoveryStatus.SUCCESS
    assert res_jpeg.recovered_token == enroll_res.token

    # 2. Cropping tepi 10% (border zero-masking)
    cropped = enroll_res.stego_image.copy()
    margin = round((512 * (1.0 - np.sqrt(0.90))) / 2.0)
    cropped[:margin, :] = 0
    cropped[-margin:, :] = 0
    cropped[:, :margin] = 0
    cropped[:, -margin:] = 0

    res_crop = engine.recover("user_robust", cropped, now=issued + 10, consume_nonce=True)
    assert res_crop.success is True
    assert res_crop.status == RecoveryStatus.SUCCESS
    assert res_crop.total_corrected_symbols > 0
