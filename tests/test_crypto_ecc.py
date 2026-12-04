"""Unit test untuk Modul 2 (AES-256-GCM, Balanced Chunking, dan Reed-Solomon)."""

import pytest

from src.config import DEFAULT_CONFIG, RSProfile
from src.crypto_ecc import (
    AuthenticationTagError,
    CryptoECCModule,
    ReedSolomonDecodeError,
    build_aad,
    compute_balanced_chunk_sizes,
    generate_recovery_key,
)
from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid


def _sample_plaintext() -> bytes:
    token = TokenBuilder().build(
        b"RSA-2048-PUBLIC-KEY-TEST-BYTES" * 9,
        generate_simulated_biometric_uuid(),
        issued_at=1_750_000_000,
    )
    return token.to_canonical_json_bytes()


def test_balanced_chunking_distributes_bytes_evenly() -> None:
    assert compute_balanced_chunk_sizes(300, nsym=32) == (150, 150)
    assert compute_balanced_chunk_sizes(300, nsym=64) == (150, 150)
    assert compute_balanced_chunk_sizes(300, nsym=128) == (100, 100, 100)
    # Selisih antar blok tidak pernah lebih dari 1 byte untuk angka ganjil
    chunks = compute_balanced_chunk_sizes(301, nsym=128)
    assert chunks == (101, 100, 100)
    assert sum(chunks) == 301


@pytest.mark.parametrize("profile", [RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH])
def test_protect_and_recover_fits_stego_capacity(profile: RSProfile) -> None:
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    aad = build_aad("aditia_01", version=1)
    module = CryptoECCModule()

    protected = module.protect(plaintext, key, aad, profile=profile)
    # Seluruh profil harus muat dalam kapasitas adaptif 20% (819 byte)
    assert protected.total_bytes <= DEFAULT_CONFIG.stego.capacity_bytes

    recovered, rs_res = module.recover(
        protected.rs_bitstream,
        key,
        aad,
        encrypted_len=protected.encrypted_len,
        nsym=protected.rs_nsym,
    )
    assert recovered == plaintext
    assert rs_res.total_corrected_symbols == 0


@pytest.mark.parametrize("profile", [RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH])
def test_rs_recovers_exact_maximum_t_symbol_errors_per_block(profile: RSProfile) -> None:
    """Validasi batas atas koreksi: tepat t byte rusak pada SETIAP blok harus pulih 100%."""
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    aad = build_aad("aditia_01", version=1)
    module = CryptoECCModule()

    protected = module.protect(plaintext, key, aad, profile=profile)
    corrupted = bytearray(protected.rs_bitstream)
    t_cap = int(profile) // 2

    # Rusak tepat t byte pada setiap blok RS secara terpisah
    offset = 0
    for enc_size in protected.block_encoded_sizes:
        for i in range(t_cap):
            corrupted[offset + i] ^= 0xFF
        offset += enc_size

    recovered, rs_res = module.recover(
        bytes(corrupted),
        key,
        aad,
        encrypted_len=protected.encrypted_len,
        nsym=protected.rs_nsym,
    )
    assert recovered == plaintext
    assert rs_res.corrected_symbols_per_block == tuple(t_cap for _ in protected.block_encoded_sizes)


@pytest.mark.parametrize("profile", [RSProfile.LIGHT, RSProfile.MEDIUM, RSProfile.HIGH])
def test_rs_exceeding_t_triggers_detected_failure_never_silent_corruption(profile: RSProfile) -> None:
    """Kerusakan t+1 byte pada satu blok wajib gagal terdeteksi (tidak boleh lolos diam-diam)."""
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    aad = build_aad("aditia_01", version=1)
    module = CryptoECCModule()

    protected = module.protect(plaintext, key, aad, profile=profile)
    corrupted = bytearray(protected.rs_bitstream)
    t_cap = int(profile) // 2

    # Rusak t + 1 byte di blok pertama (melampaui batas koreksi t)
    for i in range(t_cap + 1):
        corrupted[i] ^= 0xAA

    # Harus ditolak oleh RS decoder (atau oleh GCM tag jika terjadi rare RS miscorrection)
    with pytest.raises((ReedSolomonDecodeError, AuthenticationTagError)):
        module.recover(
            bytes(corrupted),
            key,
            aad,
            encrypted_len=protected.encrypted_len,
            nsym=protected.rs_nsym,
        )


def test_aead_detects_single_bit_tampering_on_iv_ciphertext_and_tag() -> None:
    """Simulasi S7b: manipulasi 1 bit pada IV, ciphertext, atau tag wajib ditolak AES-GCM."""
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    aad = build_aad("aditia_01", version=1)
    module = CryptoECCModule()

    protected = module.protect(plaintext, key, aad, profile=RSProfile.MEDIUM)
    blob = protected.encrypted_blob

    # Uji 1-bit flip di: awal IV (index 0), tengah ciphertext, dan akhir tag (index -1)
    for flip_pos in (0, len(blob) // 2, len(blob) - 1):
        tampered = bytearray(blob)
        tampered[flip_pos] ^= 0x01
        with pytest.raises(AuthenticationTagError):
            module.decrypt_only(bytes(tampered), key, aad)


def test_aead_rejects_wrong_key_and_cross_account_aad() -> None:
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    wrong_key = generate_recovery_key()
    aad_alice = build_aad("alice", version=1)
    aad_bob = build_aad("bob", version=1)
    module = CryptoECCModule()

    protected = module.protect(plaintext, key, aad_alice, profile=RSProfile.MEDIUM)

    # Kunci salah -> tolak
    with pytest.raises(AuthenticationTagError):
        module.recover(
            protected.rs_bitstream,
            wrong_key,
            aad_alice,
            encrypted_len=protected.encrypted_len,
            nsym=protected.rs_nsym,
        )

    # Token milik alice dicoba dipakai di akun bob (cross-account substitution) -> tolak
    with pytest.raises(AuthenticationTagError):
        module.recover(
            protected.rs_bitstream,
            key,
            aad_bob,
            encrypted_len=protected.encrypted_len,
            nsym=protected.rs_nsym,
        )


def test_random_iv_ensures_semantic_security() -> None:
    """Dua enkripsi atas plaintext identik harus menghasilkan ciphertext berbeda."""
    plaintext = _sample_plaintext()
    key = generate_recovery_key()
    aad = build_aad("aditia_01", version=1)
    module = CryptoECCModule()

    p1 = module.protect(plaintext, key, aad, profile=RSProfile.LIGHT)
    p2 = module.protect(plaintext, key, aad, profile=RSProfile.LIGHT)
    assert p1.encrypted_blob != p2.encrypted_blob
    assert p1.encrypted_blob[:12] != p2.encrypted_blob[:12]
