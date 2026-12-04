"""Unit test untuk Modul 1 (Structured Recovery Token & Anti-Replay)."""

import json

import pytest

from src.token_builder import (
    NonceStore,
    RecoveryToken,
    TokenBuilder,
    TokenExpiredError,
    TokenNotYetValidError,
    TokenReplayError,
    TokenSchemaError,
    TokenValidator,
    generate_simulated_biometric_uuid,
)

SAMPLE_PUBKEY = b"RSA-2048-PUBLIC-KEY-MATERIAL-FOR-TESTING" * 7


def test_build_and_canonical_json_roundtrip() -> None:
    builder = TokenBuilder()
    bio_uuid = generate_simulated_biometric_uuid()

    token = builder.build(SAMPLE_PUBKEY, bio_uuid, issued_at=1_750_000_000, ttl_seconds=3600)
    raw = token.to_canonical_json_bytes()

    # Ukuran JSON kanonikal harus ringkas di sekitar ~266-280 byte
    assert 250 <= len(raw) <= 290
    # Identitas biometrik mentah tidak boleh muncul di payload JSON
    assert bio_uuid.encode("utf-8") not in raw

    restored = RecoveryToken.from_canonical_json_bytes(raw)
    assert restored == token


def test_canonical_json_is_deterministic_and_compact() -> None:
    builder = TokenBuilder()
    fixed_nonce = "a" * 32
    t1 = builder.build(SAMPLE_PUBKEY, "uuid-1234", issued_at=1_750_000_000, nonce_hex=fixed_nonce)
    t2 = builder.build(SAMPLE_PUBKEY, "uuid-1234", issued_at=1_750_000_000, nonce_hex=fixed_nonce)

    b1 = t1.to_canonical_json_bytes()
    b2 = t2.to_canonical_json_bytes()
    assert b1 == b2
    # Tidak boleh ada spasi tambahan pasca koma atau titik dua
    assert b": " not in b1 and b", " not in b1


def test_reject_invalid_schema_and_types() -> None:
    builder = TokenBuilder()
    token = builder.build(SAMPLE_PUBKEY, "uuid-test", issued_at=1_750_000_000)
    base_dict = token.to_dict()

    # 1. Field hilang
    missing_field = dict(base_dict)
    del missing_field["nonce"]
    with pytest.raises(TokenSchemaError):
        RecoveryToken.from_canonical_json_bytes(json.dumps(missing_field).encode())

    # 2. Field tambahan tak dikenal
    extra_field = dict(base_dict, admin=True)
    with pytest.raises(TokenSchemaError):
        RecoveryToken.from_canonical_json_bytes(json.dumps(extra_field).encode())

    # 3. Boolean menyamar sebagai integer (edge case Python)
    bool_version = dict(base_dict, version=True)
    with pytest.raises(TokenSchemaError):
        RecoveryToken.from_canonical_json_bytes(json.dumps(bool_version).encode())

    # 4. Hex non-valid pada nonce
    bad_hex = dict(base_dict, nonce="z" * 32)
    with pytest.raises(TokenSchemaError):
        RecoveryToken.from_canonical_json_bytes(json.dumps(bad_hex).encode())

    # 5. expiry_time <= timestamp
    bad_expiry = dict(base_dict, expiry_time=base_dict["timestamp"])
    with pytest.raises(TokenSchemaError):
        RecoveryToken.from_canonical_json_bytes(json.dumps(bad_expiry).encode())


def test_temporal_validation_window_and_clock_skew() -> None:
    builder = TokenBuilder()
    validator = TokenValidator()
    issued = 1_750_000_000
    token = builder.build(SAMPLE_PUBKEY, "uuid-time", issued_at=issued, ttl_seconds=600)

    # Sedikit sebelum issued namun masih dalam clock skew 30 detik -> sah
    validator.validate(token, now=issued - 20, consume_nonce=False)

    # Terlalu jauh di masa depan (melebihi clock skew) -> ditolak
    with pytest.raises(TokenNotYetValidError):
        validator.validate(token, now=issued - 60, consume_nonce=False)

    # Melewati expiry_time -> ditolak
    with pytest.raises(TokenExpiredError):
        validator.validate(token, now=issued + 601, consume_nonce=False)


def test_anti_replay_blocks_duplicate_nonce_and_prunes_expired() -> None:
    builder = TokenBuilder()
    store = NonceStore()
    validator = TokenValidator(nonce_store=store)

    issued = 1_750_000_000
    token = builder.build(SAMPLE_PUBKEY, "uuid-replay", issued_at=issued, ttl_seconds=600)

    # Eksekusi pertama harus lolos dan mencatat nonce
    validator.validate(token, now=issued + 10)
    assert len(store) == 1

    # Eksekusi kedua dengan token identik harus ditolak sebagai replay attack
    with pytest.raises(TokenReplayError):
        validator.validate(token, now=issued + 20)

    # Pembersihan nonce kadaluarsa
    removed = store.prune_expired(now=issued + 700, clock_skew_seconds=30)
    assert removed == 1
    assert len(store) == 0
