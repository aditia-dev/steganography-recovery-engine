"""Modul 1: Pembentukan, Serialisasi Kanonikal, dan Validasi Recovery Token.

Mengimplementasikan struktur JSON terstruktur dengan atribut version,
account_pubkey_id, bio_id_hash, timestamp, nonce, dan expiry_time serta
validasi temporal dan anti-replay berbasis riwayat nonce.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any

from src.config import DEFAULT_CONFIG, TokenConfig

# ---------------------------------------------------------------------------
# Hierarki Exception Eksplisit (memudahkan klasifikasi kegagalan di Modul 4)
# ---------------------------------------------------------------------------

class TokenError(Exception):
    """Base exception untuk seluruh kegagalan pada Modul 1."""


class TokenSchemaError(TokenError):
    """Format JSON, tipe data, panjang hex, atau versi token tidak valid."""


class TokenExpiredError(TokenError):
    """Token telah melewati batas expiry_time."""


class TokenNotYetValidError(TokenError):
    """Timestamp token berada di masa depan melebihi toleransi clock skew."""


class TokenReplayError(TokenError):
    """Nonce token sudah pernah digunakan sebelumnya (indikasi replay attack)."""


# ---------------------------------------------------------------------------
# Fungsi Utilitas Hashing & Validasi Primitif
# ---------------------------------------------------------------------------

def _is_strict_int(value: Any) -> bool:
    """Memastikan nilai bertipe int murni (menolak bool yang merupakan subclass int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_hex_string(value: Any, expected_bytes: int, field_name: str) -> str:
    """Memvalidasi string heksadesimal lowercase dengan panjang byte eksak."""
    if not isinstance(value, str):
        raise TokenSchemaError(f"Field '{field_name}' harus bertipe string hex.")
    expected_len = expected_bytes * 2
    if len(value) != expected_len:
        raise TokenSchemaError(
            f"Field '{field_name}' harus sepanjang {expected_len} karakter hex "
            f"({expected_bytes} byte), diterima {len(value)} karakter."
        )
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise TokenSchemaError(f"Field '{field_name}' bukan heksadesimal valid.") from exc
    if value != value.lower():
        raise TokenSchemaError(f"Field '{field_name}' harus menggunakan format hex lowercase kanonikal.")
    return value


def hash_account_pubkey(public_key_bytes: bytes) -> str:
    """Menghasilkan fingerprint SHA-256 (64 hex) dari kunci publik RSA-2048 akun."""
    if not isinstance(public_key_bytes, (bytes, bytearray)) or len(public_key_bytes) == 0:
        raise ValueError("public_key_bytes harus berupa bytes non-kosong.")
    return hashlib.sha256(public_key_bytes).hexdigest()


def hash_biometric_id(biometric_id: str | uuid.UUID) -> str:
    """Menghasilkan bio_id_hash SHA-256 (64 hex) dari UUID simulasi Typing ID."""
    raw = str(biometric_id).strip()
    if not raw:
        raise ValueError("biometric_id tidak boleh kosong.")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_simulated_biometric_uuid() -> str:
    """Membangkitkan UUID v4 acak sebagai representasi sintesis Typing ID."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Struktur Data Token Pemulihan
# ---------------------------------------------------------------------------

EXPECTED_TOKEN_FIELDS = frozenset({
    "version",
    "account_pubkey_id",
    "bio_id_hash",
    "timestamp",
    "nonce",
    "expiry_time",
})


@dataclass(frozen=True)
class RecoveryToken:
    """Representasi terstruktur token pemulihan akun passwordless (Tabel 3.2)."""

    version: int
    account_pubkey_id: str
    bio_id_hash: str
    timestamp: int
    nonce: str
    expiry_time: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or not (1 <= self.version <= 255):
            raise TokenSchemaError("Field 'version' harus berupa integer 1..255.")
        if not _is_strict_int(self.timestamp) or self.timestamp < 0:
            raise TokenSchemaError("Field 'timestamp' harus berupa Unix epoch integer >= 0.")
        if not _is_strict_int(self.expiry_time) or self.expiry_time <= self.timestamp:
            raise TokenSchemaError("Field 'expiry_time' harus integer dan lebih besar dari 'timestamp'.")

        # Validasi panjang default (32B pubkey hash, 32B bio hash, 16B nonce)
        _validate_hex_string(self.account_pubkey_id, 32, "account_pubkey_id")
        _validate_hex_string(self.bio_id_hash, 32, "bio_id_hash")
        _validate_hex_string(self.nonce, 16, "nonce")

    def to_dict(self) -> dict[str, int | str]:
        """Mengonversi token ke dictionary dengan nama field sesuai spesifikasi."""
        return {
            "version": self.version,
            "account_pubkey_id": self.account_pubkey_id,
            "bio_id_hash": self.bio_id_hash,
            "timestamp": self.timestamp,
            "nonce": self.nonce,
            "expiry_time": self.expiry_time,
        }

    def to_canonical_json_bytes(self) -> bytes:
        """Serialisasi ke string JSON kanonikal UTF-8 (ringkas & deterministik)."""
        canonical_str = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return canonical_str.encode("utf-8")

    @classmethod
    def from_canonical_json_bytes(
        cls,
        raw_bytes: bytes,
        config: TokenConfig = DEFAULT_CONFIG.token,
    ) -> RecoveryToken:
        """Deserialisasi JSON bytes menjadi RecoveryToken dengan validasi ketat."""
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise TokenSchemaError("Payload deserialisasi harus bertipe bytes.")
        try:
            decoded = raw_bytes.decode("utf-8")
            obj = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TokenSchemaError(f"Payload bukan JSON UTF-8 valid: {exc}") from exc

        if not isinstance(obj, dict):
            raise TokenSchemaError("Root payload JSON harus berupa object.")

        keys = set(obj.keys())
        if keys != EXPECTED_TOKEN_FIELDS:
            missing = sorted(EXPECTED_TOKEN_FIELDS - keys)
            extra = sorted(keys - EXPECTED_TOKEN_FIELDS)
            raise TokenSchemaError(
                f"Skema field token tidak sesuai (missing={missing}, extra={extra})."
            )

        _validate_hex_string(obj["account_pubkey_id"], config.account_pubkey_id_bytes, "account_pubkey_id")
        _validate_hex_string(obj["bio_id_hash"], config.bio_id_hash_bytes, "bio_id_hash")
        _validate_hex_string(obj["nonce"], config.nonce_bytes, "nonce")

        token = cls(
            version=obj["version"],
            account_pubkey_id=obj["account_pubkey_id"],
            bio_id_hash=obj["bio_id_hash"],
            timestamp=obj["timestamp"],
            nonce=obj["nonce"],
            expiry_time=obj["expiry_time"],
        )

        if token.version != config.protocol_version:
            raise TokenSchemaError(
                f"Versi token tidak didukung: {token.version} (ekspektasi {config.protocol_version})."
            )
        return token


# ---------------------------------------------------------------------------
# Pembangun Token & Penyimpanan Anti-Replay
# ---------------------------------------------------------------------------

class TokenBuilder:
    """Factory pembuat Structured Recovery Token berdasarkan TokenConfig."""

    def __init__(self, config: TokenConfig = DEFAULT_CONFIG.token) -> None:
        self.config = config

    def build(
        self,
        account_pubkey_bytes: bytes,
        biometric_id: str | uuid.UUID,
        *,
        ttl_seconds: int | None = None,
        issued_at: int | None = None,
        nonce_hex: str | None = None,
    ) -> RecoveryToken:
        """Membentuk RecoveryToken baru dengan hashing SHA-256 dan CSPRNG nonce."""
        ttl = self.config.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if not _is_strict_int(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds harus berupa integer positif.")

        now = int(time.time()) if issued_at is None else issued_at
        nonce = secrets.token_hex(self.config.nonce_bytes) if nonce_hex is None else nonce_hex

        return RecoveryToken(
            version=self.config.protocol_version,
            account_pubkey_id=hash_account_pubkey(account_pubkey_bytes),
            bio_id_hash=hash_biometric_id(biometric_id),
            timestamp=now,
            nonce=nonce,
            expiry_time=now + ttl,
        )


class NonceStore:
    """Penyimpanan riwayat nonce di sisi server untuk mencegah replay attack.

    Menyimpan pasangan {nonce: expiry_time} sehingga entri kadaluarsa dapat
    dibersihkan secara periodik tanpa pertumbuhan memori tak terbatas.
    """

    def __init__(self) -> None:
        self._consumed: dict[str, int] = {}

    def is_used(self, nonce: str) -> bool:
        return nonce in self._consumed

    def mark_used(self, nonce: str, expiry_time: int) -> None:
        self._consumed[nonce] = expiry_time

    def prune_expired(self, now: int | None = None, clock_skew_seconds: int = 0) -> int:
        """Menghapus nonce yang masa berlakunya sudah lewat agar memori tetap hemat."""
        current = int(time.time()) if now is None else now
        cutoff = current - clock_skew_seconds
        expired_keys = [n for n, exp in self._consumed.items() if exp < cutoff]
        for key in expired_keys:
            del self._consumed[key]
        return len(expired_keys)

    def __len__(self) -> int:
        return len(self._consumed)


class TokenValidator:
    """Validator temporal (timestamp/expiry) dan anti-replay (nonce) sisi server."""

    def __init__(
        self,
        nonce_store: NonceStore | None = None,
        config: TokenConfig = DEFAULT_CONFIG.token,
    ) -> None:
        self.config = config
        self.nonce_store = NonceStore() if nonce_store is None else nonce_store

    def validate(
        self,
        token: RecoveryToken,
        *,
        now: int | None = None,
        consume_nonce: bool = True,
    ) -> None:
        """Memverifikasi versi, jendela waktu berlaku, dan keunikan nonce token."""
        if token.version != self.config.protocol_version:
            raise TokenSchemaError(
                f"Versi protokol token {token.version} tidak cocok dengan {self.config.protocol_version}."
            )

        current = int(time.time()) if now is None else now

        # 1. Cek apakah token berasal dari masa depan melebihi toleransi clock skew
        if current < token.timestamp - self.config.clock_skew_seconds:
            raise TokenNotYetValidError(
                f"Token belum berlaku (timestamp={token.timestamp}, now={current})."
            )

        # 2. Cek apakah token telah kadaluarsa
        if current > token.expiry_time:
            raise TokenExpiredError(
                f"Token telah kadaluarsa pada {token.expiry_time} (now={current})."
            )

        # 3. Cek anti-replay pada riwayat nonce
        if self.nonce_store.is_used(token.nonce):
            raise TokenReplayError(
                f"Replay attack terdeteksi: nonce '{token.nonce}' sudah pernah dieksekusi."
            )

        # 4. Tandai nonce telah dipakai setelah seluruh validasi lolos
        if consume_nonce:
            self.nonce_store.mark_used(token.nonce, token.expiry_time)


if __name__ == "__main__":
    builder = TokenBuilder()
    validator = TokenValidator()

    sim_pubkey = b"SIMULATED-RSA-2048-PUBLIC-KEY-DER-BYTES" * 8
    sim_bio_uuid = generate_simulated_biometric_uuid()

    token = builder.build(sim_pubkey, sim_bio_uuid)
    payload_bytes = token.to_canonical_json_bytes()

    print("=== Verifikasi Modul 1: Structured Recovery Token ===")
    print(f"Simulasi Typing UUID : {sim_bio_uuid}")
    print(f"Ukuran JSON Kanonikal: {len(payload_bytes)} bytes")
    print(f"Payload JSON         :\n{payload_bytes.decode('utf-8')}")

    restored = RecoveryToken.from_canonical_json_bytes(payload_bytes)
    validator.validate(restored)
    print("Validasi pertama     : SUKSES (token sah & nonce dicatat)")

"""
== Engineering Remarks ==
1. Penanganan edge case bool vs int di Python:
    Di Python, isinstance(True, int) bernilai True. Jika deserialisasi JSON tidak memakai _is_strict_int(), payload manipulatif seperti {"version": true} akan lolos menjadi 1. Penjagaan ini menutup celah type confusion sejak lapisan parser.
2. Mengapa NonceStore menyimpan {nonce: expiry_time} bukan sekadar set?:
    Pada server produksi maupun simulasi batch skala besar, menyimpan set nonce selamanya menyebabkan memori membengkak (unbounded memory growth). Karena token yang sudah melewati expiry_time otomatis ditolak oleh pengecekan temporal, prune_expired() dapat menghapus nonce lama secara aman tanpa melemahkan proteksi anti-replay.
3. Kompatibilitas penuh dengan Modul 4:
    Pemisahan exception (TokenSchemaError, TokenExpiredError, TokenNotYetValidError, TokenReplayError) memungkinkan mesin utama nanti mencatat alasan penolakan secara spesifik pada laporan pengujian Bab IV.
"""
