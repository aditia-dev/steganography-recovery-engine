"""Modul 4: Orkestrator End-to-End Mesin Pemulihan Kredensial Passwordless.

Menghubungkan Modul 1 (Structured Token & Anti-Replay), Modul 2 (AES-256-GCM
+ Reed-Solomon), dan Modul 3 (Adaptive Hybrid DWT-DCT Steganography) beserta
pencatatan waktu komputasi (T_embed, T_recover) dan klasifikasi status
keputusan sesuai diagram alir validasi server.
"""

from __future__ import annotations

import hmac
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from src.config import DEFAULT_CONFIG, EngineConfig, RSProfile
from src.crypto_ecc import (
    AuthenticationTagError,
    CryptoECCModule,
    ProtectedPayload,
    ReedSolomonDecodeError,
    build_aad,
    generate_recovery_key,
)
from src.stego_dwtdct import AdaptiveDWTDCTStego, StegoError, StegoKey
from src.token_builder import (
    NonceStore,
    RecoveryToken,
    TokenBuilder,
    TokenExpiredError,
    TokenNotYetValidError,
    TokenReplayError,
    TokenSchemaError,
    TokenValidator,
    hash_account_pubkey,
)

# ---------------------------------------------------------------------------
# Status Keputusan Verifikasi (Pemetaan Langsung Cabang Gambar 3.3)
# ---------------------------------------------------------------------------

class RecoveryStatus(str, Enum):
    """Klasifikasi hasil akhir prosedur pemulihan akun."""

    SUCCESS = "SUCCESS"
    DETECTED_FAILURE = "DETECTED_FAILURE"            # Sindrom RS > t (Citra Rusak Total)
    REJECTED_TAMPERING = "REJECTED_TAMPERING"        # Tag AES-256-GCM gagal (Manipulasi Bit)
    REJECTED_REPLAY = "REJECTED_REPLAY"              # Nonce duplikat (Replay Attack)
    REJECTED_EXPIRED = "REJECTED_EXPIRED"            # Token kadaluarsa / belum berlaku
    REJECTED_INVALID_TOKEN = "REJECTED_INVALID_TOKEN"  # Skema rusak / pubkey ID tidak cocok
    REJECTED_INVALID_IMAGE = "REJECTED_INVALID_IMAGE"  # Format / dimensi citra tidak valid
    ACCOUNT_NOT_FOUND = "ACCOUNT_NOT_FOUND"          # Identifier akun tidak terdaftar


# ---------------------------------------------------------------------------
# Struktur Data Server & Hasil Siklus Hidup
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccountRecord:
    """Catatan metadata pemulihan per pengguna yang disimpan di basis data server."""

    user_id: str
    account_pubkey_bytes: bytes
    account_pubkey_id: str
    recovery_key: bytes         # Kunci simetris K_rec (256-bit)
    stego_key: StegoKey         # Seed interleaving + bitmask koordinat blok
    rs_nsym: int                # Profil paritas Reed-Solomon (2t)
    encrypted_len: int          # Panjang byte IV || C || T
    protocol_version: int


class AccountStore:
    """Simulasi penyimpanan basis data akun server (in-memory)."""

    def __init__(self) -> None:
        self._records: dict[str, AccountRecord] = {}

    def save(self, record: AccountRecord) -> None:
        self._records[record.user_id] = record

    def get(self, user_id: str) -> AccountRecord|None:
        return self._records.get(user_id)

    def delete(self, user_id: str) -> bool:
        return self._records.pop(user_id, None) is not None

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True)
class EnrollmentResult:
    """Keluaran fase pembangkitan dan penyisipan berkas pemulihan akun."""

    user_id: str
    token: RecoveryToken
    stego_image: NDArray[np.uint8]
    account_record: AccountRecord
    protected_payload: ProtectedPayload  # Referensi evaluasi raw BER & post-RS BER
    embed_time_ms: float


@dataclass(frozen=True)
class RecoveryOutcome:
    """Keluaran terstruktur fase ekstraksi, koreksi galat, dan verifikasi."""

    status: RecoveryStatus
    success: bool
    reason: str
    recover_time_ms: float
    recovered_token: RecoveryToken|None = None
    account_pubkey_bytes: bytes|None = None
    extracted_rs_bitstream: bytes|None = None
    rs_decoded_blob: bytes|None = None
    rs_corrected_symbols: tuple[int, ...]|None = None

    @property
    def total_corrected_symbols(self) -> int:
        if self.rs_corrected_symbols is None:
            return 0
        return sum(self.rs_corrected_symbols)


# Tipe fungsi hook untuk injeksi serangan kanal S7a (pra-RS) & S7b (pasca-RS)
ByteHook = Callable[[bytes], bytes]


# ---------------------------------------------------------------------------
# Kelas Utama Modul 4: PasswordlessRecoveryEngine
# ---------------------------------------------------------------------------

class PasswordlessRecoveryEngine:
    """Mesin inti protokol pemulihan kredensial passwordless."""

    def __init__(
        self,
        config: EngineConfig = DEFAULT_CONFIG,
        *,
        account_store: AccountStore|None = None,
        nonce_store: NonceStore|None = None,
    ) -> None:
        self.config = config
        self.account_store = AccountStore() if account_store is None else account_store
        self.nonce_store = NonceStore() if nonce_store is None else nonce_store

        self.token_builder = TokenBuilder(config.token)
        self.token_validator = TokenValidator(self.nonce_store, config.token)
        self.crypto_ecc = CryptoECCModule(config.crypto, config.rs)
        self.stego = AdaptiveDWTDCTStego(config.stego)

    def enroll(
        self,
        user_id: str,
        account_pubkey_bytes: bytes,
        biometric_id: str|uuid.UUID,
        cover_image: NDArray[np.uint8],
        *,
        rs_profile: RSProfile|int = DEFAULT_CONFIG.rs.default_profile,
        ttl_seconds: int|None = None,
        issued_at: int|None = None,
        recovery_key: bytes|None = None,
        stego_seed: bytes|None = None,
        iv: bytes|None = None,
    ) -> EnrollmentResult:
        """Membentuk token, mengamankan (AEAD + RS), dan menyisipkan ke cover image."""
        clean_uid = user_id.strip() if isinstance(user_id, str) else ""
        if not clean_uid:
            raise ValueError("user_id tidak boleh kosong.")

        t_start = time.perf_counter()

        # 1. Modul 1: Bangun token JSON terstruktur & kanonikal
        token = self.token_builder.build(
            account_pubkey_bytes=account_pubkey_bytes,
            biometric_id=biometric_id,
            ttl_seconds=ttl_seconds,
            issued_at=issued_at,
        )
        plaintext_json = token.to_canonical_json_bytes()

        # 2. Modul 2: Enkripsi AES-256-GCM (dengan AAD pengikat akun) + Reed-Solomon
        k_rec = (
            generate_recovery_key(self.config.crypto)
            if recovery_key is None
            else bytes(recovery_key)
        )
        aad = build_aad(clean_uid, token.version, self.config.crypto)
        protected = self.crypto_ecc.protect(
            plaintext=plaintext_json,
            key=k_rec,
            aad=aad,
            profile=rs_profile,
            iv=iv,
        )

        # 3. Modul 3: Penyisipan steganografi hibrida adaptif DWT-DCT + Scalar QIM
        embed_res = self.stego.embed(
            cover_image=cover_image,
            payload_bytes=protected.rs_bitstream,
            seed=stego_seed,
        )

        embed_time_ms = (time.perf_counter() - t_start) * 1000.0

        # 4. Simpan catatan metadata pemulihan di sisi server
        record = AccountRecord(
            user_id=clean_uid,
            account_pubkey_bytes=bytes(account_pubkey_bytes),
            account_pubkey_id=hash_account_pubkey(account_pubkey_bytes),
            recovery_key=k_rec,
            stego_key=embed_res.stego_key,
            rs_nsym=protected.rs_nsym,
            encrypted_len=protected.encrypted_len,
            protocol_version=token.version,
        )
        self.account_store.save(record)

        return EnrollmentResult(
            user_id=clean_uid,
            token=token,
            stego_image=embed_res.stego_image,
            account_record=record,
            protected_payload=protected,
            embed_time_ms=embed_time_ms,
        )

    def recover(
        self,
        user_id: str,
        stego_image: NDArray[np.uint8],
        *,
        now: int|None = None,
        consume_nonce: bool = True,
        pre_rs_hook: ByteHook|None = None,
        post_rs_hook: ByteHook|None = None,
    ) -> RecoveryOutcome:
        """Menjalankan alur ekstraksi, koreksi RS, validasi tag GCM, dan anti-replay."""
        t_start = time.perf_counter()
        hook_overhead_sec = 0.0

        def _elapsed_ms() -> float:
            return max((time.perf_counter() - t_start - hook_overhead_sec) * 1000.0, 0.0)

        # Langkah a: Ambil kunci pemulihan K_rec & StegoKey berdasarkan identifier akun
        clean_uid = user_id.strip() if isinstance(user_id, str) else ""
        record = self.account_store.get(clean_uid)
        if record is None:
            return RecoveryOutcome(
                status=RecoveryStatus.ACCOUNT_NOT_FOUND,
                success=False,
                reason=f"Akun '{clean_uid}' tidak ditemukan di basis data server.",
                recover_time_ms=_elapsed_ms(),
            )

        # Langkah b & c: Validasi berkas citra & ekstraksi bit adaptif DWT-DCT
        try:
            extracted_stream = self.stego.extract(stego_image, record.stego_key)
        except StegoError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_INVALID_IMAGE,
                success=False,
                reason=f"Validasi/ekstraksi citra stego gagal: {exc}",
                recover_time_ms=_elapsed_ms(),
            )

        # Hook opsional untuk skenario uji S7a (random bit-flipping sebelum RS decoding)
        if pre_rs_hook is not None:
            t_hook = time.perf_counter()
            extracted_stream = bytes(pre_rs_hook(extracted_stream))
            hook_overhead_sec += time.perf_counter() - t_hook

        # Langkah d: Penguraian & koreksi kesalahan sindrom Reed-Solomon
        try:
            rs_result = self.crypto_ecc.decode_ecc_only(
                extracted_stream,
                encrypted_len=record.encrypted_len,
                nsym=record.rs_nsym,
            )
        except ReedSolomonDecodeError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.DETECTED_FAILURE,
                success=False,
                reason=f"Pemulihan gagal terdeteksi (citra rusak melampaui kapasitas RS): {exc}",
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
            )

        encrypted_blob = rs_result.encrypted_blob

        # Hook opsional untuk skenario uji S7b (manipulasi ciphertext pasca-RS sebelum GCM)
        if post_rs_hook is not None:
            t_hook = time.perf_counter()
            encrypted_blob = bytes(post_rs_hook(encrypted_blob))
            hook_overhead_sec += time.perf_counter() - t_hook

        # Langkah e: Dekripsi AES-256-GCM & verifikasi tag otentikasi 128-bit
        aad = build_aad(record.user_id, record.protocol_version, self.config.crypto)
        try:
            plaintext_json = self.crypto_ecc.decrypt_only(
                encrypted_blob,
                record.recovery_key,
                aad,
            )
        except AuthenticationTagError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_TAMPERING,
                success=False,
                reason=f"Token ditolak (manipulasi bit / tag GCM tidak valid): {exc}",
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )

        # Deserialisasi JSON kanonikal & verifikasi ikatan kunci publik akun
        try:
            token = RecoveryToken.from_canonical_json_bytes(
                plaintext_json,
                config=self.config.token,
            )
        except TokenSchemaError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_INVALID_TOKEN,
                success=False,
                reason=f"Struktur token hasil dekripsi tidak valid: {exc}",
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )

        if not hmac.compare_digest(token.account_pubkey_id, record.account_pubkey_id):
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_INVALID_TOKEN,
                success=False,
                reason="account_pubkey_id pada token tidak cocok dengan kunci publik akun terdaftar.",
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )

        # Langkah f: Verifikasi jendela temporal (timestamp/expiry) & anti-replay (nonce)
        try:
            self.token_validator.validate(token, now=now, consume_nonce=consume_nonce)
        except TokenReplayError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_REPLAY,
                success=False,
                reason=str(exc),
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )
        except (TokenExpiredError, TokenNotYetValidError) as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_EXPIRED,
                success=False,
                reason=str(exc),
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )
        except TokenSchemaError as exc:
            return RecoveryOutcome(
                status=RecoveryStatus.REJECTED_INVALID_TOKEN,
                success=False,
                reason=str(exc),
                recover_time_ms=_elapsed_ms(),
                extracted_rs_bitstream=extracted_stream,
                rs_decoded_blob=encrypted_blob,
                rs_corrected_symbols=rs_result.corrected_symbols_per_block,
            )

        # Langkah g: Seluruh validasi lolos -> kembalikan kredensial pemulihan
        return RecoveryOutcome(
            status=RecoveryStatus.SUCCESS,
            success=True,
            reason="Pemulihan akun berhasil: RS, tag AES-256-GCM, temporal, dan anti-replay valid.",
            recover_time_ms=_elapsed_ms(),
            recovered_token=token,
            account_pubkey_bytes=record.account_pubkey_bytes,
            extracted_rs_bitstream=extracted_stream,
            rs_decoded_blob=encrypted_blob,
            rs_corrected_symbols=rs_result.corrected_symbols_per_block,
        )


if __name__ == "__main__":
    from skimage.data import camera

    from src.token_builder import generate_simulated_biometric_uuid

    cover = camera()
    pubkey = b"SIMULATED-RSA-2048-PUBLIC-KEY-DER-BYTES" * 8
    bio_uuid = generate_simulated_biometric_uuid()

    engine = PasswordlessRecoveryEngine()
    print("=== Verifikasi Modul 4: End-to-End Recovery Engine ===")

    for prof in DEFAULT_CONFIG.rs.profiles:
        uid = f"user_{prof.name.lower()}"
        enroll_res = engine.enroll(uid, pubkey, bio_uuid, cover, rs_profile=prof)
        outcome = engine.recover(uid, enroll_res.stego_image)
        replay_outcome = engine.recover(uid, enroll_res.stego_image)

        total_ms = enroll_res.embed_time_ms + outcome.recover_time_ms
        print(
            f"Profil {prof.name:<6} | Status1={outcome.status.value:<7} | "
            f"Replay={replay_outcome.status.value:<15} | "
            f"T_embed={enroll_res.embed_time_ms:5.1f} ms | "
            f"T_recover={outcome.recover_time_ms:5.1f} ms | "
            f"Total={total_ms:5.1f} ms (<=1600 ms)"
        )

"""
== Engineering Remarks ==
1. Pemisahan hook_overhead_sec pada kalkulasi waktu:
    Saat skenario S7a/S7b menyuntikkan gangguan melalui pre_rs_hook atau post_rs_hook, waktu eksekusi fungsi hook tersebut dikurangkan otomatis dari recover_time_ms. Dengan demikian, metrik efisiensi komputasi $overline{T}_{recover}$ pada eksperimen Bab IV tetap murni mencerminkan kinerja protokol tanpa terkontaminasi waktu simulasi serangan.
2. Parameter consume_nonce: bool = True:
    Pada simulasi batch eksperimen nanti, satu stego-image hasil enroll() akan diuji berulang kali terhadap 7 skenario serangan (S1–S7). Opsi consume_nonce=False memungkinkan kita menguji seluruh S1–S7 pada stego-image yang sama tanpa terblokir oleh replay check, sementara pengujian fungsional anti-replay tetap dijalankan dengan consume_nonce=True.
3. Perbandingan constant-time (hmac.compare_digest):
    Pengecekan kecocokan account_pubkey_id memakai perbandingan waktu konstan sebagai kebiasaan rekayasa keamanan yang baik (side-channel hygiene), sementara seluruh status kegagalan dikemas ke dalam RecoveryStatus bertipe str, Enum agar langsung rapi saat diekspor ke kolom CSV pandas di tahap eksperimen.
"""
