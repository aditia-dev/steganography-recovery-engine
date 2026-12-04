"""Modul 2: Kriptografi Terotentikasi (AES-256-GCM) & Reed-Solomon ECC.

Menangani enkripsi AEAD dengan pengikat konteks AAD (user_id|version),
pemecahan blok seimbang (balanced chunking), pengkodean/penguraian
Reed-Solomon pada GF(2^8), serta pemisahan kegagalan yang jelas antara
detected failure (RS) dan tampering/miscorrection (GCM tag).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from reedsolo import ReedSolomonError, RSCodec

from src.config import DEFAULT_CONFIG, CryptoConfig, ReedSolomonConfig, RSProfile

# ---------------------------------------------------------------------------
# Hierarki Exception Eksplisit untuk Jalur Keputusan Modul 4 (Gambar 3.3)
# ---------------------------------------------------------------------------

class CryptoECCError(Exception):
    """Base exception untuk seluruh kegagalan pada Modul 2."""


class ReedSolomonDecodeError(CryptoECCError):
    """Kerusakan simbol melampaui kapasitas koreksi t -> Detected Failure."""


class AuthenticationTagError(CryptoECCError):
    """Tag AES-256-GCM tidak valid -> Indikasi tampering, salah kunci/AAD, atau RS miscorrection."""


# ---------------------------------------------------------------------------
# Utilitas Kunci, AAD, dan Balanced Chunking
# ---------------------------------------------------------------------------

def generate_recovery_key(config: CryptoConfig = DEFAULT_CONFIG.crypto) -> bytes:
    """Membangkitkan kunci pemulihan simetris K_rec (256-bit) via CSPRNG OS."""
    return os.urandom(config.key_bytes)


def build_aad(
    user_id: str,
    version: int,
    config: CryptoConfig = DEFAULT_CONFIG.crypto,
) -> bytes:
    """Membentuk Additional Authenticated Data pengikat akun dan versi protokol."""
    clean_uid = user_id.strip() if isinstance(user_id, str) else ""
    if not clean_uid:
        raise ValueError("user_id untuk AAD tidak boleh kosong.")
    if not isinstance(version, int) or isinstance(version, bool) or not (1 <= version <= 255):
        raise ValueError("version untuk AAD harus integer 1..255.")
    return f"{clean_uid}{config.aad_separator}v{version}".encode("utf-8")


def compute_balanced_chunk_sizes(
    data_len: int,
    nsym: int,
    max_block_size: int = 255,
) -> tuple[int, ...]:
    """Membagi data_len menjadi blok-blok seimbang agar tiap blok memenuhi k + 2t <= 255."""
    if data_len <= 0:
        raise ValueError("data_len harus lebih besar dari 0.")
    if nsym % 2 != 0 or not (2 <= nsym < max_block_size):
        raise ValueError(f"Jumlah simbol paritas nsym={nsym} tidak valid untuk GF(2^8).")

    max_k = max_block_size - nsym
    num_blocks = math.ceil(data_len / max_k)
    base_size, remainder = divmod(data_len, num_blocks)

    # Distribusi sisa byte secara merata (selisih antar blok maksimal 1 byte)
    return tuple(base_size + (1 if idx < remainder else 0) for idx in range(num_blocks))


# ---------------------------------------------------------------------------
# Struktur Data Hasil Encoding & Decoding
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProtectedPayload:
    """Keluaran Modul 2 yang siap disisipkan oleh Modul 3 (DWT-DCT)."""

    rs_bitstream: bytes                    # Gabungan seluruh blok RS terkodekan
    encrypted_blob: bytes                  # IV || C || T (acuan evaluasi post-RS BER)
    rs_nsym: int                           # Jumlah simbol paritas 2t
    encrypted_len: int                     # Panjang byte IV || C || T
    block_data_sizes: tuple[int, ...]      # Ukuran k per blok sebelum RS
    block_encoded_sizes: tuple[int, ...]   # Ukuran n = k + 2t per blok pasca-RS

    @property
    def num_blocks(self) -> int:
        return len(self.block_encoded_sizes)

    @property
    def total_bytes(self) -> int:
        return len(self.rs_bitstream)

    @property
    def total_bits(self) -> int:
        return len(self.rs_bitstream) * 8


@dataclass(frozen=True)
class RSDecodeResult:
    """Hasil penguraian Reed-Solomon beserta statistik simbol yang diperbaiki."""

    encrypted_blob: bytes
    corrected_symbols_per_block: tuple[int, ...]

    @property
    def total_corrected_symbols(self) -> int:
        return sum(self.corrected_symbols_per_block)


# ---------------------------------------------------------------------------
# Komponen Inti: AEAD AES-256-GCM & Reed-Solomon GF(2^8)
# ---------------------------------------------------------------------------

class AEADCipher:
    """Enkripsi dan dekripsi terotentikasi AES-256-GCM dengan format IV || C || T."""

    def __init__(self, config: CryptoConfig = DEFAULT_CONFIG.crypto) -> None:
        self.config = config

    def _validate_key(self, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) != self.config.key_bytes:
            raise ValueError(f"Kunci AES-256-GCM harus tepat {self.config.key_bytes} byte.")

    def encrypt(
        self,
        plaintext: bytes,
        key: bytes,
        aad: bytes,
        *,
        iv: bytes|None = None,
    ) -> bytes:
        """Mengenkripsi plaintext menjadi gabungan biner IV || Ciphertext || Tag."""
        self._validate_key(key)
        if not isinstance(plaintext, (bytes, bytearray)) or len(plaintext) == 0:
            raise ValueError("plaintext harus berupa bytes non-kosong.")

        nonce_iv = os.urandom(self.config.iv_bytes) if iv is None else bytes(iv)
        if len(nonce_iv) != self.config.iv_bytes:
            raise ValueError(f"IV AES-GCM harus tepat {self.config.iv_bytes} byte.")

        aesgcm = AESGCM(bytes(key))
        # cryptography AESGCM.encrypt mengembalikan (ciphertext || 16-byte tag)
        ct_and_tag = aesgcm.encrypt(nonce_iv, bytes(plaintext), bytes(aad))
        return nonce_iv + ct_and_tag

    def decrypt(self, encrypted_blob: bytes, key: bytes, aad: bytes) -> bytes:
        """Memverifikasi tag 128-bit GCM dan mendekripsi IV || Ciphertext || Tag."""
        self._validate_key(key)
        min_size = self.config.iv_bytes + self.config.tag_bytes + 1
        if not isinstance(encrypted_blob, (bytes, bytearray)) or len(encrypted_blob) < min_size:
            raise AuthenticationTagError(
                f"Ukuran blob terenkripsi ({len(encrypted_blob)} B) di bawah batas minimum ({min_size} B)."
            )

        blob = bytes(encrypted_blob)
        nonce_iv = blob[: self.config.iv_bytes]
        ct_and_tag = blob[self.config.iv_bytes :]

        aesgcm = AESGCM(bytes(key))
        try:
            return aesgcm.decrypt(nonce_iv, ct_and_tag, bytes(aad))
        except InvalidTag as exc:
            raise AuthenticationTagError(
                "Verifikasi tag AES-256-GCM gagal: data termanipulasi, kunci/AAD salah, atau korup."
            ) from exc


class ReedSolomonCodec:
    """Pengkode dan pengurai Reed-Solomon GF(2^8) berbasis balanced chunking."""

    def __init__(self, config: ReedSolomonConfig = DEFAULT_CONFIG.rs) -> None:
        self.config = config

    def encode(
        self,
        data: bytes,
        nsym: RSProfile|int = DEFAULT_CONFIG.rs.default_profile,
    ) -> tuple[bytes, tuple[int, ...], tuple[int, ...]]:
        """Memecah data secara seimbang lalu menambahkan 2t simbol paritas ke tiap blok."""
        nsym_int = int(nsym)
        data_bytes = bytes(data)
        chunk_sizes = compute_balanced_chunk_sizes(
            len(data_bytes),
            nsym_int,
            max_block_size=self.config.max_block_size,
        )

        codec = RSCodec(nsym=nsym_int, nsize=self.config.max_block_size)
        encoded_blocks = []
        encoded_sizes = []

        offset = 0
        for size in chunk_sizes:
            chunk = data_bytes[offset : offset + size]
            offset += size
            codeword = bytes(codec.encode(chunk))
            encoded_blocks.append(codeword)
            encoded_sizes.append(len(codeword))

        return b"".join(encoded_blocks), chunk_sizes, tuple(encoded_sizes)

    def decode(
        self,
        rs_bitstream: bytes,
        *,
        encrypted_len: int,
        nsym: RSProfile|int,
    ) -> RSDecodeResult:
        """Mengurai aliran bit RS blok demi blok dan menghitung jumlah simbol terkoreksi."""
        nsym_int = int(nsym)
        chunk_sizes = compute_balanced_chunk_sizes(
            encrypted_len,
            nsym_int,
            max_block_size=self.config.max_block_size,
        )
        encoded_sizes = tuple(k + nsym_int for k in chunk_sizes)
        expected_total = sum(encoded_sizes)

        stream = bytes(rs_bitstream)
        if len(stream) != expected_total:
            raise ReedSolomonDecodeError(
                f"Panjang bitstream RS tidak sesuai: diterima {len(stream)} B, "
                f"ekspektasi {expected_total} B."
            )

        codec = RSCodec(nsym=nsym_int, nsize=self.config.max_block_size)
        recovered_chunks = []
        corrected_counts = []

        offset = 0
        for block_idx, enc_size in enumerate(encoded_sizes):
            block = stream[offset : offset + enc_size]
            offset += enc_size
            try:
                decoded_msg, _decoded_full, errata_pos = codec.decode(block)
            except ReedSolomonError as exc:
                raise ReedSolomonDecodeError(
                    f"Koreksi Reed-Solomon gagal pada blok ke-{block_idx} "
                    f"(galat melebihi kapasitas t={nsym_int // 2} simbol): {exc}"
                ) from exc

            recovered_chunks.append(bytes(decoded_msg))
            corrected_counts.append(len(errata_pos))

        return RSDecodeResult(
            encrypted_blob=b"".join(recovered_chunks),
            corrected_symbols_per_block=tuple(corrected_counts),
        )


# ---------------------------------------------------------------------------
# Facade Terpadu Modul 2
# ---------------------------------------------------------------------------

class CryptoECCModule:
    """Antarmuka terpadu Modul 2 (AES-256-GCM + Reed-Solomon Balanced Chunking)."""

    def __init__(
        self,
        crypto_config: CryptoConfig = DEFAULT_CONFIG.crypto,
        rs_config: ReedSolomonConfig = DEFAULT_CONFIG.rs,
    ) -> None:
        self.cipher = AEADCipher(crypto_config)
        self.rs_codec = ReedSolomonCodec(rs_config)

    def protect(
        self,
        plaintext: bytes,
        key: bytes,
        aad: bytes,
        *,
        profile: RSProfile|int = DEFAULT_CONFIG.rs.default_profile,
        iv: bytes|None = None,
    ) -> ProtectedPayload:
        """Tahap Pengamanan: Plaintext JSON -> AES-256-GCM -> Balanced RS Encoding."""
        nsym = int(profile)
        encrypted_blob = self.cipher.encrypt(plaintext, key, aad, iv=iv)
        rs_stream, data_sizes, encoded_sizes = self.rs_codec.encode(encrypted_blob, nsym=nsym)

        return ProtectedPayload(
            rs_bitstream=rs_stream,
            encrypted_blob=encrypted_blob,
            rs_nsym=nsym,
            encrypted_len=len(encrypted_blob),
            block_data_sizes=data_sizes,
            block_encoded_sizes=encoded_sizes,
        )

    def decode_ecc_only(
        self,
        rs_bitstream: bytes,
        *,
        encrypted_len: int,
        nsym: RSProfile|int,
    ) -> RSDecodeResult:
        """Menjalankan dekoding RS saja (berguna untuk kalkulasi BER pasca-RS & uji S7b)."""
        return self.rs_codec.decode(rs_bitstream, encrypted_len=encrypted_len, nsym=nsym)

    def decrypt_only(self, encrypted_blob: bytes, key: bytes, aad: bytes) -> bytes:
        """Menjalankan dekripsi & validasi tag AES-256-GCM saja."""
        return self.cipher.decrypt(encrypted_blob, key, aad)

    def recover(
        self,
        rs_bitstream: bytes,
        key: bytes,
        aad: bytes,
        *,
        encrypted_len: int,
        nsym: RSProfile|int,
    ) -> tuple[bytes, RSDecodeResult]:
        """Tahap Pemulihan: RS Syndrome Decoding -> Verifikasi Tag & Dekripsi AES-256-GCM."""
        rs_result = self.decode_ecc_only(
            rs_bitstream,
            encrypted_len=encrypted_len,
            nsym=nsym,
        )
        plaintext = self.decrypt_only(rs_result.encrypted_blob, key, aad)
        return plaintext, rs_result


if __name__ == "__main__":
    from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid

    token = TokenBuilder().build(b"SIM-RSA-2048-PUBKEY" * 14, generate_simulated_biometric_uuid())
    plaintext = token.to_canonical_json_bytes()
    k_rec = generate_recovery_key()
    aad = build_aad("user_001", token.version)
    module = CryptoECCModule()

    print("=== Verifikasi Modul 2: AES-256-GCM + Reed-Solomon ===")
    print(f"Ukuran Plaintext JSON : {len(plaintext)} bytes")
    for prof in DEFAULT_CONFIG.rs.profiles:
        protected = module.protect(plaintext, k_rec, aad, profile=prof)
        recovered, rs_res = module.recover(
            protected.rs_bitstream,
            k_rec,
            aad,
            encrypted_len=protected.encrypted_len,
            nsym=protected.rs_nsym,
        )
        assert recovered == plaintext
        print(
            f"Profil {prof.name:<6} (2t={int(prof):>3}, t={int(prof)//2:>2}) | "
            f"Blok={protected.num_blocks} {protected.block_data_sizes} -> "
            f"Total={protected.total_bytes} B ({protected.total_bits} bits) | "
            f"Kapasitas 819 B: {'AMAN' if protected.total_bytes <= 819 else 'LEBIH'}"
        )

"""
== Engineering Remarks ==
1. Mengapa decode_ecc_only() dan decrypt_only() dipisah sebagai metode tersendiri?:
   Pada eksperimen Bab IV nanti, Anda perlu mengukur dua nilai BER: raw BER (sebelum RS) dan post-RS BER (tepat setelah RS, dengan membandingkan rs_result.encrypted_blob terhadap protected.encrypted_blob), sekaligus mensimulasikan skenario S7b (manipulasi 1 bit pada ciphertext pasca-RS untuk menguji penolakan tag GCM). Pemisahan ini membuat pengukuran metrik tidak perlu meretas internal kelas.
2. Mengapa balanced chunking penting bagi ketahanan cropping dan JPEG?:
   Jika 300 byte dipecah secara naif dengan HIGH ($k_{max}=127$), hasilnya adalah (127, 127, 46). Dua blok pertama memiliki rasio paritas $64/255 = 25{,}1%$, sedangkan blok ketiga $64/174 = 36{,}8%$—membuat dua blok pertama menjadi titik lemah (bottleneck). Dengan balanced chunking (100, 100, 100), ketiga blok seragam mendapatkan toleransi kerusakan simbol sebesar $64 / 228 = 28{,}1%$, menaikkan peluang lolos seluruh blok secara signifikan.
3. Jaminan nol silent corruption:
    Pada tes test_rs_exceeding_t_triggers_detected_failure_never_silent_corruption, kita sengaja menuntut salah satu dari (ReedSolomonDecodeError, AuthenticationTagError) karena secara teori pengkodean, bounded-distance RS decoder bisa sesekali salah mengoreksi ke codeword tetangga saat galat melampaui $t$. Kehadiran AES-256-GCM di lapis dalam menjamin kesalahan tersebut tetap tertangkap 100%.
"""
