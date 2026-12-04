"""Implementasi Pembanding Baseline: Steganografi 1-LSB Statis Sekuensial (Sesame Auth).

Mereplikasi keterbatasan mekanisme pemulihan akun terdahulu (Oduguwa & Arabo, 2024):
- Muatan raw concatenated bytes (kunci publik + ID biometrik terenkripsi)
- Penyisipan 1-LSB sekuensial secara spasial linier
- Tanpa kode koreksi kesalahan (0% fault tolerance)
- Tanpa authentication tag / checksum integritas (rentan silent corruption & DoS)
- Tanpa nonce/timestamp/expiry (rentan replay attack)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.metrics import compute_ber, compute_ser

ByteHook = Callable[[bytes], bytes]


class StaticLSBStego:
    """Steganografi 1-LSB statis sekuensial dalam urutan raster pada citra 8-bit grayscale."""

    @staticmethod
    def _validate_image(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError("Citra harus berupa 2D numpy.ndarray bertipe uint8.")
        return image

    def embed(self, cover_image: NDArray[np.uint8], payload_bytes: bytes) -> NDArray[np.uint8]:
        """Menyisipkan payload secara sekuensial ke bit ke-0 piksel mulai dari indeks 0."""
        cover = self._validate_image(cover_image)
        payload = bytes(payload_bytes)
        if not payload:
            raise ValueError("payload_bytes tidak boleh kosong.")

        bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")
        if len(bits) > cover.size:
            raise ValueError(
                f"Payload ({len(bits)} bit) melebihi kapasitas 1-LSB citra ({cover.size} piksel)."
            )

        flat = cover.ravel().copy()
        flat[: len(bits)] = (flat[: len(bits)] & np.uint8(0xFE)) | bits
        return flat.reshape(cover.shape)

    def extract(self, stego_image: NDArray[np.uint8], payload_len: int) -> bytes:
        """Mengekstraksi payload_len byte secara sekuensial dari 1-LSB citra stego."""
        stego = self._validate_image(stego_image)
        num_bits = payload_len * 8
        if payload_len <= 0 or num_bits > stego.size:
            raise ValueError("payload_len tidak valid untuk dimensi citra.")

        bits = (stego.ravel()[:num_bits] & np.uint8(1)).astype(np.uint8)
        return np.packbits(bits, bitorder="big").tobytes()


@dataclass(frozen=True)
class BaselineAccountRecord:
    """Catatan sederhana server pada skema baseline (tanpa K_rec AEAD maupun nonce)."""

    user_id: str
    raw_payload: bytes  # Acuan ground-truth untuk mengukur BER dan silent corruption
    payload_len: int


@dataclass(frozen=True)
class BaselineEnrollmentResult:
    user_id: str
    stego_image: NDArray[np.uint8]
    raw_payload: bytes
    embed_time_ms: float


@dataclass(frozen=True)
class BaselineRecoveryOutcome:
    """Hasil pemulihan baseline untuk perbandingan langsung terhadap skema usulan."""

    success: bool             # True hanya jika seluruh bit pulih 100% (BER == 0)
    silent_corruption: bool   # True jika data korup tetapi tidak ada mekanisme deteksi integritas
    raw_ber: float
    raw_ser: float
    extracted_payload: bytes
    recover_time_ms: float
    status: str


class SesameBaselineEngine:
    """Simulasi modul pemulihan akun Sesame Auth untuk evaluasi head-to-head."""

    def __init__(self) -> None:
        self.lsb = StaticLSBStego()
        self._records: dict[str, BaselineAccountRecord] = {}

    def enroll(
        self,
        user_id: str,
        raw_payload: bytes,
        cover_image: NDArray[np.uint8],
    ) -> BaselineEnrollmentResult:
        """Menyisipkan raw concatenated bytes secara langsung ke piksel 1-LSB."""
        payload = bytes(raw_payload)
        t_start = time.perf_counter()
        stego_img = self.lsb.embed(cover_image, payload)
        embed_ms = (time.perf_counter() - t_start) * 1000.0

        self._records[user_id] = BaselineAccountRecord(
            user_id=user_id,
            raw_payload=payload,
            payload_len=len(payload),
        )
        return BaselineEnrollmentResult(
            user_id=user_id,
            stego_image=stego_img,
            raw_payload=payload,
            embed_time_ms=embed_ms,
        )

    def recover(
        self,
        user_id: str,
        stego_image: NDArray[np.uint8],
        *,
        pre_extract_bit_hook: ByteHook|None = None,
    ) -> BaselineRecoveryOutcome:
        """Mengekstraksi raw bytes tanpa ECC maupun verifikasi tag integritas."""
        record = self._records[user_id]
        t_start = time.perf_counter()
        extracted = self.lsb.extract(stego_image, record.payload_len)
        recover_ms = (time.perf_counter() - t_start) * 1000.0

        if pre_extract_bit_hook is not None:
            extracted = bytes(pre_extract_bit_hook(extracted))

        ber = compute_ber(record.raw_payload, extracted)
        ser = compute_ser(record.raw_payload, extracted)
        exact_match = extracted == record.raw_payload

        # Tanpa MAC/tag, server baseline tidak dapat mendeteksi kerusakan bit sebelum dekripsi
        return BaselineRecoveryOutcome(
            success=exact_match,
            silent_corruption=not exact_match,
            raw_ber=ber,
            raw_ser=ser,
            extracted_payload=extracted,
            recover_time_ms=recover_ms,
            status="SUCCESS" if exact_match else "SILENT_CORRUPTION_DOS",
        )
