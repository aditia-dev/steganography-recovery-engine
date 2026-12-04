"""Modul 3: Steganografi Hibrida Adaptif DWT-DCT dengan Scalar QIM.

Mengimplementasikan dekomposisi 1-level 2D-DWT (Haar), 2D-DCT blok 4x4
ortonormal pada sub-band frekuensi menengah (LH dan HL), seleksi adaptif
top 20% wilayah bertekstur berbasis varians lokal 3x3, byte-level
interleaving berbasis stego-key, serta penyisipan/ekstraksi Scalar QIM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pywt
from numpy.typing import NDArray
from scipy.fftpack import dct, idct
from scipy.ndimage import uniform_filter

from src.config import DEFAULT_CONFIG, StegoConfig

# ---------------------------------------------------------------------------
# Hierarki Exception Eksplisit
# ---------------------------------------------------------------------------

class StegoError(Exception):
    """Base exception untuk seluruh kegagalan pada Modul 3."""


class StegoImageError(StegoError):
    """Dimensi, kanal warna, atau tipe data citra pembawa/stego tidak sesuai."""


class StegoCapacityError(StegoError):
    """Ukuran bitstream payload melebihi kapasitas adaptif citra."""


# ---------------------------------------------------------------------------
# Struktur Kunci Steganografi & Hasil Penyisipan
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StegoKey:
    """Metadata sinkronisasi steganografi yang disimpan di sisi server.

    Tidak menyimpan cover image asli; hanya menyimpan seed PRNG pengacakan
    byte, bitmask 512-byte lokasi wilayah 8x8 terpilih, panjang payload,
    serta parameter QIM dan ambang varians tau untuk audit eksperimen.
    """

    seed: bytes                 # 16-byte CSPRNG seed untuk byte-level interleaving
    spatial_mask: bytes         # Packed bitmask (512 byte untuk grid 64x64)
    payload_len: int            # Panjang bitstream RS dalam byte
    qim_delta: float            # Langkah kuantisasi QIM yang digunakan saat embed
    variance_threshold: float   # Nilai ambang tau (varians lokal terendah dari top 20%)
    selected_spatial_count: int # Jumlah wilayah 8x8 terpilih (default: 819)

    def to_dict(self) -> dict[str, object]:
        """Serialisasi ringan untuk penyimpanan simulasi database server."""
        return {
            "seed_hex": self.seed.hex(),
            "spatial_mask_hex": self.spatial_mask.hex(),
            "payload_len": self.payload_len,
            "qim_delta": self.qim_delta,
            "variance_threshold": self.variance_threshold,
            "selected_spatial_count": self.selected_spatial_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> StegoKey:
        return cls(
            seed=bytes.fromhex(str(data["seed_hex"])),
            spatial_mask=bytes.fromhex(str(data["spatial_mask_hex"])),
            payload_len=int(data["payload_len"]),  # type: ignore[arg-type]
            qim_delta=float(data["qim_delta"]),    # type: ignore[arg-type]
            variance_threshold=float(data["variance_threshold"]),  # type: ignore[arg-type]
            selected_spatial_count=int(data["selected_spatial_count"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class EmbedResult:
    """Keluaran proses penyisipan Modul 3."""

    stego_image: NDArray[np.uint8]
    stego_key: StegoKey


# ---------------------------------------------------------------------------
# Primitif Matematis: Varians Lokal, 2D-DCT/IDCT, dan Scalar QIM
# ---------------------------------------------------------------------------

def compute_spatial_block_variances(
    image: NDArray[np.uint8],
    *,
    window_size: int = 3,
    spatial_block_size: int = 8,
) -> NDArray[np.float64]:
    """Menghitung rata-rata varians lokal (window 3x3) per blok spasial 8x8."""
    img_f = image.astype(np.float64)
    local_mean = uniform_filter(img_f, size=window_size, mode="reflect")
    local_mean_sq = uniform_filter(img_f * img_f, size=window_size, mode="reflect")
    local_var = np.maximum(local_mean_sq - local_mean * local_mean, 0.0)

    h, w = local_var.shape
    grid_h = h // spatial_block_size
    grid_w = w // spatial_block_size

    # Agregasi vektor tanpa loop: (64, 8, 64, 8) -> rata-rata per blok -> (64, 64)
    reshaped = local_var.reshape(grid_h, spatial_block_size, grid_w, spatial_block_size)
    return reshaped.mean(axis=(1, 3))


def dct2_batch(blocks: NDArray[np.float64]) -> NDArray[np.float64]:
    """2D Orthonormal DCT pada batch blok berukuran (N, B, B)."""
    return dct(
        dct(blocks, type=2, norm="ortho", axis=-1),
        type=2,
        norm="ortho",
        axis=-2,
    )


def idct2_batch(coeffs: NDArray[np.float64]) -> NDArray[np.float64]:
    """2D Orthonormal Inverse DCT pada batch blok berukuran (N, B, B)."""
    return idct(
        idct(coeffs, type=2, norm="ortho", axis=-1),
        type=2,
        norm="ortho",
        axis=-2,
    )


def qim_embed_scalar(
    values: NDArray[np.float64],
    bits: NDArray[np.uint8],
    delta: float,
) -> NDArray[np.float64]:
    """Menyisipkan array bit (0/1) ke array koefisien menggunakan 2-coset Scalar QIM."""
    half_delta = delta * 0.5
    q0 = delta * np.round(values / delta)
    q1 = delta * np.round((values - half_delta) / delta) + half_delta
    return np.where(bits == 0, q0, q1)


def qim_extract_scalar(
    values: NDArray[np.float64],
    delta: float,
) -> NDArray[np.uint8]:
    """Mengekstraksi bit (0/1) dengan membandingkan jarak minimum ke kisi Q0 dan Q1."""
    half_delta = delta * 0.5
    q0 = delta * np.round(values / delta)
    q1 = delta * np.round((values - half_delta) / delta) + half_delta
    dist0 = np.abs(values - q0)
    dist1 = np.abs(values - q1)
    return (dist1 < dist0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Kelas Utama Modul 3: Adaptive Hybrid DWT-DCT Steganography
# ---------------------------------------------------------------------------

class AdaptiveDWTDCTStego:
    """Mesin penyisipan dan ekstraksi steganografi hibrida adaptif DWT-DCT."""

    def __init__(self, config: StegoConfig = DEFAULT_CONFIG.stego) -> None:
        self.config = config
        self._grid_size = config.subband_size // config.dct_block_size
        self._total_spatial_blocks = self._grid_size * self._grid_size
        self._spatial_block_size = config.dct_block_size * (2 ** config.dwt_level)
        # Jumlah wilayah spasial 8x8 yang dipilih (default: 1638 // 2 = 819)
        self._selected_spatial_count = config.selected_block_count // len(config.subbands)
        # Pre-komputasi indeks baris & kolom koefisien DCT yang dimodifikasi
        self._pos_rows = np.array([r for r, _ in config.embed_positions], dtype=np.intp)
        self._pos_cols = np.array([c for _, c in config.embed_positions], dtype=np.intp)

    # -- Validasi & Utilitas Internal ---------------------------------------

    def _validate_image(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if not isinstance(image, np.ndarray):
            raise StegoImageError("Citra harus berupa numpy.ndarray.")
        expected_shape = (self.config.image_size, self.config.image_size)
        if image.ndim != 2 or image.shape != expected_shape:
            raise StegoImageError(
                f"Citra harus 2D grayscale berukuran {expected_shape}, diterima shape={image.shape}."
            )
        if image.dtype != np.uint8:
            raise StegoImageError(
                f"Citra harus bertipe uint8 (8-bit grayscale), diterima dtype={image.dtype}."
            )
        return image

    # def _decompose_dwt(
    #     self,
    #     image: NDArray[np.uint8],
    # ) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    #     """1-level 2D-DWT dengan mode='periodization' agar ukuran sub-band selalu eksak."""
    #     ll, (lh, hl, hh) = pywt.dwt2(
    #         image.astype(np.float64),
    #         wavelet=self.config.wavelet,
    #         mode="periodization",
    #     )
    #     return ll, {"LH": lh, "HL": hl, "HH": hh}

    # def _reconstruct_idwt(
    #     self,
    #     ll: NDArray[np.float64],
    #     details: dict[str, NDArray[np.float64]],
    # ) -> NDArray[np.uint8]:
    #     """Inverse 2D-DWT diikuti pembulatan dan clipping aman ke rentang uint8 [0, 255]."""
    #     reconstructed = pywt.idwt2(
    #         (ll, (details["LH"], details["HL"], details["HH"])),
    #         wavelet=self.config.wavelet,
    #         mode="periodization",
    #     )
    #     return np.clip(np.rint(reconstructed), 0, 255).astype(np.uint8)

    def _decompose_dwt(
            self,
            image: NDArray[np.uint8],
        ) -> tuple[list[Any], dict[str, NDArray[np.float64]]]:
            """Multi-level 2D-DWT (default 2-level) dengan mode='periodization'."""
            coeffs = pywt.wavedec2(
                image.astype(np.float64),
                wavelet=self.config.wavelet,
                level=self.config.dwt_level,
                mode="periodization",
            )
            # coeffs[1] adalah tuple detail level terdalam: (LH_L, HL_L, HH_L)
            lh, hl, hh = coeffs[1]
            return coeffs, {"LH": lh, "HL": hl, "HH": hh}

    def _reconstruct_idwt(
        self,
        coeffs: list[Any],
        details: dict[str, NDArray[np.float64]],
    ) -> NDArray[np.uint8]:
        """Inverse Multi-level 2D-DWT diikuti pembulatan dan clipping ke uint8."""
        updated_coeffs = list(coeffs)
        updated_coeffs[1] = (details["LH"], details["HL"], details["HH"])
        reconstructed = pywt.waverec2(
            updated_coeffs,
            wavelet=self.config.wavelet,
            mode="periodization",
        )
        return np.clip(np.rint(reconstructed), 0, 255).astype(np.uint8)

    def _select_adaptive_spatial_mask(
        self,
        cover_image: NDArray[np.uint8],
    ) -> tuple[NDArray[np.bool_], float]:
        """Memilih top 20% wilayah spasial dengan rata-rata varians lokal 3x3 tertinggi."""
        block_vars = compute_spatial_block_variances(
            cover_image,
            window_size=self.config.variance_window,
            spatial_block_size=self._spatial_block_size,
        )
        flat_vars = block_vars.ravel()

        # Urutkan menurun secara stabil (deterministik bila ada nilai varians sama)
        ranked_desc = np.argsort(-flat_vars, kind="mergesort")
        top_indices = ranked_desc[: self._selected_spatial_count]
        tau = float(flat_vars[top_indices[-1]])

        mask = np.zeros(self._total_spatial_blocks, dtype=np.bool_)
        mask[top_indices] = True
        return mask, tau

    def _unpack_spatial_indices(self, spatial_mask_bytes: bytes) -> NDArray[np.intp]:
        """Mengurai bitmask menjadi daftar indeks blok spasial terurut menaik."""
        unpacked = np.unpackbits(
            np.frombuffer(spatial_mask_bytes, dtype=np.uint8),
            bitorder="big",
        )
        if len(unpacked) < self._total_spatial_blocks:
            raise StegoError("Ukuran spatial_mask tidak mencukupi untuk dimensi grid citra.")
        mask = unpacked[: self._total_spatial_blocks].astype(np.bool_)
        return np.flatnonzero(mask)

    def _extract_subband_blocks(
        self,
        subband: NDArray[np.float64],
        spatial_indices: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        """Mengambil batch blok DCT BxB pada lokasi spasial terpilih."""
        b = self.config.dct_block_size
        g = self._grid_size
        # Ubah (256, 256) -> (64, 64, 4, 4) -> (4096, 4, 4)
        all_blocks = subband.reshape(g, b, g, b).transpose(0, 2, 1, 3).reshape(-1, b, b)
        return all_blocks[spatial_indices].copy()

    def _write_subband_blocks(
        self,
        subband: NDArray[np.float64],
        spatial_indices: NDArray[np.intp],
        modified_blocks: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Menuliskan kembali blok yang telah di-IDCT ke matriks sub-band."""
        b = self.config.dct_block_size
        g = self._grid_size
        all_blocks = subband.reshape(g, b, g, b).transpose(0, 2, 1, 3).reshape(-1, b, b).copy()
        all_blocks[spatial_indices] = modified_blocks
        return all_blocks.reshape(g, g, b, b).transpose(0, 2, 1, 3).reshape(g * b, g * b)

    @staticmethod
    def _build_byte_permutation(seed: bytes, num_byte_slots: int, payload_len: int) -> NDArray[np.intp]:
        """Menghasilkan pemetaan byte-level interleaving deterministik dari stego-key."""
        seed_int = int.from_bytes(seed, byteorder="big", signed=False)
        rng = np.random.default_rng(seed_int)
        return rng.permutation(num_byte_slots)[:payload_len]

    # -- Antarmuka Publik: Embed & Extract ----------------------------------

    def embed(
        self,
        cover_image: NDArray[np.uint8],
        payload_bytes: bytes,
        *,
        seed: bytes|None = None,
    ) -> EmbedResult:
        """Menyisipkan bitstream RS ke cover image dan mengembalikan (stego_image, stego_key)."""
        cover = self._validate_image(cover_image)
        payload = bytes(payload_bytes)
        payload_len = len(payload)

        if payload_len == 0:
            raise StegoCapacityError("Payload tidak boleh kosong.")

        # 1. Seleksi adaptif top 20% wilayah bertekstur (varians lokal 3x3)
        spatial_mask_bool, tau = self._select_adaptive_spatial_mask(cover)
        spatial_indices = np.flatnonzero(spatial_mask_bool)  # Selalu terurut menaik

        # Hitung slot byte aktual yang tersedia pada wilayah terpilih
        bits_per_spatial = len(self.config.subbands) * self.config.bits_per_block
        total_available_bits = len(spatial_indices) * bits_per_spatial
        num_byte_slots = total_available_bits // 8

        if payload_len > num_byte_slots:
            raise StegoCapacityError(
                f"Ukuran payload ({payload_len} B) melebihi kapasitas adaptif ({num_byte_slots} B)."
            )

        # # 2. Dekomposisi 1-level 2D-DWT -> ambil sub-band LH & HL
        # ll, details = self._decompose_dwt(cover)

        # 2. Dekomposisi 2D-DWT -> ambil sub-band LH & HL pada level terdalam
        dwt_coeffs, details = self._decompose_dwt(cover)

        # 3. 2D-DCT pada seluruh blok terpilih di tiap sub-band
        # Bentuk array koefisien terpilih: (num_spatial, num_subbands, bits_per_block)
        dct_blocks_by_sb: dict[str, NDArray[np.float64]] = {}
        coeff_cube = np.empty(
            (len(spatial_indices), len(self.config.subbands), self.config.bits_per_block),
            dtype=np.float64,
        )
        for sb_idx, sb_name in enumerate(self.config.subbands):
            sb_blocks = self._extract_subband_blocks(details[sb_name], spatial_indices)
            sb_dct = dct2_batch(sb_blocks)
            dct_blocks_by_sb[sb_name] = sb_dct
            coeff_cube[:, sb_idx, :] = sb_dct[:, self._pos_rows, self._pos_cols]

        # 4. Byte-level interleaving: kelompokkan koefisien per 8 bit (co-located di wilayah 8x8)
        usable_bits = num_byte_slots * 8
        flat_coeffs = coeff_cube.reshape(-1)
        byte_slot_coeffs = flat_coeffs[:usable_bits].reshape(num_byte_slots, 8)

        stego_seed = os.urandom(self.config.stego_seed_bytes) if seed is None else bytes(seed)
        if len(stego_seed) != self.config.stego_seed_bytes:
            raise ValueError(f"seed harus tepat {self.config.stego_seed_bytes} byte.")

        target_slots = self._build_byte_permutation(stego_seed, num_byte_slots, payload_len)
        payload_bits = np.unpackbits(
            np.frombuffer(payload, dtype=np.uint8),
            bitorder="big",
        ).reshape(payload_len, 8)

        # 5. Penyisipan Scalar QIM hanya pada slot byte yang dipakai payload
        selected_coeffs = byte_slot_coeffs[target_slots]
        byte_slot_coeffs[target_slots] = qim_embed_scalar(
            selected_coeffs,
            payload_bits,
            delta=self.config.qim_delta,
        )

        # Kembalikan koefisien termodifikasi ke blok DCT masing-masing sub-band
        flat_coeffs[:usable_bits] = byte_slot_coeffs.reshape(-1)
        updated_cube = flat_coeffs.reshape(
            len(spatial_indices),
            len(self.config.subbands),
            self.config.bits_per_block,
        )

        # 6. Rekonstruksi 2D-IDCT lalu 2D-IDWT -> Stego-Image uint8
        modified_details = dict(details)
        for sb_idx, sb_name in enumerate(self.config.subbands):
            sb_dct = dct_blocks_by_sb[sb_name]
            sb_dct[:, self._pos_rows, self._pos_cols] = updated_cube[:, sb_idx, :]
            sb_idct_blocks = idct2_batch(sb_dct)
            modified_details[sb_name] = self._write_subband_blocks(
                details[sb_name],
                spatial_indices,
                sb_idct_blocks,
            )

        # stego_img = self._reconstruct_idwt(ll, modified_details)
        stego_img = self._reconstruct_idwt(dwt_coeffs, modified_details)
        spatial_mask_bytes = np.packbits(spatial_mask_bool, bitorder="big").tobytes()

        stego_key = StegoKey(
            seed=stego_seed,
            spatial_mask=spatial_mask_bytes,
            payload_len=payload_len,
            qim_delta=self.config.qim_delta,
            variance_threshold=tau,
            selected_spatial_count=len(spatial_indices),
        )
        return EmbedResult(stego_image=stego_img, stego_key=stego_key)

    def extract(
        self,
        stego_image: NDArray[np.uint8],
        stego_key: StegoKey,
    ) -> bytes:
        """Mengekstraksi bitstream terdegradasi (B') dari stego-image menggunakan StegoKey."""
        stego = self._validate_image(stego_image)
        spatial_indices = self._unpack_spatial_indices(stego_key.spatial_mask)

        bits_per_spatial = len(self.config.subbands) * self.config.bits_per_block
        num_byte_slots = (len(spatial_indices) * bits_per_spatial) // 8

        if stego_key.payload_len <= 0 or stego_key.payload_len > num_byte_slots:
            raise StegoCapacityError(
                f"payload_len pada StegoKey ({stego_key.payload_len} B) tidak valid "
                f"terhadap kapasitas ({num_byte_slots} B)."
            )

        # 1. Dekomposisi DWT identik -> 2D-DCT pada lokasi blok yang tepat sama
        # _ll, details = self._decompose_dwt(stego)
        _dwt_coeffs, details = self._decompose_dwt(stego)

        coeff_cube = np.empty(
            (len(spatial_indices), len(self.config.subbands), self.config.bits_per_block),
            dtype=np.float64,
        )
        for sb_idx, sb_name in enumerate(self.config.subbands):
            sb_blocks = self._extract_subband_blocks(details[sb_name], spatial_indices)
            sb_dct = dct2_batch(sb_blocks)
            coeff_cube[:, sb_idx, :] = sb_dct[:, self._pos_rows, self._pos_cols]

        # 2. De-interleaving byte sesuai seed pada StegoKey
        usable_bits = num_byte_slots * 8
        byte_slot_coeffs = coeff_cube.reshape(-1)[:usable_bits].reshape(num_byte_slots, 8)
        target_slots = self._build_byte_permutation(
            stego_key.seed,
            num_byte_slots,
            stego_key.payload_len,
        )

        # 3. Ekstraksi bit Scalar QIM -> kemas kembali ke bytes
        extracted_bits = qim_extract_scalar(
            byte_slot_coeffs[target_slots],
            delta=stego_key.qim_delta,
        )
        return np.packbits(extracted_bits.reshape(-1), bitorder="big").tobytes()


if __name__ == "__main__":
    import time

    from skimage.data import camera
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    from src.crypto_ecc import CryptoECCModule, build_aad, generate_recovery_key
    from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid

    cover_img = camera()  # 512x512 uint8 grayscale bawaan scikit-image
    token = TokenBuilder().build(b"SIM-RSA-2048-PUBKEY" * 14, generate_simulated_biometric_uuid())
    plaintext = token.to_canonical_json_bytes()
    k_rec = generate_recovery_key()
    aad = build_aad("user_001", token.version)

    crypto_ecc = CryptoECCModule()
    stego = AdaptiveDWTDCTStego()

    print("=== Verifikasi Modul 3: Adaptive Hybrid DWT-DCT + Scalar QIM ===")
    for prof in DEFAULT_CONFIG.rs.profiles:
        protected = crypto_ecc.protect(plaintext, k_rec, aad, profile=prof)

        t0 = time.perf_counter()
        embed_res = stego.embed(cover_img, protected.rs_bitstream)
        t_embed = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        extracted_stream = stego.extract(embed_res.stego_image, embed_res.stego_key)
        t_extract = (time.perf_counter() - t1) * 1000.0

        psnr_val = peak_signal_noise_ratio(cover_img, embed_res.stego_image, data_range=255)
        ssim_val = structural_similarity(cover_img, embed_res.stego_image, data_range=255)

        raw_diff_bits = int(
            np.unpackbits(
                np.bitwise_xor(
                    np.frombuffer(protected.rs_bitstream, dtype=np.uint8),
                    np.frombuffer(extracted_stream, dtype=np.uint8),
                )
            ).sum()
        )
        raw_ber = raw_diff_bits / (len(protected.rs_bitstream) * 8)

        print(
            f"Profil {prof.name:<6} ({protected.total_bytes:>3} B) | "
            f"PSNR={psnr_val:5.2f} dB | SSIM={ssim_val:.5f} | "
            f"Raw BER={raw_ber:.5f} | "
            f"Embed={t_embed:5.1f} ms | Extract={t_extract:5.1f} ms | "
            f"tau={embed_res.stego_key.variance_threshold:.1f}"
        )

"""
== Engineering Remarks ==
1. Keunggulan mode="periodization" pada pywt.dwt2:
    Untuk wavelet haar pada citra berukuran genap ($512\times 512$), periodization menghasilkan nilai identik dengan symmetric. Keuntungannya, apabila nanti dosen pembimbing meminta eksperimen perbandingan dengan wavelet lain seperti db2, db4, atau bior2.2, dimensi sub-band tetap terjaga persis $256\times 256$ (tidak melebar menjadi $257\times 257$ yang merusak pembagian blok DCT $4\times 4$).
2. Mengapa spatial_mask menjamin nol distorsi di 80% area homogen:
    Karena filter Haar bersifat non-overlapping per petak $2\times 2$, modifikasi koefisien pada blok $4\times 4$ di LH/HL terisolasi mutlak di dalam petak $8\times 8$ yang bersesuaian. Area langit, dinding polos, atau latar homogen tidak tersentuh 1 bit pun—menjawab langsung Identifikasi Masalah poin d (distorsi visual pada area homogen) sekaligus mempersulit deteksi steganalysis.
3. Kecepatan vektorisasi penuh:
    Seluruh proses—varians lokal $3\times 3$, ekstraksi blok, 2D-DCT/IDCT, hingga QIM—dieksekusi murni sebagai operasi matriks NumPy/SciPy tanpa satu pun for loop per piksel atau per blok, sehingga saat nanti menjalankan batch 500 citra BOSSbase × 7 skenario × 3 profil RS ($\approx 10.500$ iterasi), keseluruhan eksperimen hanya butuh beberapa menit, bukan berjam-jam.
"""
