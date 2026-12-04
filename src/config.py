"""Konfigurasi terpusat untuk Mesin Pemulihan Kredensial Passwordless.

Seluruh parameter kriptografi, Reed-Solomon, steganografi hibrida adaptif
DWT-DCT, skenario serangan, dan metrik evaluasi didefinisikan secara
immutable agar eksperimen konsisten dan mudah di-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path


class RSProfile(IntEnum):
    """Profil jumlah simbol paritas Reed-Solomon (2t) pada GF(2^8).

    Kapasitas koreksi kesalahan per blok adalah t = 2t // 2 simbol (byte).
    """

    LIGHT = 32    # Koreksi hingga t = 16 byte/blok
    MEDIUM = 64   # Koreksi hingga t = 32 byte/blok
    HIGH = 128    # Koreksi hingga t = 64 byte/blok


@dataclass(frozen=True)
class TokenConfig:
    """Spesifikasi struktur Structured Recovery Token berbasis JSON."""

    protocol_version: int = 1
    account_pubkey_id_bytes: int = 32  # SHA-256 fingerprint RSA-2048 (64 hex)
    bio_id_hash_bytes: int = 32        # SHA-256 dari UUID Typing ID (64 hex)
    nonce_bytes: int = 16              # 128-bit CSPRNG nonce (32 hex)
    default_ttl_seconds: int = 3600    # Masa berlaku token default: 1 jam
    clock_skew_seconds: int = 30       # Toleransi selisih jam server/klien

    def __post_init__(self) -> None:
        if self.protocol_version < 1 or self.protocol_version > 255:
            raise ValueError("protocol_version harus berada pada rentang 1..255 (1 byte).")
        if self.default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds harus bernilai positif.")
        if self.nonce_bytes < 16:
            raise ValueError("nonce_bytes minimal 16 byte (128-bit) untuk keamanan anti-replay.")


@dataclass(frozen=True)
class CryptoConfig:
    """Parameter primitif AEAD tunggal AES-256-GCM."""

    key_bytes: int = 32       # 256-bit symmetric recovery key (K_rec)
    iv_bytes: int = 12        # 96-bit IV standar NIST SP 800-38D
    tag_bytes: int = 16       # 128-bit GCM authentication tag
    aad_separator: str = "|"  # Format AAD: "{user_id}|v{version}"

    def __post_init__(self) -> None:
        if self.key_bytes != 32:
            raise ValueError("AES-256-GCM wajib menggunakan kunci 32 byte (256-bit).")
        if self.iv_bytes != 12:
            raise ValueError("AES-GCM merekomendasikan panjang IV tepat 12 byte (96-bit).")
        if self.tag_bytes != 16:
            raise ValueError("Tag otentikasi AES-GCM harus 16 byte (128-bit).")


@dataclass(frozen=True)
class ReedSolomonConfig:
    """Parameter Error Correction Code Reed-Solomon pada medan Galois GF(2^8)."""

    gf_exp: int = 8
    max_block_size: int = 255  # n maksimum pada GF(2^8)
    default_profile: RSProfile = RSProfile.MEDIUM
    profiles: tuple[RSProfile, ...] = (
        RSProfile.LIGHT,
        RSProfile.MEDIUM,
        RSProfile.HIGH,
    )

    def __post_init__(self) -> None:
        if self.gf_exp != 8 or self.max_block_size != 255:
            raise ValueError("Implementasi GF(2^8) memerlukan gf_exp=8 dan max_block_size=255.")
        for profile in self.profiles:
            if profile % 2 != 0 or not (2 <= profile < self.max_block_size):
                raise ValueError(f"Jumlah simbol paritas 2t={profile} tidak valid.")

    def max_data_bytes_per_block(self, nsym: int) -> int:
        """Menghitung batas maksimum byte data asli (k) per blok RS(n, k)."""
        return self.max_block_size - nsym

    @staticmethod
    def correction_capacity(nsym: int) -> int:
        """Menghitung kapasitas koreksi t = (n - k) / 2 simbol per blok."""
        return nsym // 2


@dataclass(frozen=True)
class StegoConfig:
    """Parameter Steganografi Hibrida Adaptif DWT-DCT + Scalar QIM."""

    image_size: int = 512
    wavelet: str = "db4" #"haar"
    dwt_level: int = 2 #1
    subbands: tuple[str, ...] = ("LH", "HL")
    dct_block_size: int = 2 #4
    variance_window: int = 3          # Jendela varians lokal 3x3 piksel
    adaptive_block_ratio: float = 0.20  # Top 20% wilayah bertekstur kompleks
    # Koordinat koefisien DCT 4x4 tempat bit ditanam (4 bit per blok)
    embed_positions: tuple[tuple[int, int], ...] = (
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    )
    # Langkah kuantisasi awal QIM (akan di-tuning pada Tahap 6)
    qim_delta: float = 51.0 #36.0 #18.0
    stego_seed_bytes: int = 16  # 128-bit seed PRNG untuk byte-level interleaving

    def __post_init__(self) -> None:
        if self.image_size % (2 ** self.dwt_level) != 0:
            raise ValueError("image_size harus habis dibagi 2**dwt_level.")
        if self.subband_size % self.dct_block_size != 0:
            raise ValueError("Ukuran sub-band DWT harus habis dibagi dct_block_size.")
        if not (0.0 < self.adaptive_block_ratio <= 1.0):
            raise ValueError("adaptive_block_ratio harus berada pada rentang (0.0, 1.0].")
        if self.variance_window % 2 == 0 or self.variance_window < 3:
            raise ValueError("variance_window harus bilangan ganjil >= 3.")
        if self.qim_delta <= 0.0:
            raise ValueError("qim_delta harus bernilai positif.")
        for r, c in self.embed_positions:
            if not (0 <= r < self.dct_block_size and 0 <= c < self.dct_block_size):
                raise ValueError(f"Koordinat koefisien {(r, c)} di luar blok DCT {self.dct_block_size}x{self.dct_block_size}.")
        if len(set(self.embed_positions)) != len(self.embed_positions):
            raise ValueError("embed_positions tidak boleh mengandung koordinat duplikat.")

    @property
    def subband_size(self) -> int:
        """Dimensi sisi satu sub-band pasca-DWT (256 untuk citra 512, level 1)."""
        return self.image_size // (2 ** self.dwt_level)

    @property
    def blocks_per_subband(self) -> int:
        """Jumlah blok DCT per sub-band (4096 untuk 256x256, blok 4x4)."""
        grid = self.subband_size // self.dct_block_size
        return grid * grid

    @property
    def total_candidate_blocks(self) -> int:
        """Total blok kandidat gabungan di seluruh sub-band terpilih (8192)."""
        return self.blocks_per_subband * len(self.subbands)

    @property
    def selected_block_count(self) -> int:
        """Jumlah blok adaptif yang dipilih (top 20% = 1638 blok)."""
        return int(self.total_candidate_blocks * self.adaptive_block_ratio)

    @property
    def bits_per_block(self) -> int:
        """Jumlah bit yang disisipkan pada setiap blok DCT terpilih."""
        return len(self.embed_positions)

    @property
    def capacity_bits(self) -> int:
        """Kapasitas penyisipan maksimum dalam satuan bit."""
        return self.selected_block_count * self.bits_per_block

    @property
    def capacity_bytes(self) -> int:
        """Kapasitas penyisipan maksimum dalam satuan byte penuh (819 byte)."""
        return self.capacity_bits // 8


@dataclass(frozen=True)
class AttackConfig:
    """Matriks parameter skenario pengujian manipulasi citra (S1-S7)."""

    jpeg_qualities: tuple[int, ...] = (90, 75, 50, 30)  # S1, S2, S3, S4
    gaussian_noise_sigma: float = 0.01                  # S5 (skala intensitas [0, 1])
    crop_border_ratio: float = 0.10                     # S6 (10% total luas tepi)
    bit_flip_ratio: float = 0.05                        # S7a (5% random bit-flip pra-RS)
    tamper_flip_bits: int = 1                           # S7b (manipulasi ciphertext pasca-RS)

    def __post_init__(self) -> None:
        if any(not (1 <= q <= 100) for q in self.jpeg_qualities):
            raise ValueError("Seluruh JPEG quality factor harus berada pada rentang 1..100.")
        if self.gaussian_noise_sigma < 0.0:
            raise ValueError("gaussian_noise_sigma tidak boleh negatif.")
        if not (0.0 < self.crop_border_ratio < 0.5):
            raise ValueError("crop_border_ratio harus berada pada rentang (0.0, 0.5).")
        if not (0.0 < self.bit_flip_ratio < 1.0):
            raise ValueError("bit_flip_ratio harus berada pada rentang (0.0, 1.0).")


@dataclass(frozen=True)
class EvaluationConfig:
    """Target metrik evaluasi kualitas citra, keandalan, dan efisiensi."""

    min_psnr_db: float = 40.0
    min_ssim: float = 0.98
    target_post_rs_ber: float = 0.0
    max_total_time_ms: float = 1600.0  # Tolok ukur baseline Sesame Auth
    dataset_sample_size: int = 500     # Jumlah sampel acak terstratifikasi BOSSbase 1.01
    random_seed: int = 42              # Seed eksperimen agar hasil reprodusibel


@dataclass(frozen=True)
class EngineConfig:
    """Konfigurasi root yang menyatukan seluruh parameter mesin protokol."""

    token: TokenConfig = field(default_factory=TokenConfig)
    crypto: CryptoConfig = field(default_factory=CryptoConfig)
    rs: ReedSolomonConfig = field(default_factory=ReedSolomonConfig)
    stego: StegoConfig = field(default_factory=StegoConfig)
    attacks: AttackConfig = field(default_factory=AttackConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def experiments_dir(self) -> Path:
        return self.project_root / "experiments"


DEFAULT_CONFIG = EngineConfig()


if __name__ == "__main__":
    cfg = DEFAULT_CONFIG
    print("=== Verifikasi Konfigurasi Mesin Pemulihan Akun ===")
    print(f"Citra Target        : {cfg.stego.image_size}x{cfg.stego.image_size} (8-bit grayscale)")
    print(f"DWT / Sub-band      : 1-level {cfg.stego.wavelet} -> {cfg.stego.subbands} ({cfg.stego.subband_size}x{cfg.stego.subband_size})")
    print(f"Blok DCT Adaptif    : {cfg.stego.selected_block_count} / {cfg.stego.total_candidate_blocks} blok ({cfg.stego.adaptive_block_ratio:.0%})")
    print(f"Kapasitas Efektif   : {cfg.stego.capacity_bytes} bytes ({cfg.stego.capacity_bits} bits)")
    print(f"Profil RS (2t -> t) : {[(int(p), cfg.rs.correction_capacity(p)) for p in cfg.rs.profiles]}")
    print(f"Target Evaluasi     : PSNR >= {cfg.evaluation.min_psnr_db} dB | SSIM >= {cfg.evaluation.min_ssim} | T <= {cfg.evaluation.max_total_time_ms} ms")

"""
== Engineering Remarks ==
1. Mengapa tuple bukan list di dalam dataclass(frozen=True)?:
    frozen=True hanya mengunci referensi atribut, bukan isi objek mutable seperti list. Memakai tuple (misalnya pada subbands, embed_positions, dan jpeg_qualities) membuat konfigurasi benar-benar immutable sekaligus hashable, aman dipakai jika nanti eksperimen 500 citra diparalelkan dengan multiprocessing.
2. Keuntungan properti terhitung (@property):
    Nilai selected_block_count dan capacity_bytes dihitung dinamis dari image_size, dct_block_size, dan adaptive_block_ratio. Artinya, bila nanti Anda ingin menguji variasi rasio blok (misalnya 25% atau 15%) atau jumlah bit per blok, angka kapasitas di seluruh modul otomatis menyesuaikan tanpa risiko salah hitung manual.
3. Ruang napas kapasitas (headroom):
    Dengan payload JSON $pm 271$ byte ditambah overhead AES-GCM (28 byte) dan 3 blok RS profil tertinggi $2t=128$ (+384 byte), total bitstream terburuk hanya sekitar 683 byte—masih memiliki cadangan $\approx 136$ byte di bawah batas kapasitas 819 byte.
"""
