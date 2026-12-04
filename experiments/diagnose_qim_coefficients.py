"""Diagnostik galat per koefisien DCT dan simulasi Frequency-Weighted QIM.

Menganalisis distribusi galat tiap posisi koefisien (LH2 & HL2 x 4 posisi DCT)
di bawah kompresi JPEG Q90/Q75/Q50/Q30 dan Gaussian Noise, lalu mengevaluasi
kandidat vektor bobot Frequency-Weighted QIM secara head-to-head melawan
Uniform QIM tanpa mengubah modul inti src/ terlebih dahulu.

Cara menjalankan dari root proyek:
    python -m experiments.diagnose_qim_coefficients
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pywt
from numpy.typing import NDArray

from experiments.tune_qim_delta import SAMPLE_PUBKEY, load_pilot_images
from src.attacks import AttackScenario, prepare_attack
from src.config import DEFAULT_CONFIG, RSProfile
from src.crypto_ecc import CryptoECCModule, build_aad, generate_recovery_key
from src.metrics import compute_psnr, compute_ssim
from src.stego_dwtdct import (
    compute_spatial_block_variances,
    dct2_batch,
    idct2_batch,
    qim_embed_scalar,
    qim_extract_scalar,
)
from src.token_builder import TokenBuilder, generate_simulated_biometric_uuid

CHANNEL_LABELS: tuple[str, ...] = (
    "LH(0,0)",
    "LH(0,1)",
    "LH(1,0)",
    "LH(1,1)",
    "HL(0,0)",
    "HL(0,1)",
    "HL(1,0)",
    "HL(1,1)",
)


@dataclass(frozen=True)
class WeightedEmbedArtifact:
    """Artefak hasil penyisipan prototipe Frequency-Weighted QIM."""

    stego_image: NDArray[np.uint8]
    spatial_indices: NDArray[np.intp]
    target_slots: NDArray[np.intp]
    embedded_coeffs: NDArray[np.float64]  # Shape: (payload_len, 8)
    payload_bits: NDArray[np.uint8]       # Shape: (payload_len, 8)
    deltas: NDArray[np.float64]           # Shape: (8,)


class WeightedDWTDCTPrototype:
    """Prototipe DWT-DCT 2-level yang mendukung vektor 8 bobot QIM per posisi koefisien."""

    def __init__(self) -> None:
        cfg = DEFAULT_CONFIG.stego
        self.wavelet = cfg.wavelet
        self.dwt_level = cfg.dwt_level
        self.subbands = cfg.subbands
        self.block_size = cfg.dct_block_size
        self.grid_size = cfg.subband_size // cfg.dct_block_size
        self.spatial_block_size = cfg.dct_block_size * (2 ** cfg.dwt_level)
        self.variance_window = cfg.variance_window
        self.selected_spatial_count = cfg.selected_block_count // len(cfg.subbands)
        self.pos_rows = np.array([r for r, _ in cfg.embed_positions], dtype=np.intp)
        self.pos_cols = np.array([c for _, c in cfg.embed_positions], dtype=np.intp)

    def _decompose(self, image: NDArray[np.uint8]):
        coeffs = pywt.wavedec2(
            image.astype(np.float64),
            wavelet=self.wavelet,
            level=self.dwt_level,
            mode="periodization",
        )
        lh, hl, hh = coeffs[1]
        return coeffs, {"LH": lh, "HL": hl, "HH": hh}

    def _reconstruct(self, coeffs, details: dict[str, NDArray[np.float64]]) -> NDArray[np.uint8]:
        updated = list(coeffs)
        updated[1] = (details["LH"], details["HL"], details["HH"])
        rec = pywt.waverec2(updated, wavelet=self.wavelet, mode="periodization")
        return np.clip(np.rint(rec), 0, 255).astype(np.uint8)

    def _extract_blocks(
        self,
        subband: NDArray[np.float64],
        spatial_indices: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        b, g = self.block_size, self.grid_size
        all_blocks = subband.reshape(g, b, g, b).transpose(0, 2, 1, 3).reshape(-1, b, b)
        return all_blocks[spatial_indices].copy()

    def _write_blocks(
        self,
        subband: NDArray[np.float64],
        spatial_indices: NDArray[np.intp],
        modified: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        b, g = self.block_size, self.grid_size
        all_blocks = subband.reshape(g, b, g, b).transpose(0, 2, 1, 3).reshape(-1, b, b).copy()
        all_blocks[spatial_indices] = modified
        return all_blocks.reshape(g, g, b, b).transpose(0, 2, 1, 3).reshape(g * b, g * b)

    def embed(
        self,
        cover_image: NDArray[np.uint8],
        payload_bytes: bytes,
        deltas: Sequence[float],
        *,
        seed: int = 42,
    ) -> WeightedEmbedArtifact:
        delta_vec = np.asarray(deltas, dtype=np.float64)
        if delta_vec.shape != (8,):
            raise ValueError(f"deltas harus memiliki tepat 8 elemen, diterima {delta_vec.shape}.")

        # Seleksi adaptif top 20% wilayah bertekstur (identik dengan Modul 3)
        block_vars = compute_spatial_block_variances(
            cover_image,
            window_size=self.variance_window,
            spatial_block_size=self.spatial_block_size,
        )
        ranked = np.argsort(-block_vars.ravel(), kind="mergesort")
        spatial_indices = np.sort(ranked[: self.selected_spatial_count])

        dwt_coeffs, details = self._decompose(cover_image)
        dct_by_sb: dict[str, NDArray[np.float64]] = {}
        coeff_cube = np.empty((len(spatial_indices), 2, 4), dtype=np.float64)
        for sb_idx, sb_name in enumerate(self.subbands):
            sb_dct = dct2_batch(self._extract_blocks(details[sb_name], spatial_indices))
            dct_by_sb[sb_name] = sb_dct
            coeff_cube[:, sb_idx, :] = sb_dct[:, self.pos_rows, self.pos_cols]

        byte_slots = coeff_cube.reshape(len(spatial_indices), 8)
        payload_len = len(payload_bytes)
        rng = np.random.default_rng(seed)
        target_slots = rng.permutation(len(spatial_indices))[:payload_len]

        payload_bits = np.unpackbits(
            np.frombuffer(payload_bytes, dtype=np.uint8),
            bitorder="big",
        ).reshape(payload_len, 8)

        # Broadcasting delta_vec (1, 8) terhadap selected_coeffs (payload_len, 8)
        embedded_coeffs = qim_embed_scalar(
            byte_slots[target_slots],
            payload_bits,
            delta=delta_vec.reshape(1, 8),  # type: ignore[arg-type]
        )
        byte_slots[target_slots] = embedded_coeffs

        updated_cube = byte_slots.reshape(len(spatial_indices), 2, 4)
        mod_details = dict(details)
        for sb_idx, sb_name in enumerate(self.subbands):
            sb_dct = dct_by_sb[sb_name]
            sb_dct[:, self.pos_rows, self.pos_cols] = updated_cube[:, sb_idx, :]
            mod_details[sb_name] = self._write_blocks(
                details[sb_name],
                spatial_indices,
                idct2_batch(sb_dct),
            )

        stego_img = self._reconstruct(dwt_coeffs, mod_details)
        return WeightedEmbedArtifact(
            stego_image=stego_img,
            spatial_indices=spatial_indices,
            target_slots=target_slots,
            embedded_coeffs=embedded_coeffs,
            payload_bits=payload_bits,
            deltas=delta_vec,
        )

    def extract_coeffs_and_bytes(
        self,
        attacked_image: NDArray[np.uint8],
        artifact: WeightedEmbedArtifact,
    ) -> tuple[NDArray[np.float64], NDArray[np.uint8], bytes]:
        _dwt, details = self._decompose(attacked_image)
        coeff_cube = np.empty((len(artifact.spatial_indices), 2, 4), dtype=np.float64)
        for sb_idx, sb_name in enumerate(self.subbands):
            sb_dct = dct2_batch(self._extract_blocks(details[sb_name], artifact.spatial_indices))
            coeff_cube[:, sb_idx, :] = sb_dct[:, self.pos_rows, self.pos_cols]

        slot_coeffs = coeff_cube.reshape(len(artifact.spatial_indices), 8)[artifact.target_slots]
        extracted_bits = qim_extract_scalar(
            slot_coeffs,
            delta=artifact.deltas.reshape(1, 8),  # type: ignore[arg-type]
        )
        extracted_bytes = np.packbits(extracted_bits.reshape(-1), bitorder="big").tobytes()
        return slot_coeffs, extracted_bits, extracted_bytes


def derive_weighted_deltas(
    p90_errors: NDArray[np.float64],
    target_rms: float,
    *,
    min_delta: float = 24.0,
) -> tuple[float, ...]:
    """Menurunkan vektor 8 bobot QIM secara proporsional terhadap galat P90 pada anggaran RMS tetap."""
    # Paksa simetri transpos LH(r,c) <-> HL(c,r) agar bobot konsisten secara fisik
    lh_err = p90_errors[:4].reshape(2, 2)
    hl_err_t = p90_errors[4:].reshape(2, 2).T
    sym_lh = 0.5 * (lh_err + hl_err_t)
    sym_vec = np.concatenate([sym_lh.ravel(), sym_lh.T.ravel()])

    # Skala awal menuju target_rms, lalu terapkan batas bawah min_delta
    raw_weights = np.maximum(sym_vec, 1.0)
    scaled = raw_weights * (target_rms / float(np.sqrt(np.mean(raw_weights ** 2))))
    floored = np.maximum(scaled, min_delta)
    # Normalisasi ulang sekali lagi agar RMS tepat di target_rms
    final_vec = floored * (target_rms / float(np.sqrt(np.mean(floored ** 2))))
    return tuple(round(float(x), 1) for x in final_vec)


def run_part1_diagnostics(
    images: list[tuple[str, NDArray[np.uint8]]],
    proto: WeightedDWTDCTPrototype,
    reference_delta: float = 36.0,
) -> NDArray[np.float64]:
    """Bagian 1: Memetakan BER dan P90 |Δc| per posisi koefisien pada 12 citra pilot."""
    scenarios = (
        AttackScenario.S1_JPEG_90,
        AttackScenario.S2_JPEG_75,
        AttackScenario.S3_JPEG_50,
        AttackScenario.S4_JPEG_30,
        AttackScenario.S5_GAUSSIAN_NOISE,
    )
    crypto_ecc = CryptoECCModule()
    token_builder = TokenBuilder()

    ber_accum: dict[AttackScenario, list[NDArray[np.float64]]] = {sc: [] for sc in scenarios}
    abs_err_accum: dict[AttackScenario, list[NDArray[np.float64]]] = {sc: [] for sc in scenarios}

    uniform_deltas = (reference_delta,) * 8
    for idx, (_name, cover) in enumerate(images):
        token = token_builder.build(
            SAMPLE_PUBKEY,
            generate_simulated_biometric_uuid(),
            issued_at=1_750_000_000,
        )
        k_rec = generate_recovery_key()
        aad = build_aad(f"diag_{idx}", token.version)
        protected = crypto_ecc.protect(
            token.to_canonical_json_bytes(),
            k_rec,
            aad,
            profile=RSProfile.HIGH,
        )
        artifact = proto.embed(cover, protected.rs_bitstream, uniform_deltas, seed=100 + idx)

        for sc_idx, sc in enumerate(scenarios):
            atk = prepare_attack(artifact.stego_image, sc, seed=42 + idx * 100 + sc_idx)
            rec_coeffs, rec_bits, _ = proto.extract_coeffs_and_bytes(atk.attacked_image, artifact)
            ber_per_ch = (rec_bits != artifact.payload_bits).mean(axis=0)
            abs_err = np.abs(rec_coeffs - artifact.embedded_coeffs)
            ber_accum[sc].append(ber_per_ch)
            abs_err_accum[sc].append(abs_err)

    print(f"=== BAGIAN 1: Diagnostik Galat per Koefisien (Uniform Delta={reference_delta:.1f}, 12 Citra) ===")
    header = (
        f"{'Koefisien':<9} | {'BER Q90':>7} | {'BER Q75':>7} | {'BER Q50':>7} | "
        f"{'BER Q30':>7} | {'BER Noise':>9} | {'P90|dC| Q50':>11} | {'P90|dC| Q30':>11}"
    )
    print(header)
    print("-" * len(header))

    p90_q50_all = np.percentile(np.vstack(abs_err_accum[AttackScenario.S3_JPEG_50]), 90, axis=0)
    p90_q30_all = np.percentile(np.vstack(abs_err_accum[AttackScenario.S4_JPEG_30]), 90, axis=0)

    for ch_idx, label in enumerate(CHANNEL_LABELS):
        b90 = float(np.mean([x[ch_idx] for x in ber_accum[AttackScenario.S1_JPEG_90]])) * 100.0
        b75 = float(np.mean([x[ch_idx] for x in ber_accum[AttackScenario.S2_JPEG_75]])) * 100.0
        b50 = float(np.mean([x[ch_idx] for x in ber_accum[AttackScenario.S3_JPEG_50]])) * 100.0
        b30 = float(np.mean([x[ch_idx] for x in ber_accum[AttackScenario.S4_JPEG_30]])) * 100.0
        bns = float(np.mean([x[ch_idx] for x in ber_accum[AttackScenario.S5_GAUSSIAN_NOISE]])) * 100.0
        print(
            f"{label:<9} | {b90:6.2f}% | {b75:6.2f}% | {b50:6.2f}% | "
            f"{b30:6.2f}% | {bns:8.2f}% | {p90_q50_all[ch_idx]:11.2f} | {p90_q30_all[ch_idx]:11.2f}"
        )

    print()
    return p90_q50_all


def run_part2_weighted_benchmark(
    images: list[tuple[str, NDArray[np.uint8]]],
    proto: WeightedDWTDCTPrototype,
    p90_q50: NDArray[np.float64],
) -> None:
    """Bagian 2: Komparasi Uniform QIM vs Frequency-Weighted QIM pada 12 citra pilot."""
    scenarios = (
        AttackScenario.S1_JPEG_90,
        AttackScenario.S2_JPEG_75,
        AttackScenario.S3_JPEG_50,
        AttackScenario.S4_JPEG_30,
        AttackScenario.S5_GAUSSIAN_NOISE,
        AttackScenario.S6_CROP_10,
    )

    # Kandidat Uniform vs Frequency-Weighted (berbasis empiris P90 Q50)
    w_rms44 = derive_weighted_deltas(p90_q50, target_rms=44.0, min_delta=26.0)
    w_rms48 = derive_weighted_deltas(p90_q50, target_rms=48.0, min_delta=28.0)
    w_rms52 = derive_weighted_deltas(p90_q50, target_rms=52.0, min_delta=30.0)
    w_rms56 = derive_weighted_deltas(p90_q50, target_rms=56.0, min_delta=30.0)

    candidates: list[tuple[str, tuple[float, ...]]] = [
        ("Uniform 42.0", (42.0,) * 8),
        ("Uniform 48.0", (48.0,) * 8),
        ("Uniform 54.0", (54.0,) * 8),
        ("Uniform 60.0", (60.0,) * 8),
        ("Weighted RMS=44", w_rms44),
        ("Weighted RMS=48", w_rms48),
        ("Weighted RMS=52", w_rms52),
        ("Weighted RMS=56", w_rms56),
    ]

    print("=== Vektor Bobot Empiris yang Diturunkan (LH:00,01,10,11 | HL:00,01,10,11) ===")
    for name, vec in candidates[4:]:
        print(f"  {name:<16}: {vec}")
    print()

    crypto_ecc = CryptoECCModule()
    token_builder = TokenBuilder()

    for profile in (RSProfile.MEDIUM, RSProfile.HIGH):
        print(
            f"=== BAGIAN 2: Komparasi QIM — Profil {profile.name} "
            f"(2t={int(profile)}, t={int(profile)//2}) ==="
        )
        header = (
            f"{'Skema QIM':<16} | {'MeanPSNR':>8} | {'MinPSNR':>7} | {'MinSSIM':>7} | "
            f"{'Q90':>5} | {'Q75':>5} | {'Q50':>5} | {'Q30':>5} | {'Noise':>5} | {'Crop':>5}"
        )
        print(header)
        print("-" * len(header))

        for name, deltas in candidates:
            psnrs: list[float] = []
            ssims: list[float] = []
            succ: dict[AttackScenario, int] = {sc: 0 for sc in scenarios}

            for idx, (_img_name, cover) in enumerate(images):
                token = token_builder.build(
                    SAMPLE_PUBKEY,
                    generate_simulated_biometric_uuid(),
                    issued_at=1_750_000_000,
                )
                plaintext = token.to_canonical_json_bytes()
                k_rec = generate_recovery_key()
                aad = build_aad(f"bench_{idx}", token.version)
                protected = crypto_ecc.protect(plaintext, k_rec, aad, profile=profile)
                artifact = proto.embed(cover, protected.rs_bitstream, deltas, seed=200 + idx)

                psnrs.append(compute_psnr(cover, artifact.stego_image))
                ssims.append(compute_ssim(cover, artifact.stego_image))

                for sc_idx, sc in enumerate(scenarios):
                    atk = prepare_attack(artifact.stego_image, sc, seed=42 + idx * 100 + sc_idx)
                    _c, _b, extracted = proto.extract_coeffs_and_bytes(atk.attacked_image, artifact)
                    try:
                        recovered, _ = crypto_ecc.recover(
                            extracted,
                            k_rec,
                            aad,
                            encrypted_len=protected.encrypted_len,
                            nsym=protected.rs_nsym,
                        )
                        if recovered == plaintext:
                            succ[sc] += 1
                    except Exception:
                        pass

            pct = lambda sc: (succ[sc] / len(images)) * 100.0
            print(
                f"{name:<16} | {float(np.mean(psnrs)):8.2f} | {float(np.min(psnrs)):7.2f} | "
                f"{float(np.min(ssims)):7.4f} | "
                f"{pct(AttackScenario.S1_JPEG_90):4.0f}% | "
                f"{pct(AttackScenario.S2_JPEG_75):4.0f}% | "
                f"{pct(AttackScenario.S3_JPEG_50):4.0f}% | "
                f"{pct(AttackScenario.S4_JPEG_30):4.0f}% | "
                f"{pct(AttackScenario.S5_GAUSSIAN_NOISE):4.0f}% | "
                f"{pct(AttackScenario.S6_CROP_10):4.0f}%"
            )
        print()


if __name__ == "__main__":
    pilot_images = load_pilot_images()
    prototype = WeightedDWTDCTPrototype()
    p90_q50_profile = run_part1_diagnostics(pilot_images, prototype, reference_delta=36.0)
    run_part2_weighted_benchmark(pilot_images, prototype, p90_q50_profile)

"""
== Engineering Remarks ==
1. Simetri Transpos pada derive_weighted_deltas():
    Meskipun dihitung secara empiris dari data, bobot LH(r, c) dan HL(c, r) dirata-ratakan secara simetris. Ini memastikan bobot tidak overfitting terhadap orientasi tepi vertikal/horizontal pada 12 citra pilot, sehingga tetap menggeneralisasi dengan baik ke 500 citra BOSSbase 1.01.
2. Mengapa MinPSNR dan MinSSIM ditampilkan?:
    Ambang evaluasi proposal ($PSNR ge 40\text{ dB}$, $SSIM ge 0{,}98$) jauh lebih kokoh secara akademis apabila terpenuhi tidak hanya pada rata-rata, tetapi juga memiliki batas minimum yang sehat di citra yang paling menantang.
3. Keamanan isolasi kode:
    Skrip ini memakai primitif publik dari src/stego_dwtdct.py tanpa mengubah berkas inti apa pun. Begitu Anda membagikan hasil tabel Bagian 1 dan Bagian 2 di bawah nanti, kita langsung tahu angka vektor bobot mana yang paling optimal untuk dikunci secara permanen di src/config.py dan src/stego_dwtdct.py (Langkah 2).
"""
