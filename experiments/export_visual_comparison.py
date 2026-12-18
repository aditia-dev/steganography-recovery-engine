"""Ekspor perbandingan visual kualitatif (Cover vs Stego vs Difference Map).

Menghasilkan figur PNG 300 DPI untuk inspeksi visual imperseptibilitas
pada citra BOSSbase 1.01 (mis. kasus terburuk citra 1158 di S1_VERY_SMOOTH
atau citra pembanding di S3_MEDIUM) tanpa mengubah modul inti src/.

Contoh pemakaian:
    # 1x3 panel standar (Cover | Stego | Difference Map) untuk citra 1158 (delta=51.0)
    python -m experiments.export_visual_comparison --image-id 1158 --delta 51.0

    # 2x3 panel lengkap dengan masker adaptif 20%, JPEG Q50, dan Crop 10%
    python -m experiments.export_visual_comparison --image-id 1158 --delta 51.0 --include-attacks
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence, Tuple
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from experiments.run_benchmark import FIXED_ISSUED_AT, SIMULATED_RSA_2048_DER
from src.attacks import apply_border_crop, apply_jpeg_compression
from src.config import DEFAULT_CONFIG, RSProfile
from src.dataset_loader import (
    SampledImageEntry,
    load_manifest,
    load_strict_grayscale_image,
)
from src.metrics import compute_mse, compute_psnr, compute_ssim
from src.recovery_engine import PasswordlessRecoveryEngine


def _find_manifest_entry(manifest_path: Path, image_id: str) -> SampledImageEntry:
    """Mencari metadata citra berdasarkan image_id pada manifes BOSSbase."""
    target = str(image_id)
    for entry in load_manifest(manifest_path):
        if entry.image_id == target:
            return entry
    raise SystemExit(
        f"Error: image_id '{target}' tidak ditemukan di manifes '{manifest_path}'."
    )


def _deterministic_enroll_material(
    seed: int,
    stego_seed_bytes: int,
) -> Tuple[str, bytes, bytes, bytes]:
    """Membangkitkan (bio_uuid, recovery_key, stego_seed, iv) secara deterministik."""
    rng = np.random.default_rng(seed)
    bio_uuid = str(uuid.UUID(bytes=rng.bytes(16), version=4))
    recovery_key = rng.bytes(32)             # AES-256 (256-bit)
    stego_seed = rng.bytes(stego_seed_bytes) # Seed byte-level interleaving
    iv = rng.bytes(12)                       # GCM nonce/IV (96-bit)
    return bio_uuid, recovery_key, stego_seed, iv


def _build_mask_overlay(
    cover: NDArray[np.uint8],
    spatial_mask: bytes,
) -> NDArray[np.float64]:
    """Membuat citra RGB dengan sorotan area 20% blok 8x8 bertekstur tertinggi."""
    mask_bits = np.unpackbits(
        np.frombuffer(spatial_mask, dtype=np.uint8),
        bitorder="big",
    )[:4096].reshape(64, 64)
    pixel_mask = np.repeat(np.repeat(mask_bits, 8, axis=0), 8, axis=1).astype(np.bool_)

    gray_norm = cover.astype(np.float64) / 255.0
    rgb = np.stack([gray_norm, gray_norm, gray_norm], axis=-1)
    # Sorotan cyan lembut pada area penyisipan adaptif agar tekstur asli tetap terlihat
    tint = np.array([0.0, 0.78, 0.92], dtype=np.float64)
    rgb[pixel_mask] = 0.62 * rgb[pixel_mask] + 0.38 * tint
    return np.clip(rgb, 0.0, 1.0)


def export_visual_comparison(
    *,
    image_id: str,
    manifest_path: Path,
    data_dir: Path,
    delta: float,
    profile_name: str,
    output_path: Optional[Path],
    seed: int,
    diff_vmax: Optional[int],
    include_attacks: bool,
) -> Path:
    """Merender gambar perbandingan visual Cover, Stego, dan Difference Map (300 DPI)."""
    entry = _find_manifest_entry(manifest_path, image_id)
    img_path = data_dir / entry.relative_path
    if not img_path.exists():
        raise SystemExit(f"Error: Berkas citra tidak ditemukan: '{img_path}'.")

    profile = RSProfile[profile_name.upper()]
    cfg = replace(
        DEFAULT_CONFIG,
        stego=replace(DEFAULT_CONFIG.stego, qim_delta=delta),
    )
    cover = load_strict_grayscale_image(img_path, expected_size=cfg.stego.image_size)

    bio_uuid, recovery_key, stego_seed, iv = _deterministic_enroll_material(
        seed=seed,
        stego_seed_bytes=cfg.stego.stego_seed_bytes,
    )
    engine = PasswordlessRecoveryEngine(config=cfg)
    uid = f"visual_{entry.image_id}"
    enroll_res = engine.enroll(
        user_id=uid,
        account_pubkey_bytes=SIMULATED_RSA_2048_DER,
        biometric_id=bio_uuid,
        cover_image=cover,
        rs_profile=profile,
        issued_at=FIXED_ISSUED_AT,
        recovery_key=recovery_key,
        stego_seed=stego_seed,
        iv=iv,
    )
    stego = enroll_res.stego_image

    # Hitung selisih absolut dengan int16 agar tidak terjadi underflow uint8
    abs_diff = np.abs(stego.astype(np.int16) - cover.astype(np.int16))
    mse = compute_mse(cover, stego)
    psnr_db = compute_psnr(cover, stego)
    ssim_val = compute_ssim(cover, stego)
    mean_abs_diff = float(abs_diff.mean())
    max_abs_diff = int(abs_diff.max())

    # Batas atas colorbar otomatis pada persentil ke-99.5 agar kontras detail tetap jelas
    if diff_vmax is None:
        vmax = max(1, int(np.ceil(np.percentile(abs_diff, 99.5))))
    else:
        vmax = max(1, int(diff_vmax))
    cbar_extend = "max" if max_abs_diff > vmax else "neither"

    if include_attacks:
        fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.6), dpi=300)
        row0 = axes[0]
    else:
        fig, axes_1d = plt.subplots(1, 3, figsize=(13.6, 4.6), dpi=300)
        row0 = axes_1d

    # Panel 1: Cover Image asli
    row0[0].imshow(cover, cmap="gray", vmin=0, vmax=255)
    row0[0].set_title(
        f"Cover Image (Asli)\n{entry.image_id} | {entry.stratum_label} (Var={entry.texture_score:.2f})",
        fontsize=10,
    )
    row0[0].axis("off")

    # Panel 2: Stego Image
    row0[1].imshow(stego, cmap="gray", vmin=0, vmax=255)
    row0[1].set_title(
        f"Stego Image (RS-{profile.name}, $\\Delta$={delta:.1f})\n"
        f"PSNR={psnr_db:.2f} dB | SSIM={ssim_val:.4f} | MSE={mse:.2f}",
        fontsize=10,
    )
    row0[1].axis("off")

    # Panel 3: Difference Map |Stego - Cover|
    im_diff = row0[2].imshow(abs_diff, cmap="inferno", vmin=0, vmax=vmax)
    row0[2].set_title(
        f"Difference Map $|$Stego $-$ Cover$|$\n"
        f"Mean $|\\Delta I|$={mean_abs_diff:.2f} | Max $|\\Delta I|$={max_abs_diff}",
        fontsize=10,
    )
    row0[2].axis("off")
    cbar = fig.colorbar(im_diff, ax=row0[2], fraction=0.046, pad=0.03, extend=cbar_extend)
    cbar.set_label("Selisih Intensitas Piksel (0–255)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    if include_attacks:
        row1 = axes[1]

        # Panel 4: Peta 20% wilayah adaptif bertekstur
        overlay = _build_mask_overlay(cover, enroll_res.account_record.stego_key.spatial_mask)
        row1[0].imshow(overlay)
        row1[0].set_title(
            f"Seleksi Adaptif Top 20% Bertekstur\n"
            f"{enroll_res.account_record.stego_key.selected_spatial_count} / 4096 blok 8×8",
            fontsize=10,
        )
        row1[0].axis("off")

        # Panel 5: Stego setelah kompresi JPEG Q50
        jpeg_q50 = apply_jpeg_compression(stego, 50)
        out_q50 = engine.recover(
            uid,
            jpeg_q50,
            now=FIXED_ISSUED_AT + 60,
            consume_nonce=False,
        )
        row1[1].imshow(jpeg_q50, cmap="gray", vmin=0, vmax=255)
        row1[1].set_title(
            f"Stego + JPEG Q50 (S3)\n"
            f"Status: {out_q50.status.value} | Koreksi RS: {out_q50.total_corrected_symbols} simbol",
            fontsize=10,
        )
        row1[1].axis("off")

        # Panel 6: Stego setelah border cropping 10%
        crop_10 = apply_border_crop(stego, crop_ratio=cfg.attacks.crop_border_ratio)
        out_crop = engine.recover(
            uid,
            crop_10,
            now=FIXED_ISSUED_AT + 60,
            consume_nonce=False,
        )
        row1[2].imshow(crop_10, cmap="gray", vmin=0, vmax=255)
        row1[2].set_title(
            f"Stego + Border Crop 10% (S6)\n"
            f"Status: {out_crop.status.value} | Koreksi RS: {out_crop.total_corrected_symbols} simbol",
            fontsize=10,
        )
        row1[2].axis("off")

        print(f"  JPEG Q50   -> status={out_q50.status.value}, corrected={out_q50.total_corrected_symbols}")
        print(f"  Crop 10%   -> status={out_crop.status.value}, corrected={out_crop.total_corrected_symbols}")

    fig.suptitle(
        f"Perbandingan Visual Citra BOSSbase {entry.image_id} — "
        f"{cfg.stego.wavelet} Level {cfg.stego.dwt_level} ($\\Delta$={delta:.1f}, RS-{profile.name})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()

    if output_path is None:
        tag = f"d{int(delta)}" if float(delta).is_integer() else f"d{delta}".replace(".", "p")
        suffix = "_attacks" if include_attacks else ""
        output_path = Path(
            f"experiments/results/bossbase_500_analysis/figures/"
            f"fig8_visual_{entry.image_id}_{tag}{suffix}.png"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"=== Gambar Perbandingan Visual Tersimpan ===")
    print(f"  Berkas     : {output_path}")
    print(f"  Citra      : {entry.image_id} ({entry.stratum_label}, Var={entry.texture_score:.2f})")
    print(f"  Metrik     : PSNR={psnr_db:.2f} dB | SSIM={ssim_val:.4f} | MSE={mse:.4f}")
    print(f"  Selisih    : Mean|dI|={mean_abs_diff:.2f} | Max|dI|={max_abs_diff} | vmax colorbar={vmax}")
    return output_path


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekspor gambar perbandingan visual Cover vs Stego vs Difference Map (300 DPI)."
    )
    parser.add_argument("--image-id", type=str, default="1158", help="ID citra di manifes (default: 1158).")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/bossbase_500_manifest.csv"),
        help="Jalur manifes sampel BOSSbase.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/bossbase"),
        help="Folder root dataset BOSSbase.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=DEFAULT_CONFIG.stego.qim_delta,
        help=f"Langkah kuantisasi QIM delta (default: {DEFAULT_CONFIG.stego.qim_delta}).",
    )
    parser.add_argument(
        "--profile",
        choices=("LIGHT", "MEDIUM", "HIGH"),
        default="HIGH",
        help="Profil paritas Reed-Solomon (default: HIGH).",
    )
    parser.add_argument(
        "--diff-vmax",
        type=int,
        default=None,
        help="Batas atas colorbar Difference Map (default: otomatis persentil ke-99.5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG.evaluation.random_seed,
        help=f"Seed deterministik untuk kunci/IV/interleaving (default: {DEFAULT_CONFIG.evaluation.random_seed}).",
    )
    parser.add_argument(
        "--include-attacks",
        action="store_true",
        help="Tambahkan baris kedua (masker adaptif 20%, JPEG Q50, dan Crop 10%).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Jalur berkas PNG keluaran (opsional).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    export_visual_comparison(
        image_id=args.image_id,
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        delta=args.delta,
        profile_name=args.profile,
        output_path=args.output,
        seed=args.seed,
        diff_vmax=args.diff_vmax,
        include_attacks=args.include_attacks,
    )


if __name__ == "__main__":
    main()


"""
== Engineering Remarks ==
1. Konversi int16 sebelum np.abs():
    Operasi pengurangan langsung pada array uint8 akan mengalami integer underflow (mis. 10 - 12 berubah menjadi 254). Konversi ke int16 menjamin nilai selisih piksel $\vert{}\text{Stego} - \text{Cover}\vert{}$ akurat secara matematis.
2. Skala Difference Map jujur tanpa pengali tersembunyi:
    Peta selisih memakai satuan abu-abu asli (0–255) dengan batas atas colorbar otomatis pada persentil ke-99,5 dan penanda extend="max" bila ada piksel di atas batas tersebut—sehingga area modifikasi terlihat jelas tanpa membiaskan pembacaan skala fisik.
3. Selisih tipis PSNR/SSIM terhadap raw_trials.csv:
    Karena run_benchmark.py membangkitkan recovery_key, iv, stego_seed, dan UUID biometrik secara acak saat enroll(), hasil ekspor ulang citra 1158 ini dapat berbeda tipis (umumnya $\pm 0{,}05\text{ dB}$) dari baris lama di CSV (40,27 dB / 0,9365 pada $\Delta=51{,}0$ dan 39,69 dB / 0,9311 pada $\Delta=54{,}0$). Gunakan angka yang tercetak pada judul gambar untuk caption figur tersebut, dan tetap gunakan angka Tabel 1/5 untuk statistik agregat 500 citra.
"""
