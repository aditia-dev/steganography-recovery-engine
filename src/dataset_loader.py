"""Dataset loader dan stratified random sampler untuk BOSSbase 1.01.

Memindai populasi citra lossless 512x512 8-bit grayscale (PGM/PNG),
mengelompokkannya ke dalam strata kuantil berdasarkan kompleksitas tekstur
(rata-rata varians lokal 3x3), mengambil sampel acak terstratifikasi secara
reprodusibel, serta menyimpan/memuat daftar sampel melalui berkas manifes CSV.

Contoh pemakaian CLI (saat BOSSbase 1.01 sudah diekstrak ke data/bossbase):
    python -m src.dataset_loader \\
        --data-dir data/bossbase \\
        --sample-size 500 \\
        --strata 5 \\
        --output-manifest data/bossbase_500_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import uniform_filter

from src.config import DEFAULT_CONFIG

LOSSLESS_EXTENSIONS = frozenset({".pgm", ".png", ".bmp", ".tif", ".tiff"})

STRATUM_NAMES: tuple[str, ...] = (
    "S1_VERY_SMOOTH",
    "S2_SMOOTH",
    "S3_MEDIUM",
    "S4_TEXTURED",
    "S5_HIGHLY_TEXTURED",
)

MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "image_id",
    "relative_path",
    "stratum_index",
    "stratum_label",
    "texture_score",
    "mean_intensity",
    "std_intensity",
)


class DatasetError(Exception):
    """Base exception untuk kesalahan validasi atau pemuatan dataset."""


@dataclass(frozen=True)
class ImageMeta:
    """Statistik deskriptif satu berkas citra pada populasi dataset."""

    image_id: str
    relative_path: str
    texture_score: float    # Rata-rata varians lokal 3x3 (selaras dengan Modul 3)
    mean_intensity: float
    std_intensity: float


@dataclass(frozen=True)
class SampledImageEntry:
    """Satu baris terpilih pada manifes sampel acak terstratifikasi."""

    image_id: str
    relative_path: str
    stratum_index: int
    stratum_label: str
    texture_score: float
    mean_intensity: float
    std_intensity: float


# ---------------------------------------------------------------------------
# Pembacaan, Validasi, dan Pemindaian Populasi (Pickle-Safe untuk Paralel)
# ---------------------------------------------------------------------------

def load_strict_grayscale_image(
    path: Path,
    *,
    expected_size: int = DEFAULT_CONFIG.stego.image_size,
) -> NDArray[np.uint8]:
    """Membaca citra 8-bit grayscale 512x512 dengan validasi mode & resolusi ketat."""
    try:
        with Image.open(path) as img:
            if img.mode != "L":
                raise DatasetError(
                    f"Citra '{path.name}' bermode '{img.mode}', wajib 8-bit grayscale ('L')."
                )
            if img.size != (expected_size, expected_size):
                raise DatasetError(
                    f"Citra '{path.name}' berukuran {img.size}, wajib ({expected_size}, {expected_size})."
                )
            arr = np.array(img, dtype=np.uint8)
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Gagal membaca berkas citra '{path}': {exc}") from exc

    if arr.ndim != 2 or arr.shape != (expected_size, expected_size):
        raise DatasetError(f"Dimensi matriks citra '{path.name}' tidak valid: {arr.shape}.")
    return arr


def compute_image_texture_score(
    image: NDArray[np.uint8],
    *,
    window_size: int = DEFAULT_CONFIG.stego.variance_window,
) -> tuple[float, float, float]:
    """Menghitung (mean_local_variance_3x3, mean_intensity, std_intensity)."""
    img_f = image.astype(np.float64)
    local_mean = uniform_filter(img_f, size=window_size, mode="reflect")
    local_mean_sq = uniform_filter(img_f * img_f, size=window_size, mode="reflect")
    local_var = np.maximum(local_mean_sq - local_mean * local_mean, 0.0)
    return float(local_var.mean()), float(img_f.mean()), float(img_f.std())


def _inspect_single_file(
    task: tuple[Path, Path, int, int],
) -> ImageMeta:
    """Worker top-level untuk menghitung statistik satu berkas citra."""
    file_path, root_dir, expected_size, window_size = task
    arr = load_strict_grayscale_image(file_path, expected_size=expected_size)
    tex, mean_i, std_i = compute_image_texture_score(arr, window_size=window_size)
    rel_path = file_path.relative_to(root_dir).as_posix()
    # Gunakan stem unik berbasis relative path jika terdapat subfolder
    image_id = rel_path.rsplit(".", 1)[0].replace("/", "__")
    return ImageMeta(
        image_id=image_id,
        relative_path=rel_path,
        texture_score=tex,
        mean_intensity=mean_i,
        std_intensity=std_i,
    )


def discover_image_files(data_dir: Path) -> list[Path]:
    """Menemukan seluruh berkas citra lossless secara terurut dan deterministik."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {data_dir}")

    files = sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in LOSSLESS_EXTENSIONS
    )
    if not files:
        raise DatasetError(
            f"Tidak ditemukan berkas citra ({', '.join(sorted(LOSSLESS_EXTENSIONS))}) di {data_dir}."
        )
    return files


def scan_dataset_population(
    data_dir: Path,
    *,
    expected_size: int = DEFAULT_CONFIG.stego.image_size,
    window_size: int = DEFAULT_CONFIG.stego.variance_window,
    workers: int|None = None,
) -> list[ImageMeta]:
    """Memindai seluruh populasi citra di data_dir dan menghitung skor teksturnya."""
    files = discover_image_files(data_dir)
    tasks = [(p, data_dir, expected_size, window_size) for p in files]

    max_workers = max(1, (os.cpu_count() or 1) - 1) if workers is None else max(1, workers)
    effective_workers = min(max_workers, len(tasks))

    if effective_workers == 1 or len(tasks) < 32:
        metas = [_inspect_single_file(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as executor:
            metas = list(executor.map(_inspect_single_file, tasks, chunksize=32))

    return metas


# ---------------------------------------------------------------------------
# Stratified Random Sampling & Manajemen Manifes CSV
# ---------------------------------------------------------------------------

def _stratum_label(idx: int, num_strata: int) -> str:
    if num_strata == len(STRATUM_NAMES):
        return STRATUM_NAMES[idx]
    return f"STRATUM_{idx + 1}_OF_{num_strata}"


def stratified_sample(
    population: Sequence[ImageMeta],
    *,
    sample_size: int = DEFAULT_CONFIG.evaluation.dataset_sample_size,
    num_strata: int = 5,
    seed: int = DEFAULT_CONFIG.evaluation.random_seed,
) -> list[SampledImageEntry]:
    """Mengambil sampel acak terstratifikasi seimbang berdasarkan kuantil tekstur."""
    pop_size = len(population)
    if pop_size == 0:
        raise DatasetError("Populasi dataset kosong.")
    if sample_size <= 0 or sample_size > pop_size:
        raise ValueError(
            f"sample_size ({sample_size}) harus berada pada rentang 1..{pop_size}."
        )
    if num_strata < 1 or num_strata > pop_size:
        raise ValueError(
            f"num_strata ({num_strata}) harus berada pada rentang 1..{pop_size}."
        )

    # Urutkan deterministik berdasarkan (texture_score, relative_path) sebelum bagi kuantil
    ordered = sorted(population, key=lambda m: (m.texture_score, m.relative_path))
    strata_buckets = [list(chunk) for chunk in np.array_split(ordered, num_strata)]

    # Distribusi kuota sampel merata per stratum dengan penyesuaian kapasitas bucket
    base_quota, remainder = divmod(sample_size, num_strata)
    quotas = [base_quota + (1 if i < remainder else 0) for i in range(num_strata)]

    rng = np.random.default_rng(seed)
    selected: list[SampledImageEntry] = []

    for s_idx, (bucket, quota) in enumerate(zip(strata_buckets, quotas)):
        if quota > len(bucket):
            raise DatasetError(
                f"Kuota stratum {s_idx + 1} ({quota}) melebihi isi stratum ({len(bucket)})."
            )
        chosen_positions = sorted(int(i) for i in rng.choice(len(bucket), size=quota, replace=False))
        label = _stratum_label(s_idx, num_strata)
        for pos in chosen_positions:
            meta = bucket[pos]
            selected.append(
                SampledImageEntry(
                    image_id=meta.image_id,
                    relative_path=meta.relative_path,
                    stratum_index=s_idx + 1,
                    stratum_label=label,
                    texture_score=meta.texture_score,
                    mean_intensity=meta.mean_intensity,
                    std_intensity=meta.std_intensity,
                )
            )

    # Urutkan akhir secara deterministik menurut stratum lalu image_id
    selected.sort(key=lambda e: (e.stratum_index, e.image_id))
    return selected


def save_manifest(entries: Sequence[SampledImageEntry], manifest_path: Path) -> Path:
    """Menyimpan daftar sampel terstratifikasi ke berkas CSV manifes."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "image_id": entry.image_id,
                    "relative_path": entry.relative_path,
                    "stratum_index": entry.stratum_index,
                    "stratum_label": entry.stratum_label,
                    "texture_score": f"{entry.texture_score:.4f}",
                    "mean_intensity": f"{entry.mean_intensity:.4f}",
                    "std_intensity": f"{entry.std_intensity:.4f}",
                }
            )
    return manifest_path


def load_manifest(manifest_path: Path) -> list[SampledImageEntry]:
    """Membaca kembali daftar sampel terstratifikasi dari berkas CSV manifes."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Berkas manifes tidak ditemukan: {manifest_path}")

    entries: list[SampledImageEntry] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(
                SampledImageEntry(
                    image_id=row["image_id"],
                    relative_path=row["relative_path"],
                    stratum_index=int(row["stratum_index"]),
                    stratum_label=row["stratum_label"],
                    texture_score=float(row["texture_score"]),
                    mean_intensity=float(row["mean_intensity"]),
                    std_intensity=float(row["std_intensity"]),
                )
            )
    if not entries:
        raise DatasetError(f"Berkas manifes kosong: {manifest_path}")
    return entries


def load_images_from_manifest(
    manifest_path: Path,
    data_dir: Path,
    *,
    expected_size: int = DEFAULT_CONFIG.stego.image_size,
    limit: int|None = None,
) -> list[tuple[str, NDArray[np.uint8]]]:
    """Memuat seluruh matriks citra 512x512 sesuai urutan eksak berkas manifes."""
    entries = load_manifest(manifest_path)
    if limit is not None:
        entries = entries[:limit]

    images: list[tuple[str, NDArray[np.uint8]]] = []
    for entry in entries:
        img_path = data_dir / entry.relative_path
        if not img_path.exists():
            raise FileNotFoundError(
                f"Citra pada manifes tidak ditemukan: {img_path} (root={data_dir})"
            )
        arr = load_strict_grayscale_image(img_path, expected_size=expected_size)
        images.append((entry.image_id, arr))
    return images


def summarize_manifest(entries: Sequence[SampledImageEntry]) -> dict[str, dict[str, float]]:
    """Menghitung ringkasan jumlah & rentang skor tekstur per stratum untuk Bab IV."""
    grouped: dict[str, list[float]] = {}
    for entry in entries:
        grouped.setdefault(entry.stratum_label, []).append(entry.texture_score)

    summary: dict[str, dict[str, float]] = {}
    for label, scores in grouped.items():
        arr = np.asarray(scores, dtype=np.float64)
        summary[label] = {
            "count": float(len(scores)),
            "min_texture": float(arr.min()),
            "mean_texture": float(arr.mean()),
            "max_texture": float(arr.max()),
        }
    return summary


# ---------------------------------------------------------------------------
# Entrypoint CLI Pembuatan Manifes Sampel BOSSbase
# ---------------------------------------------------------------------------

def _parse_args(argv: Sequence[str]|None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membuat manifes sampel acak terstratifikasi untuk dataset BOSSbase 1.01."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder root yang berisi citra lossless 512x512 (PGM/PNG).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_CONFIG.evaluation.dataset_sample_size,
        help=f"Jumlah citra yang diambil (default: {DEFAULT_CONFIG.evaluation.dataset_sample_size}).",
    )
    parser.add_argument(
        "--strata",
        type=int,
        default=5,
        help="Jumlah strata kuantil kompleksitas tekstur (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG.evaluation.random_seed,
        help=f"Seed acak deterministik (default: {DEFAULT_CONFIG.evaluation.random_seed}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Jumlah proses paralel CPU saat memindai populasi.",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/bossbase_500_manifest.csv"),
        help="Jalur keluaran berkas manifes CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]|None = None) -> None:
    args = _parse_args(argv)
    print(f"=== Memindai Populasi Dataset: {args.data_dir} ===")
    population = scan_dataset_population(args.data_dir, workers=args.workers)
    print(f"Total citra valid 512x512 grayscale ditemukan: {len(population)}")

    selected = stratified_sample(
        population,
        sample_size=args.sample_size,
        num_strata=args.strata,
        seed=args.seed,
    )
    save_manifest(selected, args.output_manifest)

    print(f"Manifes tersimpan: {args.output_manifest} ({len(selected)} citra)")
    print("\nDistribusi Strata Kompleksitas Tekstur (Varians Lokal 3x3):")
    print(f"{'Stratum':<20} | {'Jumlah':>6} | {'Min Var':>9} | {'Mean Var':>9} | {'Max Var':>9}")
    print("-" * 64)
    for label, stats in summarize_manifest(selected).items():
        print(
            f"{label:<20} | {int(stats['count']):>6} | "
            f"{stats['min_texture']:>9.2f} | {stats['mean_texture']:>9.2f} | {stats['max_texture']:>9.2f}"
        )


if __name__ == "__main__":
    main()

"""
== Engineering Remarks ==
1. Mengapa load_strict_grayscale_image menolak mode selain 'L'?:
    Alih-alih diam-diam mengonversi citra RGB/16-bit menjadi 8-bit grayscale, penolakan eksplisit memastikan populasi uji benar-benar mematuhi spesifikasi proposal (lossless 8-bit grayscale $512\times 512$) tanpa artefak konversi warna tersembunyi.
2. Keuntungan chunksize=32 pada ProcessPoolExecutor.map:
    Saat memindai 10.000 berkas BOSSbase nanti, mengirim satu berkas per tugas IPC terlalu boros overhead. Mengelompokkan 32 berkas per chunk menjaga semua core CPU sibuk penuh sehingga pemindaian 10.000 berkas tuntas hanya dalam hitungan detik.
3. Nilai tambah untuk Bab III/IV Tesis:
    Ringkasan distribusi 5 strata (summarize_manifest) bisa langsung Anda sajikan sebagai tabel karakteristik sampel BOSSbase 1.01—membuktikan secara kuantitatif bahwa 500 citra uji Anda merepresentasikan spektrum citra polos hingga kompleks secara seimbang.
"""
