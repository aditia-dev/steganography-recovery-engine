"""Unit test untuk src/dataset_loader.py (Stratified Sampling & Manifest Loader)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dataset_loader import (
    DatasetError,
    load_images_from_manifest,
    load_manifest,
    save_manifest,
    scan_dataset_population,
    stratified_sample,
    summarize_manifest,
)


def _create_synthetic_bossbase(root: Path, count: int = 25) -> None:
    """Membuat populasi sintetis 512x512 PGM & PNG dengan variasi tekstur bertingkat."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    for i in range(count):
        # Semakin besar indeks, semakin tinggi amplitudo tekstur (varians lokal 3x3)
        noise_scale = 2.0 + i * 3.0
        base = 128.0 + rng.normal(0.0, noise_scale, size=(512, 512))
        arr = np.clip(np.rint(base), 0, 255).astype(np.uint8)
        ext = ".pgm" if i % 2 == 0 else ".png"
        Image.fromarray(arr, mode="L").save(root / f"img_{i:04d}{ext}")


def test_stratified_sampling_is_balanced_and_deterministic(tmp_path: Path) -> None:
    data_dir = tmp_path / "bossbase_sim"
    _create_synthetic_bossbase(data_dir, count=25)

    pop = scan_dataset_population(data_dir, workers=1)
    assert len(pop) == 25

    sample_a = stratified_sample(pop, sample_size=10, num_strata=5, seed=42)
    sample_b = stratified_sample(pop, sample_size=10, num_strata=5, seed=42)
    sample_diff_seed = stratified_sample(pop, sample_size=10, num_strata=5, seed=99)

    # Identik pada seed sama, berbeda pada seed lain
    assert sample_a == sample_b
    assert [e.image_id for e in sample_a] != [e.image_id for e in sample_diff_seed]

    # Tepat 2 citra per stratum (total 10 citra melintasi 5 strata)
    summary = summarize_manifest(sample_a)
    assert len(summary) == 5
    assert all(int(stats["count"]) == 2 for stats in summary.values())

    # Mean tekstur harus meningkat secara monoton dari stratum 1 -> 5
    means = [stats["mean_texture"] for stats in summary.values()]
    assert means == sorted(means)


def test_manifest_save_reload_and_image_loading_roundtrip(tmp_path: Path) -> None:
    data_dir = tmp_path / "bossbase_sim"
    _create_synthetic_bossbase(data_dir, count=15)

    pop = scan_dataset_population(data_dir, workers=1)
    selected = stratified_sample(pop, sample_size=10, num_strata=5, seed=42)

    manifest_path = tmp_path / "bossbase_manifest.csv"
    save_manifest(selected, manifest_path)

    reloaded_entries = load_manifest(manifest_path)
    assert len(reloaded_entries) == 10
    assert [e.image_id for e in reloaded_entries] == [e.image_id for e in selected]

    loaded_images = load_images_from_manifest(manifest_path, data_dir)
    assert len(loaded_images) == 10
    for (img_id, arr), entry in zip(loaded_images, selected):
        assert img_id == entry.image_id
        assert arr.shape == (512, 512)
        assert arr.dtype == np.uint8


def test_loader_rejects_rgb_and_wrong_resolution_images(tmp_path: Path) -> None:
    # 1. Citra RGB 3 kanal harus ditolak
    rgb_dir = tmp_path / "bad_rgb"
    rgb_dir.mkdir()
    Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8), mode="RGB").save(rgb_dir / "rgb.png")
    with pytest.raises(DatasetError):
        scan_dataset_population(rgb_dir, workers=1)

    # 2. Resolusi bukan 512x512 harus ditolak
    small_dir = tmp_path / "bad_size"
    small_dir.mkdir()
    Image.fromarray(np.zeros((256, 256), dtype=np.uint8), mode="L").save(small_dir / "small.pgm")
    with pytest.raises(DatasetError):
        scan_dataset_population(small_dir, workers=1)
