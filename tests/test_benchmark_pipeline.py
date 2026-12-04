"""Integration test untuk pipeline benchmark dan generator laporan Bab IV."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.data import camera, coins

from experiments.generate_reports import generate_all_reports
from experiments.run_benchmark import run_benchmark


def _resize_512(arr: np.ndarray) -> np.ndarray:
    img = Image.fromarray(arr).convert("L").resize((512, 512), resample=Image.Resampling.BICUBIC)
    return np.array(img, dtype=np.uint8)


def test_benchmark_and_report_pipeline_end_to_end(tmp_path: Path) -> None:
    sample_images = [
        ("camera", _resize_512(camera())),
        ("coins", _resize_512(coins())),
    ]

    run_benchmark(
        images=sample_images,
        output_dir=tmp_path,
        workers=1,
        base_seed=42,
        dataset_label="pytest_mini",
    )

    trials_csv = tmp_path / "raw_trials.csv"
    security_csv = tmp_path / "security_checks.csv"
    assert trials_csv.exists()
    assert security_csv.exists()
    assert (tmp_path / "run_metadata.json").exists()

    df = pd.read_csv(trials_csv)
    # 2 citra x (3 profil RS + 1 baseline) x 9 skenario (S0..S7b) = 72 baris
    assert len(df) == 72

    # Jaminan keamanan inti: 0% silent corruption pada seluruh percobaan skema usulan
    proposed_df = df[df["scheme"] == "PROPOSED_DWTDCT_RS"]
    assert proposed_df["silent_corruption"].sum() == 0

    # Baseline wajib mengalami silent corruption pada JPEG Q90 & S7b
    base_q90 = df[(df["scheme"] == "BASELINE_SESAME_LSB") & (df["scenario"] == "S1_JPEG_Q90")]
    assert base_q90["silent_corruption"].all()

    # Hasilkan seluruh tabel & 5 grafik 300 DPI
    generate_all_reports(tmp_path)

    expected_tables = (
        "table1_imperceptibility_overhead.md",
        "table2_robustness_summary.md",
        "table3_security_functional.md",
        "table4_bonneau_mapping.md",
    )
    for name in expected_tables:
        assert (tmp_path / "tables" / name).exists()

    expected_figures = (
        "fig1_recovery_success_rate.png",
        "fig2_ber_comparison.png",
        "fig3_imperceptibility_tradeoff.png",
        "fig4_security_outcomes_s7.png",
        "fig5_computational_overhead.png",
    )
    for name in expected_figures:
        fig_file = tmp_path / "figures" / name
        assert fig_file.exists() and fig_file.stat().st_size > 10_000
