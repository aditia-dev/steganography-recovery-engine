"""Analisis per Stratum Tekstur dan Uji Ablasi Parameter QIM Delta (51.0 vs 54.0).

Menggabungkan raw_trials.csv dengan manifes stratifikasi BOSSbase 1.01 untuk
memetakan performa PSNR, SSIM, Raw SER, dan R_succ melintasi 5 stratum tekstur,
serta membandingkan hasil utama (--primary-dir) melawan uji ablasi (--ablation-dir).

Contoh pemakaian:
    # Analisis stratum + uji ablasi sekaligus:
    python -m experiments.analyze_strata_and_ablation \
        --primary-dir experiments/results/bossbase_500 \
        --ablation-dir experiments/results/bossbase_500_d54 \
        --manifest data/bossbase_500_manifest.csv \
        --output-dir experiments/results/bossbase_500_analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.generate_reports import _df_to_markdown


PROFILES_ORDER: tuple[str, ...] = ("LIGHT", "MEDIUM", "HIGH")

SHORT_STRATUM_LABELS: dict[str, str] = {
    "S1_VERY_SMOOTH": "S1\nVery Smooth",
    "S2_SMOOTH": "S2\nSmooth",
    "S3_MEDIUM": "S3\nMedium",
    "S4_TEXTURED": "S4\nTextured",
    "S5_HIGHLY_TEXTURED": "S5\nHighly Textured",
}


# ---------------------------------------------------------------------------
# Pemuatan Data Aman (Anti-Mismatch Tipe image_id)
# ---------------------------------------------------------------------------

def _load_trials_and_meta(run_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    trials_path = run_dir / "raw_trials.csv"
    meta_path = run_dir / "run_metadata.json"
    if not trials_path.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {trials_path}")

    # Paksa image_id sebagai string agar merge 100% cocok dengan manifes BOSSbase
    df = pd.read_csv(trials_path, dtype={"image_id": str})
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return df, meta


def _load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Berkas manifes tidak ditemukan: {manifest_path}")
    return pd.read_csv(manifest_path, dtype={"image_id": str})


def _delta_label(meta: dict[str, Any], fallback_name: str) -> str:
    delta = meta.get("stego_config", {}).get("qim_delta")
    wavelet = meta.get("stego_config", {}).get("wavelet", "db4")
    if delta is not None:
        return f"{wavelet} (Δ={float(delta):.1f})"
    return fallback_name


# ---------------------------------------------------------------------------
# Bagian A: Analisis Kausal per Stratum Tekstur
# ---------------------------------------------------------------------------

def analyze_by_stratum(
    trials_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta: dict[str, Any],
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menghitung metrik PSNR, SSIM, Q50, dan Crop 10% per stratum tekstur."""
    proposed = trials_df[trials_df["scheme"] == "PROPOSED_DWTDCT_RS"].copy()
    merged = proposed.merge(
        manifest_df[["image_id", "stratum_index", "stratum_label", "texture_score"]],
        on="image_id",
        how="inner",
        validate="many_to_one",
    )
    if merged.empty:
        raise ValueError("Merge raw_trials.csv dan manifest menghasilkan 0 baris. Periksa kolom image_id.")

    strata_ordered = (
        merged[["stratum_index", "stratum_label"]]
        .drop_duplicates()
        .sort_values("stratum_index")
        .to_records(index=False)
    )

    # Tabel 5: Fokus detail pada profil produksi RS-HIGH (2t=128)
    high_df = merged[merged["rs_profile"] == "HIGH"]
    rows_high: list[dict[str, Any]] = []

    for s_idx, s_label in strata_ordered:
        sub = high_df[high_df["stratum_index"] == s_idx]
        s0 = sub[sub["scenario"] == "S0_NO_ATTACK"]
        q75 = sub[sub["scenario"] == "S2_JPEG_Q75"]
        q50 = sub[sub["scenario"] == "S3_JPEG_Q50"]
        crop = sub[sub["scenario"] == "S6_CROP_10PCT"]

        rows_high.append(
            {
                "Stratum": str(s_label),
                "N": int(len(s0)),
                "Mean Var 3x3": round(float(s0["texture_score"].mean()), 2),
                "Mean PSNR (dB)": round(float(s0["psnr_db"].mean()), 2),
                "Min PSNR (dB)": round(float(s0["psnr_db"].min()), 2),
                "Mean SSIM": round(float(s0["ssim"].mean()), 4),
                "Min SSIM": round(float(s0["ssim"].min()), 4),
                "Q75 R_succ (%)": round(float(q75["success"].mean()) * 100.0, 1),
                "Q50 R_succ (%)": round(float(q50["success"].mean()) * 100.0, 1),
                "Q50 Raw SER": round(float(q50["raw_ser"].mean()), 4),
                "Crop10 R_succ (%)": round(float(crop["success"].mean()) * 100.0, 1),
                "Crop10 Raw SER": round(float(crop["raw_ser"].mean()), 4),
            }
        )

    t5 = pd.DataFrame(rows_high)
    t5.to_csv(tables_dir / "table5_stratum_texture_analysis.csv", index=False)
    (tables_dir / "table5_stratum_texture_analysis.md").write_text(
        f"# Tabel 5: Analisis Performa RS-HIGH per Stratum Tekstur ({_delta_label(meta, 'Primary')})\n\n"
        + _df_to_markdown(t5),
        encoding="utf-8",
    )

    # Tabel 5b: Perbandingan lintas profil RS (LIGHT, MEDIUM, HIGH) untuk Q50 & Crop 10%
    rows_all: list[dict[str, Any]] = []
    for s_idx, s_label in strata_ordered:
        row: dict[str, Any] = {"Stratum": str(s_label)}
        for prof in PROFILES_ORDER:
            sub_p = merged[(merged["stratum_index"] == s_idx) & (merged["rs_profile"] == prof)]
            row[f"{prof} Q50 (%)"] = round(
                float(sub_p[sub_p["scenario"] == "S3_JPEG_Q50"]["success"].mean()) * 100.0, 1
            )
            row[f"{prof} Crop10 (%)"] = round(
                float(sub_p[sub_p["scenario"] == "S6_CROP_10PCT"]["success"].mean()) * 100.0, 1
            )
        rows_all.append(row)

    t5b = pd.DataFrame(rows_all)
    t5b.to_csv(tables_dir / "table5b_stratum_all_profiles.csv", index=False)
    (tables_dir / "table5b_stratum_all_profiles.md").write_text(
        f"# Tabel 5b: R_succ Q50 dan Crop 10% Antar Profil RS per Stratum ({_delta_label(meta, 'Primary')})\n\n"
        + _df_to_markdown(t5b),
        encoding="utf-8",
    )

    # Grafik 6 (300 DPI): Pengaruh Stratum Tekstur terhadap Kualitas Visual & Ketahanan
    _plot_fig6_stratum(t5, t5b, meta, figures_dir)
    return t5, t5b


def _plot_fig6_stratum(
    t5: pd.DataFrame,
    t5b: pd.DataFrame,
    meta: dict[str, Any],
    figures_dir: Path,
) -> None:
    x = np.arange(len(t5))
    x_labels = [SHORT_STRATUM_LABELS.get(s, s) for s in t5["Stratum"]]
    min_ssim_target = float(meta.get("evaluation_targets", {}).get("min_ssim", 0.98))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    # Panel A: Mean SSIM & Min SSIM (sumbu kiri) + Mean PSNR (sumbu kanan)
    l1 = ax1.plot(x, t5["Mean SSIM"], marker="o", linewidth=2.0, color="#1B4F72", label="Mean SSIM")
    l2 = ax1.plot(x, t5["Min SSIM"], marker="s", linestyle="--", linewidth=1.6, color="#5DADE2", label="Min SSIM")
    l3 = ax1.axhline(min_ssim_target, color="#C0392B", linestyle=":", linewidth=1.4, label=f"Target SSIM >= {min_ssim_target:.2f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("SSIM", fontsize=10, color="#1B4F72")
    ax1.set_ylim(min(0.92, float(t5["Min SSIM"].min()) - 0.015), 1.005)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(x, t5["Mean PSNR (dB)"], marker="^", linewidth=1.8, color="#27AE60", label="Mean PSNR (dB)")
    ax1_r.set_ylabel("Mean PSNR (dB)", fontsize=10, color="#27AE60")
    ax1_r.set_ylim(39.5, max(43.5, float(t5["Mean PSNR (dB)"].max()) + 1.0))

    lines = l1 + l2 + [l3] + l4
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, fontsize=8, loc="lower right", frameon=True)
    ax1.set_title("A. Kualitas Visual (RS-HIGH) per Stratum Tekstur", fontsize=10.5)

    # Panel B: R_succ (%) pada Q50 dan Crop 10% per Stratum
    width = 0.27
    b1 = ax2.bar(x - width, t5["Q50 R_succ (%)"], width, label="RS-HIGH: JPEG Q50", color="#1B4F72")
    b2 = ax2.bar(x, t5["Crop10 R_succ (%)"], width, label="RS-HIGH: Crop 10%", color="#1ABC9C")
    b3 = ax2.bar(x + width, t5b["MEDIUM Crop10 (%)"], width, label="RS-MEDIUM: Crop 10%", color="#5DADE2")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_ylabel("Extraction Success Rate, $R_{succ}$ (%)", fontsize=10)
    # Ruang atas y=110..126 khusus untuk legenda horizontal agar batang S5 100% bebas hambatan
    ax2.set_ylim(0, 126)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=True)
    ax2.set_title("B. Ketahanan Q50 & Crop 10% per Stratum Tekstur", fontsize=10.5)

    fig.suptitle(
        f"Pengaruh Kompleksitas Tekstur Citra (BOSSbase 1.01, N=500) — {_delta_label(meta, 'Primary')}",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig6_stratum_texture_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Bagian B: Perbandingan Uji Ablasi (Delta 51.0 vs Delta 54.0)
# ---------------------------------------------------------------------------

def compare_ablation_runs(
    primary_df: pd.DataFrame,
    primary_meta: dict[str, Any],
    ablation_df: pd.DataFrame,
    ablation_meta: dict[str, Any],
    tables_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Membandingkan performa penuh antara konfigurasi utama dan konfigurasi ablasi."""
    lbl_a = _delta_label(primary_meta, "Primary (Δ=51.0)")
    lbl_b = _delta_label(ablation_meta, "Ablation (Δ=54.0)")

    min_psnr_t = float(primary_meta.get("evaluation_targets", {}).get("min_psnr_db", 40.0))
    min_ssim_t = float(primary_meta.get("evaluation_targets", {}).get("min_ssim", 0.98))

    rows: list[dict[str, Any]] = []
    for prof in PROFILES_ORDER:
        for cfg_label, df in ((lbl_a, primary_df), (lbl_b, ablation_df)):
            sub = df[(df["scheme"] == "PROPOSED_DWTDCT_RS") & (df["rs_profile"] == prof)]
            s0 = sub[sub["scenario"] == "S0_NO_ATTACK"]

            def _succ(sc: str) -> float:
                return round(float(sub[sub["scenario"] == sc]["success"].mean()) * 100.0, 2)

            mean_psnr = round(float(s0["psnr_db"].mean()), 2)
            min_psnr = round(float(s0["psnr_db"].min()), 2)
            mean_ssim = round(float(s0["ssim"].mean()), 4)
            min_ssim = round(float(s0["ssim"].min()), 4)
            mean_t = round(float(s0["embed_time_ms"].mean() + sub["recover_time_ms"].mean()), 2)
            silent_pct = round(float(sub["silent_corruption"].mean()) * 100.0, 2)

            visual_ok = mean_psnr >= min_psnr_t and mean_ssim >= min_ssim_t
            strict_min_ok = min_psnr >= min_psnr_t

            rows.append(
                {
                    "Profil RS": prof,
                    "Konfigurasi": cfg_label,
                    "Mean PSNR": mean_psnr,
                    "Min PSNR": min_psnr,
                    "Mean SSIM": mean_ssim,
                    "Min SSIM": min_ssim,
                    "Q90 (%)": _succ("S1_JPEG_Q90"),
                    "Q75 (%)": _succ("S2_JPEG_Q75"),
                    "Q50 (%)": _succ("S3_JPEG_Q50"),
                    "Q30 (%)": _succ("S4_JPEG_Q30"),
                    "Noise (%)": _succ("S5_GAUSSIAN_NOISE"),
                    "Crop10 (%)": _succ("S6_CROP_10PCT"),
                    "Silent (%)": silent_pct,
                    "T_total (ms)": mean_t,
                    "Status Visual": (
                        "PASS (Strict)"
                        if (visual_ok and strict_min_ok)
                        else ("PASS (Mean)" if visual_ok else "BELOW TARGET")
                    ),
                }
            )

    t6 = pd.DataFrame(rows)
    t6.to_csv(tables_dir / "table6_ablation_delta_comparison.csv", index=False)
    (tables_dir / "table6_ablation_delta_comparison.md").write_text(
        f"# Tabel 6: Uji Ablasi Parameter QIM — {lbl_a} vs {lbl_b} (BOSSbase 1.01, N=500)\n\n"
        + _df_to_markdown(t6),
        encoding="utf-8",
    )

    _plot_fig7_ablation(t6, lbl_a, lbl_b, min_psnr_t, min_ssim_t, figures_dir)
    return t6


def _plot_fig7_ablation(
    t6: pd.DataFrame,
    lbl_a: str,
    lbl_b: str,
    min_psnr_t: float,
    min_ssim_t: float,
    figures_dir: Path,
) -> None:
    df_a = t6[t6["Konfigurasi"] == lbl_a].set_index("Profil RS").loc[list(PROFILES_ORDER)]
    df_b = t6[t6["Konfigurasi"] == lbl_b].set_index("Profil RS").loc[list(PROFILES_ORDER)]

    x = np.arange(len(PROFILES_ORDER))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)

    # Panel A: Perbandingan R_succ JPEG Q50 antar profil
    b1 = ax1.bar(x - width / 2, df_a["Q50 (%)"], width, label=lbl_a, color="#2E86C1")
    b2 = ax1.bar(x + width / 2, df_b["Q50 (%)"], width, label=lbl_b, color="#E67E22")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"RS-{p}" for p in PROFILES_ORDER], fontsize=9.5)
    ax1.set_ylabel("JPEG Q50 $R_{succ}$ (%)", fontsize=10)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax1.set_title("A. Lonjakan Ketahanan JPEG Q50 (S3)", fontsize=10.5)

    # Panel B: Trade-off Mean PSNR & Min PSNR terhadap batas 40 dB
    ax2.plot(x, df_a["Mean PSNR"], marker="o", linewidth=2.0, color="#2E86C1", label=f"Mean PSNR — {lbl_a}")
    ax2.plot(x, df_a["Min PSNR"], marker="o", linestyle="--", linewidth=1.5, color="#85C1E9", label=f"Min PSNR — {lbl_a}")
    ax2.plot(x, df_b["Mean PSNR"], marker="s", linewidth=2.0, color="#E67E22", label=f"Mean PSNR — {lbl_b}")
    ax2.plot(x, df_b["Min PSNR"], marker="s", linestyle="--", linewidth=1.5, color="#F5B041", label=f"Min PSNR — {lbl_b}")
    ax2.axhline(min_psnr_t, color="#C0392B", linestyle=":", linewidth=1.5, label=f"Ambang PSNR >= {min_psnr_t:.0f} dB")

    # Tempatkan anotasi SSIM di bawah titik Min PSNR terbawah agar bebas dari garis & bingkai sumbu
    for i, prof in enumerate(PROFILES_ORDER):
        y_anchor = min(float(df_a.loc[prof, "Min PSNR"]), float(df_b.loc[prof, "Min PSNR"]))
        ax2.annotate(
            f"SSIM:\n{df_a.loc[prof, 'Mean SSIM']:.4f} vs {df_b.loc[prof, 'Mean SSIM']:.4f}",
            xy=(x[i], y_anchor),
            xytext=(0, -10),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.3,
            color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D5D8DC", alpha=0.92),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"RS-{p}" for p in PROFILES_ORDER], fontsize=9.5)
    ax2.set_xlim(-0.38, 2.38)
    ax2.set_ylabel("PSNR (dB)", fontsize=10)
    ax2.set_ylim(37.8, 45.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax2.set_title(f"B. Trade-off PSNR & SSIM (Target SSIM >= {min_ssim_t:.2f})", fontsize=10.5)

    fig.suptitle(f"Uji Ablasi Langkah Kuantisasi Scalar QIM: {lbl_a} vs {lbl_b}", fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig7_ablation_delta_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_args(argv: Sequence[str]|None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analisis per stratum tekstur BOSSbase dan perbandingan uji ablasi QIM delta."
    )
    parser.add_argument(
        "--primary-dir",
        type=Path,
        default=Path("experiments/results/bossbase_500"),
        help="Direktori hasil benchmark utama (default: delta 51.0).",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Direktori hasil benchmark uji ablasi (mis. experiments/results/bossbase_500_d54).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/bossbase_500_manifest.csv"),
        help="Jalur berkas manifes 500 sampel terstratifikasi BOSSbase.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/bossbase_500_analysis"),
        help="Direktori tujuan tabel dan grafik analisis lanjutan.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]|None = None) -> None:
    args = _parse_args(argv)
    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    primary_df, primary_meta = _load_trials_and_meta(args.primary_dir)
    manifest_df = _load_manifest(args.manifest)

    t5, _t5b = analyze_by_stratum(primary_df, manifest_df, primary_meta, tables_dir, figures_dir)
    print("\n=== Tabel 5: Performa RS-HIGH per Stratum Tekstur ===")
    print(_df_to_markdown(t5))

    if args.ablation_dir is not None:
        ablation_df, ablation_meta = _load_trials_and_meta(args.ablation_dir)
        t6 = compare_ablation_runs(
            primary_df,
            primary_meta,
            ablation_df,
            ablation_meta,
            tables_dir,
            figures_dir,
        )
        print("=== Tabel 6: Perbandingan Uji Ablasi QIM Delta ===")
        print(_df_to_markdown(t6))

    print(f"Selesai! Tabel disimpan di: {tables_dir} | Grafik disimpan di: {figures_dir}")


if __name__ == "__main__":
    main()


"""
== Engineering Remarks ==
1. Pencegahan silent mismatch pada pd.merge:
    Nama berkas BOSSbase umumnya berupa angka murni (1.pgm–10000.pgm). Memaksa dtype={"image_id": str} saat membaca raw_trials.csv dan bossbase_500_manifest.csv disertai validate="many_to_one" mencegah kegagalan penggabungan atau duplikasi baris akibat perbedaan inferensi tipe (int64 vs object).
2. Pemisahan direktori hasil:
    Menyimpan hasil $Delta = 54{,}0$ di bossbase_500_d54 menjaga data utama $Delta = 51{,}0$ tidak tertimpa, sehingga Anda bebas memilih konfigurasi final mana yang dijadikan skema utama di Bab IV sambil menampilkan yang lain sebagai bukti sensitivity/ablation study.
"""
