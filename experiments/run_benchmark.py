"""Pipeline eksperimen batch paralel untuk evaluasi Skema Usulan vs Baseline LSB.

Mengeksekusi pengujian ketahanan S0-S7b untuk tiga profil Reed-Solomon
(LIGHT 2t=32, MEDIUM 2t=64, HIGH 2t=128) dan pembanding baseline 1-LSB
Sesame Auth, ditambah uji keamanan fungsional (anti-replay, expiry, dan
cross-account AAD).

Contoh pemakaian:
    # Dry-run cepat pada 12 citra pilot bawaan scikit-image:
    python -m experiments.run_benchmark --mode pilot --output-dir experiments/results/pilot

    # Eksperimen penuh pada folder citra 512x512 (mis. BOSSbase nanti):
    python -m experiments.run_benchmark --mode dir --data-dir data/bossbase --limit 500 --output-dir experiments/results/bossbase
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from experiments.tune_qim_delta import load_pilot_images
from src.attacks import ALL_ROBUSTNESS_SCENARIOS, prepare_attack
from src.baseline_lsb import SesameBaselineEngine
from src.config import DEFAULT_CONFIG, EngineConfig, RSProfile
from src.dataset_loader import load_images_from_manifest
from src.metrics import compute_ber, compute_psnr, compute_ser, compute_ssim
from src.recovery_engine import PasswordlessRecoveryEngine, RecoveryStatus
from src.token_builder import generate_simulated_biometric_uuid

# Kunci publik RSA-2048 SubjectPublicKeyInfo (DER) berukuran tepat 294 byte
SIMULATED_RSA_2048_DER = (b"RSA2048-SPKI-DER-BENCHMARK-MATERIAL-" * 9)[:294]
FIXED_ISSUED_AT = 1_750_000_000
VALID_EXTENSIONS = frozenset({".png", ".pgm", ".bmp", ".tif", ".tiff"})


TRIAL_FIELDNAMES: tuple[str, ...] = (
    "image_id",
    "scheme",
    "rs_profile",
    "rs_nsym",
    "scenario",
    "psnr_db",
    "ssim",
    "raw_ber",
    "raw_ser",
    "post_rs_ber",
    "status",
    "success",
    "detected_failure",
    "rejected_tampering",
    "silent_corruption",
    "corrected_symbols",
    "embed_time_ms",
    "recover_time_ms",
    "total_time_ms",
)

SECURITY_FIELDNAMES: tuple[str, ...] = (
    "image_id",
    "scheme",
    "check_name",
    "expected_blocked",
    "actual_blocked",
    "status",
    "passed",
)


# ---------------------------------------------------------------------------
# Worker Tunggal per Citra (Top-Level agar Pickle-Safe untuk Multiprocessing)
# ---------------------------------------------------------------------------

def _evaluate_single_image(
    task: tuple[int, str, NDArray[np.uint8], EngineConfig, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Menjalankan seluruh skenario S0-S7b dan uji fungsional pada satu citra 512x512."""
    img_idx, image_id, cover, config, base_seed = task
    trial_rows: list[dict[str, Any]] = []
    security_rows: list[dict[str, Any]] = []

    bio_uuid = generate_simulated_biometric_uuid()

    # -----------------------------------------------------------------------
    # 1. Evaluasi Skema Usulan untuk 3 Profil RS (LIGHT, MEDIUM, HIGH)
    # -----------------------------------------------------------------------
    engine = PasswordlessRecoveryEngine(config=config)
    high_enroll_ref = None

    for prof_idx, profile in enumerate(config.rs.profiles):
        uid = f"user_{img_idx}_{profile.name.lower()}"
        enroll_res = engine.enroll(
            user_id=uid,
            account_pubkey_bytes=SIMULATED_RSA_2048_DER,
            biometric_id=bio_uuid,
            cover_image=cover,
            rs_profile=profile,
            issued_at=FIXED_ISSUED_AT,
        )
        if profile == RSProfile.HIGH:
            high_enroll_ref = (uid, enroll_res)

        psnr_db = compute_psnr(cover, enroll_res.stego_image)
        ssim_val = compute_ssim(cover, enroll_res.stego_image)
        expected_rs = enroll_res.protected_payload.rs_bitstream
        expected_enc = enroll_res.protected_payload.encrypted_blob

        for sc_idx, scenario in enumerate(ALL_ROBUSTNESS_SCENARIOS):
            atk_seed = base_seed + img_idx * 1000 + prof_idx * 100 + sc_idx
            atk = prepare_attack(
                enroll_res.stego_image,
                scenario,
                config=config.attacks,
                seed=atk_seed,
            )
            outcome = engine.recover(
                user_id=uid,
                stego_image=atk.attacked_image,
                now=FIXED_ISSUED_AT + 60,
                consume_nonce=False,  # Satu stego-image diuji melintasi seluruh S0-S7b
                pre_rs_hook=atk.pre_rs_hook,
                post_rs_hook=atk.post_rs_hook,
            )

            raw_ber = (
                compute_ber(expected_rs, outcome.extracted_rs_bitstream)
                if outcome.extracted_rs_bitstream is not None
                else float("nan")
            )
            raw_ser = (
                compute_ser(expected_rs, outcome.extracted_rs_bitstream)
                if outcome.extracted_rs_bitstream is not None
                else float("nan")
            )
            post_rs_ber: float|None = (
                compute_ber(expected_enc, outcome.rs_decoded_blob)
                if outcome.rs_decoded_blob is not None
                else None
            )

            # Silent corruption hanya terjadi jika sistem mengklaim SUCCESS padahal token/blob korup
            silent_corruption = bool(
                outcome.success
                and (
                    outcome.recovered_token != enroll_res.token
                    or outcome.rs_decoded_blob != expected_enc
                )
            )
            exact_success = bool(outcome.success and not silent_corruption)

            trial_rows.append(
                {
                    "image_id": image_id,
                    "scheme": "PROPOSED_DWTDCT_RS",
                    "rs_profile": profile.name,
                    "rs_nsym": int(profile),
                    "scenario": scenario.value,
                    "psnr_db": psnr_db,
                    "ssim": ssim_val,
                    "raw_ber": raw_ber,
                    "raw_ser": raw_ser,
                    "post_rs_ber": "" if post_rs_ber is None else post_rs_ber,
                    "status": outcome.status.value,
                    "success": exact_success,
                    "detected_failure": outcome.status == RecoveryStatus.DETECTED_FAILURE,
                    "rejected_tampering": outcome.status == RecoveryStatus.REJECTED_TAMPERING,
                    "silent_corruption": silent_corruption,
                    "corrected_symbols": outcome.total_corrected_symbols,
                    "embed_time_ms": enroll_res.embed_time_ms,
                    "recover_time_ms": outcome.recover_time_ms,
                    "total_time_ms": enroll_res.embed_time_ms + outcome.recover_time_ms,
                }
            )

    # -----------------------------------------------------------------------
    # 2. Uji Keamanan Fungsional Skema Usulan (Anti-Replay, Expiry, Cross-AAD)
    # -----------------------------------------------------------------------
    if high_enroll_ref is not None:
        uid_high, res_high = high_enroll_ref

        # 2a. Token Kadaluarsa (now > expiry_time) -> wajib ditolak
        exp_out = engine.recover(
            uid_high,
            res_high.stego_image,
            now=res_high.token.expiry_time + 1,
            consume_nonce=True,
        )
        security_rows.append(
            {
                "image_id": image_id,
                "scheme": "PROPOSED_DWTDCT_RS",
                "check_name": "EXPIRED_TOKEN_REJECTION",
                "expected_blocked": True,
                "actual_blocked": not exp_out.success,
                "status": exp_out.status.value,
                "passed": exp_out.status == RecoveryStatus.REJECTED_EXPIRED,
            }
        )

        # 2b. Anti-Replay: eksekusi 1 valid (nonce dikonsumsi), eksekusi 2 wajib ditolak
        first_valid = engine.recover(
            uid_high,
            res_high.stego_image,
            now=FIXED_ISSUED_AT + 120,
            consume_nonce=True,
        )
        replay_out = engine.recover(
            uid_high,
            res_high.stego_image,
            now=FIXED_ISSUED_AT + 130,
            consume_nonce=True,
        )
        security_rows.append(
            {
                "image_id": image_id,
                "scheme": "PROPOSED_DWTDCT_RS",
                "check_name": "ANTI_REPLAY_DUPLICATE_NONCE",
                "expected_blocked": True,
                "actual_blocked": not replay_out.success,
                "status": replay_out.status.value,
                "passed": bool(first_valid.success and replay_out.status == RecoveryStatus.REJECTED_REPLAY),
            }
        )

        # 2c. Cross-Account Substitution (stego milik akun A diajukan ke akun B)
        other_uid = f"user_{img_idx}_other"
        engine.enroll(
            user_id=other_uid,
            account_pubkey_bytes=b"OTHER-USER-RSA-2048-KEY-" * 12,
            biometric_id=generate_simulated_biometric_uuid(),
            cover_image=cover,
            rs_profile=RSProfile.HIGH,
            issued_at=FIXED_ISSUED_AT,
        )
        cross_out = engine.recover(
            other_uid,
            res_high.stego_image,
            now=FIXED_ISSUED_AT + 140,
            consume_nonce=True,
        )
        security_rows.append(
            {
                "image_id": image_id,
                "scheme": "PROPOSED_DWTDCT_RS",
                "check_name": "CROSS_ACCOUNT_SUBSTITUTION",
                "expected_blocked": True,
                "actual_blocked": not cross_out.success,
                "status": cross_out.status.value,
                "passed": not cross_out.success,
            }
        )

    # -----------------------------------------------------------------------
    # 3. Evaluasi Pembanding Baseline Sesame Auth (1-LSB Statis, Tanpa ECC/MAC)
    # -----------------------------------------------------------------------
    baseline = SesameBaselineEngine()
    # Muatan mentah Sesame Auth: RSA-2048 DER (294 B) || Encrypted Typing ID (36 B) = 330 B
    raw_sesame_payload = SIMULATED_RSA_2048_DER + bio_uuid.encode("utf-8")
    base_uid = f"baseline_{img_idx}"
    base_enroll = baseline.enroll(base_uid, raw_sesame_payload, cover)
    base_psnr = compute_psnr(cover, base_enroll.stego_image)
    base_ssim = compute_ssim(cover, base_enroll.stego_image)

    for sc_idx, scenario in enumerate(ALL_ROBUSTNESS_SCENARIOS):
        atk_seed = base_seed + img_idx * 1000 + 900 + sc_idx
        atk = prepare_attack(
            base_enroll.stego_image,
            scenario,
            config=config.attacks,
            seed=atk_seed,
        )
        # Baik S7a maupun S7b diteruskan ke bitstream hasil ekstraksi LSB
        bit_hook = atk.pre_rs_hook if atk.pre_rs_hook is not None else atk.post_rs_hook
        base_out = baseline.recover(
            base_uid,
            atk.attacked_image,
            pre_extract_bit_hook=bit_hook,
        )

        trial_rows.append(
            {
                "image_id": image_id,
                "scheme": "BASELINE_SESAME_LSB",
                "rs_profile": "NONE",
                "rs_nsym": 0,
                "scenario": scenario.value,
                "psnr_db": base_psnr,
                "ssim": base_ssim,
                "raw_ber": base_out.raw_ber,
                "raw_ser": base_out.raw_ser,
                "post_rs_ber": base_out.raw_ber,  # Tanpa ECC, post-BER identik raw-BER
                "status": base_out.status,
                "success": base_out.success,
                "detected_failure": False,
                "rejected_tampering": False,
                "silent_corruption": base_out.silent_corruption,
                "corrected_symbols": 0,
                "embed_time_ms": base_enroll.embed_time_ms,
                "recover_time_ms": base_out.recover_time_ms,
                "total_time_ms": base_enroll.embed_time_ms + base_out.recover_time_ms,
            }
        )

    # Uji fungsional baseline: tidak memiliki anti-replay (pengajuan ulang lolos)
    base_replay = baseline.recover(base_uid, base_enroll.stego_image)
    security_rows.append(
        {
            "image_id": image_id,
            "scheme": "BASELINE_SESAME_LSB",
            "check_name": "ANTI_REPLAY_DUPLICATE_NONCE",
            "expected_blocked": True,
            "actual_blocked": not base_replay.success,
            "status": "REPLAY_ACCEPTED_VULNERABLE" if base_replay.success else base_replay.status,
            "passed": not base_replay.success,
        }
    )

    return trial_rows, security_rows


# ---------------------------------------------------------------------------
# Pemuat Citra (Pilot & Direktori Umum)
# ---------------------------------------------------------------------------

def load_images_from_dir(
    data_dir: Path,
    *,
    expected_size: int = 512,
    limit: int|None = None,
) -> list[tuple[str, NDArray[np.uint8]]]:
    """Memuat citra 8-bit grayscale 512x512 dari direktori lokal secara terurut."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {data_dir}")

    paths = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"Tidak ada citra ({', '.join(sorted(VALID_EXTENSIONS))}) di {data_dir}")

    if limit is not None:
        paths = paths[:limit]

    images: list[tuple[str, NDArray[np.uint8]]] = []
    for path in paths:
        with Image.open(path) as img:
            gray = img.convert("L")
            if gray.size != (expected_size, expected_size):
                raise ValueError(
                    f"Citra '{path.name}' berukuran {gray.size}, ekspektasi ({expected_size}, {expected_size})."
                )
            images.append((path.stem, np.array(gray, dtype=np.uint8)))
    return images


# ---------------------------------------------------------------------------
# Runner Orkestrator & Penulis CSV/JSON
# ---------------------------------------------------------------------------

def run_benchmark(
    images: Sequence[tuple[str, NDArray[np.uint8]]],
    output_dir: Path,
    *,
    config: EngineConfig = DEFAULT_CONFIG,
    workers: int|None = None,
    base_seed: int|None = None,
    dataset_label: str = "pilot",
) -> Path:
    """Menjalankan benchmark penuh secara paralel dan mengekspor raw_trials.csv."""
    if not images:
        raise ValueError("Daftar citra untuk benchmark tidak boleh kosong.")

    output_dir.mkdir(parents=True, exist_ok=True)
    seed = config.evaluation.random_seed if base_seed is None else base_seed
    max_workers = max(1, (os.cpu_count() or 1) - 1) if workers is None else max(1, workers)
    effective_workers = min(max_workers, len(images))

    tasks = [
        (idx, image_id, cover, config, seed)
        for idx, (image_id, cover) in enumerate(images)
    ]

    print(
        f"=== Memulai Benchmark ({dataset_label}) ===\n"
        f"Jumlah Citra : {len(images)}\n"
        f"Konfigurasi  : wavelet={config.stego.wavelet}, level={config.stego.dwt_level}, "
        f"dct={config.stego.dct_block_size}x{config.stego.dct_block_size}, "
        f"delta={config.stego.qim_delta}, ratio={config.stego.adaptive_block_ratio:.0%}\n"
        f"Workers CPU  : {effective_workers}\n"
        f"Output Dir   : {output_dir}"
    )

    t0 = time.perf_counter()
    all_trials: list[dict[str, Any]] = []
    all_security: list[dict[str, Any]] = []

    if effective_workers == 1:
        for done, task in enumerate(tasks, start=1):
            t_rows, s_rows = _evaluate_single_image(task)
            all_trials.extend(t_rows)
            all_security.extend(s_rows)
            if done == len(tasks) or done % max(1, len(tasks) // 10) == 0:
                print(f"  Progres: {done}/{len(tasks)} citra selesai ({done / len(tasks):.0%})")
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as executor:
            futures = {executor.submit(_evaluate_single_image, t): t[1] for t in tasks}
            step = max(1, len(tasks) // 10)
            for done, fut in enumerate(as_completed(futures)):
                t_rows, s_rows = fut.result()
                all_trials.extend(t_rows)
                all_security.extend(s_rows)
                if done == len(tasks) or done % step == 0:
                    print(f"  Progres: {done}/{len(tasks)} citra selesai ({done / len(tasks):.0%})")

    # Urutkan deterministik agar diff CSV selalu rapi lintas run paralel
    all_trials.sort(key=lambda r: (r["image_id"], r["scheme"], r["rs_nsym"], r["scenario"]))
    all_security.sort(key=lambda r: (r["image_id"], r["scheme"], r["check_name"]))

    elapsed_sec = time.perf_counter() - t0

    trials_csv = output_dir / "raw_trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_trials)

    security_csv = output_dir / "security_checks.csv"
    with security_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SECURITY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_security)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_label": dataset_label,
        "num_images": len(images),
        "total_trial_rows": len(all_trials),
        "total_security_rows": len(all_security),
        "elapsed_seconds": round(elapsed_sec, 3),
        "workers": effective_workers,
        "random_seed": seed,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "stego_config": {
            "image_size": config.stego.image_size,
            "wavelet": config.stego.wavelet,
            "dwt_level": config.stego.dwt_level,
            "subbands": list(config.stego.subbands),
            "dct_block_size": config.stego.dct_block_size,
            "adaptive_block_ratio": config.stego.adaptive_block_ratio,
            "qim_delta": config.stego.qim_delta,
            "capacity_bytes": config.stego.capacity_bytes,
        },
        "rs_profiles": [int(p) for p in config.rs.profiles],
        "evaluation_targets": {
            "min_psnr_db": config.evaluation.min_psnr_db,
            "min_ssim": config.evaluation.min_ssim,
            "max_total_time_ms": config.evaluation.max_total_time_ms,
        },
    }
    meta_json = output_dir / "run_metadata.json"
    meta_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"=== Benchmark Selesai dalam {elapsed_sec:.2f} detik ===\n"
        f"  - {trials_csv} ({len(all_trials)} baris)\n"
        f"  - {security_csv} ({len(all_security)} baris)\n"
        f"  - {meta_json}"
    )
    return output_dir


def _parse_args(argv: Sequence[str]|None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Menjalankan benchmark penuh Skema Usulan (DWT-DCT + RS + AEAD) vs Baseline LSB."
    )
    # parser.add_argument(
    #     "--mode",
    #     choices=("pilot", "dir"),
    #     default="pilot",
    #     help="Sumber citra: 'pilot' (12 citra skimage) atau 'dir' (folder dataset lokal).",
    # )
    parser.add_argument(
         "--mode",
         choices=("pilot", "dir", "manifest"),
         default="pilot",
         help="Sumber citra: 'pilot' (12 citra skimage), 'dir' (folder langsung), atau 'manifest' (CSV terstratifikasi).",
    )
    parser.add_argument(
         "--manifest",
         type=Path,
         default=None,
         help="Jalur berkas CSV manifes dari dataset_loader (wajib jika --mode manifest).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Jalur folder dataset citra 512x512 (wajib jika --mode dir).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batas jumlah citra yang diproses (opsional untuk uji cepat).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/pilot"),
        help="Folder tujuan penyimpanan raw_trials.csv, security_checks.csv, dan run_metadata.json.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Jumlah proses paralel CPU (default: jumlah core - 1).",
    )
    parser.add_argument(
        "--wavelet",
        type=str,
        default=DEFAULT_CONFIG.stego.wavelet,
        help=f"Override mother wavelet (default: {DEFAULT_CONFIG.stego.wavelet}).",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=DEFAULT_CONFIG.stego.qim_delta,
        help=f"Override langkah kuantisasi QIM delta (default: {DEFAULT_CONFIG.stego.qim_delta}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG.evaluation.random_seed,
        help=f"Random seed eksperimen (default: {DEFAULT_CONFIG.evaluation.random_seed}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]|None = None) -> None:
    args = _parse_args(argv)
    cfg = replace(
        DEFAULT_CONFIG,
        stego=replace(DEFAULT_CONFIG.stego, wavelet=args.wavelet, qim_delta=args.delta),
    )

    if args.mode == "pilot":
        images = load_pilot_images()
        if args.limit is not None:
            images = images[: args.limit]
        label = f"pilot_skimage_{len(images)}"
    elif args.mode == "manifest":
         if args.manifest is None or args.data_dir is None:
             raise SystemExit("Error: --manifest dan --data-dir wajib diisi saat menggunakan --mode manifest.")
         images = load_images_from_manifest(
             args.manifest,
             args.data_dir,
             expected_size=cfg.stego.image_size,
             limit=args.limit,
         )
         label = f"manifest_{args.manifest.stem}_{len(images)}"
    else:
        if args.data_dir is None:
            raise SystemExit("Error: --data-dir wajib diisi saat menggunakan --mode dir.")
        images = load_images_from_dir(
            args.data_dir,
            expected_size=cfg.stego.image_size,
            limit=args.limit,
        )
        label = f"dir_{args.data_dir.name}_{len(images)}"

    run_benchmark(
        images=images,
        output_dir=args.output_dir,
        config=cfg,
        workers=args.workers,
        base_seed=args.seed,
        dataset_label=label,
    )


if __name__ == "__main__":
    main()
