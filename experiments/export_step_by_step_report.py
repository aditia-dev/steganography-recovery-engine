"""Laporan HTML sederhana (pageless) alur step-by-step sistem pemulihan akun.

Menampilkan input, proses, dan output untuk 1 citra uji mulai dari pembuatan
token, enkripsi AES-256-GCM, pengkodean Reed-Solomon, penyisipan DWT-DCT,
simulasi serangan S0-S7b, recovery, uji keamanan, sampai token akhir.

Contoh penggunaan:
    python -m experiments.export_step_by_step_report --image-id 1158 --delta 51.0
    python -m experiments.export_step_by_step_report --image-path /path/ke/foto.jpg
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
import html
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from experiments.run_benchmark import FIXED_ISSUED_AT, SIMULATED_RSA_2048_DER
from src.attacks import ALL_ROBUSTNESS_SCENARIOS, AttackScenario, prepare_attack
from src.config import DEFAULT_CONFIG, EngineConfig, RSProfile
from src.crypto_ecc import compute_balanced_chunk_sizes
from src.dataset_loader import (
    compute_image_texture_score,
    load_manifest,
    load_strict_grayscale_image,
)
from src.metrics import compute_ber, compute_mse, compute_psnr, compute_ser, compute_ssim
from src.recovery_engine import PasswordlessRecoveryEngine
from src.token_builder import hash_account_pubkey


SIMPLE_CSS = """
body {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 13px;
    line-height: 1.5;
    color: #222;
    max-width: 960px;
    margin: 24px auto;
    padding: 0 16px;
}
h1 { font-size: 20px; margin-bottom: 4px; }
h2 {
    font-size: 15px;
    margin-top: 28px;
    margin-bottom: 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid #999;
}
p { margin: 6px 0; }
table {
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 14px 0;
    font-size: 12px;
}
th, td {
    border: 1px solid #bbb;
    padding: 5px 8px;
    text-align: left;
    vertical-align: top;
}
th { background: #f2f2f2; }
td.num, th.num { text-align: right; }
pre {
    background: #f6f6f6;
    border: 1px solid #ccc;
    padding: 8px 10px;
    font-size: 11.5px;
    white-space: pre-wrap;
    word-break: break-all;
    margin: 6px 0 12px 0;
}
img {
    display: block;
    max-width: 100%;
    height: auto;
    margin: 10px 0 4px 0;
    border: 1px solid #ddd;
}
.caption { font-size: 11.5px; color: #555; margin-bottom: 12px; }
.meta { color: #555; font-size: 12px; margin-top: 0; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _hex_short(data: bytes, max_bytes: int = 24) -> str:
    if len(data) <= max_bytes:
        return data.hex(" ").upper()
    return f"{data[:max_bytes].hex(' ').upper()} ... ({len(data)} byte total)"


def _fig_to_base64(fig: plt.Figure, dpi: int = 150) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _deterministic_inputs(seed: int, stego_seed_bytes: int) -> Tuple[str, bytes, bytes, bytes]:
    rng = np.random.default_rng(seed)
    bio_uuid = str(uuid.UUID(bytes=rng.bytes(16), version=4))
    recovery_key = rng.bytes(32)
    stego_seed = rng.bytes(stego_seed_bytes)
    iv = rng.bytes(12)
    return bio_uuid, recovery_key, stego_seed, iv


def _load_image(
    *,
    image_id: Optional[str],
    image_path: Optional[Path],
    manifest_path: Path,
    data_dir: Path,
    expected_size: int,
) -> Tuple[NDArray[np.uint8], Dict[str, str]]:
    if image_path is not None:
        if not image_path.exists():
            raise SystemExit(f"Berkas tidak ditemukan: {image_path}")
        with Image.open(image_path) as raw:
            img = ImageOps.exif_transpose(raw)
            orig_info = f"{img.size[0]}x{img.size[1]}, mode {img.mode}"
            notes: List[str] = []
            if img.mode != "L":
                img = img.convert("L")
                notes.append("konversi ke grayscale")
            if img.size != (expected_size, expected_size):
                w, h = img.size
                side = min(w, h)
                left, top = (w - side) // 2, (h - side) // 2
                img = img.crop((left, top, left + side, top + side))
                img = img.resize((expected_size, expected_size), resample=Image.Resampling.BICUBIC)
                notes.append(f"center-crop & resize ke {expected_size}x{expected_size}")
            arr = np.array(img, dtype=np.uint8)

        tex, _, _ = compute_image_texture_score(arr, window_size=DEFAULT_CONFIG.stego.variance_window)
        return arr, {
            "id": image_path.stem,
            "sumber": str(image_path),
            "format_asli": orig_info,
            "preprocessing": "; ".join(notes) if notes else "Tidak diperlukan",
            "stratum": "- (citra kustom)",
            "varians": f"{tex:.2f}",
        }

    target_id = str(image_id or "1158")
    entry = next((e for e in load_manifest(manifest_path) if e.image_id == target_id), None)
    if entry is None:
        raise SystemExit(f"image_id '{target_id}' tidak ditemukan di {manifest_path}")

    full_path = data_dir / entry.relative_path
    if not full_path.exists():
        raise SystemExit(f"Berkas tidak ditemukan: {full_path}")

    arr = load_strict_grayscale_image(full_path, expected_size=expected_size)
    return arr, {
        "id": entry.image_id,
        "sumber": entry.relative_path,
        "format_asli": f"{expected_size}x{expected_size}, mode L",
        "preprocessing": "Tidak diperlukan",
        "stratum": f"Stratum {entry.stratum_index} ({entry.stratum_label})",
        "varians": f"{entry.texture_score:.2f}",
    }


def _plot_embedding_overview(
    cover: NDArray[np.uint8],
    stego: NDArray[np.uint8],
    spatial_mask: bytes,
    abs_diff: NDArray[np.int16],
    cfg: EngineConfig,
) -> str:
    grid = cfg.stego.subband_size // cfg.stego.dct_block_size
    block_px = cfg.stego.dct_block_size * (2 ** cfg.stego.dwt_level)
    mask_bits = np.unpackbits(
        np.frombuffer(spatial_mask, dtype=np.uint8),
        bitorder="big",
    )[: grid * grid].reshape(grid, grid)
    pixel_mask = np.repeat(np.repeat(mask_bits, block_px, axis=0), block_px, axis=1).astype(bool)

    gray = cover.astype(np.float64) / 255.0
    overlay = np.stack([gray, gray, gray], axis=-1)
    overlay[pixel_mask] = 0.60 * overlay[pixel_mask] + 0.40 * np.array([0.0, 0.75, 0.90])

    vmax = max(1, int(np.ceil(np.percentile(abs_diff, 99.5))))
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.1))

    axes[0].imshow(cover, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Cover (Asli)", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(np.clip(overlay, 0.0, 1.0))
    axes[1].set_title("Area Adaptif 20%", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(stego, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Stego", fontsize=9)
    axes[2].axis("off")

    im = axes[3].imshow(abs_diff, cmap="inferno", vmin=0, vmax=vmax)
    axes[3].set_title(f"|Stego - Cover| (max={int(abs_diff.max())})", fontsize=9)
    axes[3].axis("off")
    cb = fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout(pad=0.6)
    return _fig_to_base64(fig)


def _plot_attack_samples(attack_rows: List[Dict[str, Any]]) -> str:
    visual = [
        r for r in attack_rows
        if r["scenario"] not in (AttackScenario.S7A_BITFLIP_5, AttackScenario.S7B_TAMPER_1BIT)
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.4))
    flat = axes.ravel()
    for ax, rec in zip(flat, visual):
        ax.imshow(rec["image"], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{rec['scenario'].value}\n{rec['outcome'].status.value}", fontsize=8)
        ax.axis("off")
    flat[7].axis("off")
    fig.tight_layout(pad=0.6)
    return _fig_to_base64(fig)


def _count_block_errors(
    expected_rs: bytes,
    actual_rs: Optional[bytes],
    encoded_sizes: Tuple[int, ...],
) -> List[int]:
    if actual_rs is None or len(actual_rs) != len(expected_rs):
        return []
    errors: List[int] = []
    offset = 0
    for size in encoded_sizes:
        errors.append(sum(1 for a, b in zip(expected_rs[offset : offset + size], actual_rs[offset : offset + size]) if a != b))
        offset += size
    return errors


def generate_report(
    *,
    image_id: Optional[str],
    image_path: Optional[Path],
    manifest_path: Path,
    data_dir: Path,
    delta: float,
    profile_name: str,
    focus_scenario_name: str,
    seed: int,
    output_path: Optional[Path],
) -> Path:
    profile = RSProfile[profile_name.upper()]
    focus_scenario = AttackScenario[focus_scenario_name.upper()]
    cfg = replace(DEFAULT_CONFIG, stego=replace(DEFAULT_CONFIG.stego, qim_delta=delta))

    cover, img_info = _load_image(
        image_id=image_id,
        image_path=image_path,
        manifest_path=manifest_path,
        data_dir=data_dir,
        expected_size=cfg.stego.image_size,
    )

    bio_uuid, k_rec, stego_seed, iv = _deterministic_inputs(seed, cfg.stego.stego_seed_bytes)
    user_id = f"user_{img_info['id']}"
    pubkey_bytes = SIMULATED_RSA_2048_DER

    engine = PasswordlessRecoveryEngine(config=cfg)
    enroll_res = engine.enroll(
        user_id=user_id,
        account_pubkey_bytes=pubkey_bytes,
        biometric_id=bio_uuid,
        cover_image=cover,
        rs_profile=profile,
        issued_at=FIXED_ISSUED_AT,
        recovery_key=k_rec,
        stego_seed=stego_seed,
        iv=iv,
    )

    token = enroll_res.token
    token_json_bytes = token.to_canonical_json_bytes()
    token_json_pretty = json.dumps(json.loads(token_json_bytes.decode("utf-8")), indent=2)

    protected = enroll_res.protected_payload
    enc_blob = protected.encrypted_blob
    iv_part, ct_part, tag_part = enc_blob[:12], enc_blob[12:-16], enc_blob[-16:]
    aad_str = f"{user_id}|v{token.version}"

    nsym = int(protected.rs_nsym)
    t_cap = nsym // 2
    chunk_sizes = compute_balanced_chunk_sizes(
        protected.encrypted_len,
        nsym,
        max_block_size=cfg.rs.max_block_size,
    )
    encoded_sizes = tuple(k + nsym for k in chunk_sizes)

    stego = enroll_res.stego_image
    abs_diff = np.abs(stego.astype(np.int16) - cover.astype(np.int16))
    mse = compute_mse(cover, stego)
    psnr_db = compute_psnr(cover, stego)
    ssim_val = compute_ssim(cover, stego)

    attack_rows: List[Dict[str, Any]] = []
    for idx, sc in enumerate(ALL_ROBUSTNESS_SCENARIOS):
        atk = prepare_attack(stego, sc, config=cfg.attacks, seed=seed + 1000 + idx)
        outcome = engine.recover(
            user_id=user_id,
            stego_image=atk.attacked_image,
            now=FIXED_ISSUED_AT + 60,
            consume_nonce=False,
            pre_rs_hook=atk.pre_rs_hook,
            post_rs_hook=atk.post_rs_hook,
        )
        raw_ber = (
            compute_ber(protected.rs_bitstream, outcome.extracted_rs_bitstream)
            if outcome.extracted_rs_bitstream is not None
            else float("nan")
        )
        raw_ser = (
            compute_ser(protected.rs_bitstream, outcome.extracted_rs_bitstream)
            if outcome.extracted_rs_bitstream is not None
            else float("nan")
        )
        post_ber = (
            compute_ber(enc_blob, outcome.rs_decoded_blob)
            if outcome.rs_decoded_blob is not None
            else None
        )
        attack_rows.append(
            {
                "scenario": sc,
                "image": atk.attacked_image,
                "outcome": outcome,
                "raw_ber": raw_ber,
                "raw_ser": raw_ser,
                "post_ber": post_ber,
                "block_errors": _count_block_errors(
                    protected.rs_bitstream, outcome.extracted_rs_bitstream, encoded_sizes
                ),
            }
        )

    by_sc = {r["scenario"]: r for r in attack_rows}
    focus_rec = by_sc[focus_scenario]
    s7b_rec = by_sc[AttackScenario.S7B_TAMPER_1BIT]

    # Ringkasan mutasi 1-bit pada S7b
    s7b_note = "-"
    if s7b_rec["outcome"].rs_decoded_blob is not None:
        diffs = [i for i, (a, b) in enumerate(zip(enc_blob, s7b_rec["outcome"].rs_decoded_blob)) if a != b]
        if diffs:
            p = diffs[0]
            s7b_note = (
                f"Offset byte {p}: 0x{enc_blob[p]:02X} -> "
                f"0x{s7b_rec['outcome'].rs_decoded_blob[p]:02X} "
                f"({s7b_rec['outcome'].status.value})"
            )

    # Uji keamanan fungsional langsung
    exp_out = engine.recover(user_id, stego, now=token.expiry_time + 1, consume_nonce=True)
    replay_1 = engine.recover(user_id, stego, now=FIXED_ISSUED_AT + 120, consume_nonce=True)
    replay_2 = engine.recover(user_id, stego, now=FIXED_ISSUED_AT + 130, consume_nonce=True)

    other_bio, other_key, other_seed, other_iv = _deterministic_inputs(
        seed + 777, cfg.stego.stego_seed_bytes
    )
    other_uid = f"other_{img_info['id']}"
    engine.enroll(
        user_id=other_uid,
        account_pubkey_bytes=b"OTHER-USER-RSA-2048-KEY-" * 12,
        biometric_id=other_bio,
        cover_image=cover,
        rs_profile=profile,
        issued_at=FIXED_ISSUED_AT,
        recovery_key=other_key,
        stego_seed=other_seed,
        iv=other_iv,
    )
    cross_out = engine.recover(other_uid, stego, now=FIXED_ISSUED_AT + 140, consume_nonce=True)

    # Token akhir (pakai skenario fokus jika lolos, selain itu ambil S0)
    final_rec = focus_rec if focus_rec["outcome"].success else by_sc[AttackScenario.NONE]
    final_tok = final_rec["outcome"].recovered_token
    final_bytes = final_tok.to_canonical_json_bytes() if final_tok is not None else b""
    final_pretty = json.dumps(json.loads(final_bytes.decode("utf-8")), indent=2) if final_bytes else "-"
    token_match = "COCOK (byte-exact)" if final_bytes == token_json_bytes else "TIDAK COCOK"
    pubkey_match = "COCOK" if final_rec["outcome"].account_pubkey_bytes == pubkey_bytes else "TIDAK COCOK"

    embed_img_uri = _plot_embedding_overview(
        cover, stego, enroll_res.account_record.stego_key.spatial_mask, abs_diff, cfg
    )
    attacks_img_uri = _plot_attack_samples(attack_rows)

    rs_rows_html = "".join(
        f"<tr><td>Blok {i}</td><td class='num'>{k}</td><td class='num'>{nsym}</td>"
        f"<td class='num'>{k + nsym}</td><td class='num'>{t_cap} ({t_cap / (k + nsym) * 100:.1f}%)</td></tr>"
        for i, k in enumerate(chunk_sizes)
    )

    attack_rows_html = ""
    for r in attack_rows:
        blk = "[" + ", ".join(str(x) for x in r["block_errors"]) + "]" if r["block_errors"] else "-"
        pber = f"{r['post_ber']:.5f}" if r["post_ber"] is not None else "-"
        attack_rows_html += (
            f"<tr>"
            f"<td>{_esc(r['scenario'].value)}</td>"
            f"<td class='num'>{r['raw_ber']:.5f}</td>"
            f"<td class='num'>{r['raw_ser']:.4f}</td>"
            f"<td>{blk}</td>"
            f"<td class='num'>{r['outcome'].total_corrected_symbols}</td>"
            f"<td class='num'>{pber}</td>"
            f"<td>{_esc(r['outcome'].status.value)}</td>"
            f"<td class='num'>{r['outcome'].recover_time_ms:.1f} ms</td>"
            f"</tr>"
        )

    psnr_text = f"{psnr_db:.2f} dB" if np.isfinite(psnr_db) else "inf"

    doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan Step-by-Step Citra {_esc(img_info['id'])}</title>
<style>{SIMPLE_CSS}</style>
</head>
<body>

<h1>Laporan Step-by-Step Steganography Recovery Engine</h1>
<p class="meta">
  Citra: <b>{_esc(img_info['id'])}</b> |
  Model: {cfg.stego.wavelet} Level {cfg.stego.dwt_level} (LH2, HL2), DCT {cfg.stego.dct_block_size}x{cfg.stego.dct_block_size}, &Delta;={delta:.1f} |
  Profil RS: {profile.name} (2t={nsym}, t={t_cap}) |
  Seed: {seed}
</p>

<h2>1. Informasi Citra Masukan</h2>
<table>
  <tr><th style="width:28%">Atribut</th><th>Nilai</th></tr>
  <tr><td>ID / Sumber</td><td>{_esc(img_info['id'])} ({_esc(img_info['sumber'])})</td></tr>
  <tr><td>Format &amp; Dimensi Asli</td><td>{_esc(img_info['format_asli'])}</td></tr>
  <tr><td>Preprocessing</td><td>{_esc(img_info['preprocessing'])}</td></tr>
  <tr><td>Stratum Tekstur</td><td>{_esc(img_info['stratum'])}</td></tr>
  <tr><td>Rata-rata Varians Lokal 3x3</td><td>{_esc(img_info['varians'])}</td></tr>
</table>

<h2>2. Tahap 1 — Pembentukan Token</h2>
<p><b>Input:</b> kunci publik RSA-2048 DER ({len(pubkey_bytes)} byte, fingerprint <code>{_esc(hash_account_pubkey(pubkey_bytes)[:16])}...</code>) dan UUID biometrik <code>{_esc(bio_uuid)}</code>.</p>
<p><b>Output:</b> JSON kanonikal sepanjang <b>{len(token_json_bytes)} byte</b> ({len(token_json_bytes) * 8} bit):</p>
<pre>{_esc(token_json_pretty)}</pre>

<h2>3. Tahap 2 — Enkripsi AES-256-GCM</h2>
<p><b>Input:</b> JSON kanonikal ({len(token_json_bytes)} byte), AAD <code>{_esc(aad_str)}</code>.</p>
<table>
  <tr><th style="width:24%">Komponen</th><th class="num" style="width:12%">Ukuran</th><th>Nilai (Hex)</th></tr>
  <tr><td>Kunci K_rec</td><td class="num">{len(k_rec)} B</td><td>{_esc(k_rec.hex(' ').upper())}</td></tr>
  <tr><td>IV / Nonce GCM</td><td class="num">{len(iv_part)} B</td><td>{_esc(iv_part.hex(' ').upper())}</td></tr>
  <tr><td>Ciphertext (C)</td><td class="num">{len(ct_part)} B</td><td>{_esc(_hex_short(ct_part, 24))}</td></tr>
  <tr><td>Tag Otentikasi (T)</td><td class="num">{len(tag_part)} B</td><td>{_esc(tag_part.hex(' ').upper())}</td></tr>
</table>
<p><b>Output:</b> paket <code>IV || C || T</code> sepanjang <b>{protected.encrypted_len} byte</b>.</p>

<h2>4. Tahap 3 — Pengkodean Reed-Solomon (Profil {profile.name})</h2>
<p>Paket {protected.encrypted_len} byte dibagi merata (<i>balanced chunking</i>) ke dalam {len(chunk_sizes)} blok GF(2<sup>8</sup>):</p>
<table>
  <tr><th>Blok</th><th class="num">Data (k)</th><th class="num">Paritas (2t)</th><th class="num">Total (n)</th><th class="num">Batas Koreksi (t)</th></tr>
  {rs_rows_html}
</table>
<p><b>Output:</b> bitstream RS sepanjang <b>{len(protected.rs_bitstream)} byte</b> dari kapasitas maksimum {cfg.stego.capacity_bytes} byte (sisa {cfg.stego.capacity_bytes - len(protected.rs_bitstream)} byte).</p>

<h2>5. Tahap 4 — Penyisipan Steganografi DWT-DCT</h2>
<p>
  <b>Proses:</b> seleksi top {cfg.stego.adaptive_block_ratio:.0%} blok 8x8 bertekstur ({enroll_res.account_record.stego_key.selected_spatial_count} / 4096 blok),
  dekomposisi 2-level {cfg.stego.wavelet}, DCT 2x2 pada sub-band LH2 &amp; HL2, lalu penyisipan Scalar QIM (&Delta;={delta:.1f}).
  Waktu penyisipan (<code>T_embed</code>): <b>{enroll_res.embed_time_ms:.2f} ms</b>.
</p>
<table>
  <tr><th>MSE</th><th>PSNR (Target &ge; {cfg.evaluation.min_psnr_db:.1f} dB)</th><th>SSIM (Target &ge; {cfg.evaluation.min_ssim:.2f})</th><th>Mean |&Delta;I|</th><th>Max |&Delta;I|</th></tr>
  <tr><td>{mse:.4f}</td><td>{psnr_text}</td><td>{ssim_val:.4f}</td><td>{float(abs_diff.mean()):.2f}</td><td>{int(abs_diff.max())}</td></tr>
</table>
<img src="{embed_img_uri}" alt="Perbandingan Cover, Area Adaptif, Stego, dan Selisih">
<div class="caption">Gambar 1. Cover asli, peta area adaptif 20%, citra stego, dan peta selisih absolut |Stego - Cover| (skala 0-255).</div>

<h2>6. Tahap 5 — Simulasi Serangan (S0-S7b) &amp; Hasil Recovery</h2>
<p>Setiap blok RS pada profil {profile.name} dapat memperbaiki maksimal <b>t = {t_cap} simbol</b>. Jika melebihi batas tersebut, sistem mengembalikan <code>DETECTED_FAILURE</code>.</p>
<table>
  <tr>
    <th>Skenario</th>
    <th class="num">Raw BER</th>
    <th class="num">Raw SER</th>
    <th>Simbol Rusak/Blok</th>
    <th class="num">Koreksi RS</th>
    <th class="num">Post-RS BER</th>
    <th>Status</th>
    <th class="num">T_recover</th>
  </tr>
  {attack_rows_html}
</table>
<p><b>Catatan S7b (mutasi 1 bit pasca-RS):</b> {_esc(s7b_note)}</p>
<img src="{attacks_img_uri}" alt="Hasil citra serangan S0 sampai S6">
<div class="caption">Gambar 2. Tampilan citra stego setelah masing-masing serangan (S0-S6) beserta status pemulihannya.</div>

<h2>7. Tahap 6 — Verifikasi Token Akhir</h2>
<p>
  Sumber pemulihan yang ditampilkan: <b>{_esc(final_rec['scenario'].value)}</b> (status: <code>{_esc(final_rec['outcome'].status.value)}</code>).
  Perbandingan JSON kanonikal: <b>{token_match}</b> | Kunci publik RSA-2048: <b>{pubkey_match}</b>.
</p>
<pre>{_esc(final_pretty)}</pre>

<h2>8. Tahap 7 — Uji Keamanan Fungsional</h2>
<table>
  <tr><th style="width:28%">Pengujian</th><th style="width:24%">Status Aktual</th><th>Keterangan</th></tr>
  <tr><td>Token Kedaluwarsa</td><td>{_esc(exp_out.status.value)}</td><td>Diuji pada now = expiry_time + 1</td></tr>
  <tr><td>Anti-Replay (Pengajuan ke-1)</td><td>{_esc(replay_1.status.value)}</td><td>Nonce baru diterima dan dicatat server</td></tr>
  <tr><td>Anti-Replay (Pengajuan ke-2)</td><td>{_esc(replay_2.status.value)}</td><td>Citra identik dikirim ulang dengan nonce sama</td></tr>
  <tr><td>Substitusi Lintas Akun (AAD)</td><td>{_esc(cross_out.status.value)}</td><td>Stego diajukan ke akun berbeda ({_esc(other_uid)})</td></tr>
</table>

</body>
</html>
"""

    if output_path is None:
        d_tag = f"d{int(delta)}" if float(delta).is_integer() else f"d{delta}".replace(".", "p")
        output_path = Path(
            f"experiments/results/demo_reports/report_{img_info['id']}_{d_tag}_{profile.name.lower()}.html"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")

    print(f"Tersimpan: {output_path}")
    print(f"Citra: {img_info['id']} | PSNR={psnr_text} | SSIM={ssim_val:.4f} | Fokus={focus_scenario.value} ({focus_rec['outcome'].status.value})")
    return output_path


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export laporan HTML sederhana step-by-step.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--image-id", type=str, default=None, help="ID citra BOSSbase (default: 1158).")
    src.add_argument("--image-path", type=Path, default=None, help="Jalur berkas gambar bebas.")
    parser.add_argument("--manifest", type=Path, default=Path("data/bossbase_500_manifest.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/bossbase"))
    parser.add_argument("--delta", type=float, default=DEFAULT_CONFIG.stego.qim_delta)
    parser.add_argument("--profile", choices=("LIGHT", "MEDIUM", "HIGH"), default="HIGH")
    parser.add_argument(
        "--focus-scenario",
        choices=[sc.name for sc in ALL_ROBUSTNESS_SCENARIOS],
        default=AttackScenario.S3_JPEG_50.name,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.evaluation.random_seed)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    generate_report(
        image_id=args.image_id,
        image_path=args.image_path,
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        delta=args.delta,
        profile_name=args.profile,
        focus_scenario_name=args.focus_scenario,
        seed=args.seed,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
