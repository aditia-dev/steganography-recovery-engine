"""Unit test untuk memverifikasi integritas dan kapasitas konfigurasi."""

from dataclasses import replace

import pytest

from src.config import DEFAULT_CONFIG, RSProfile, StegoConfig


def test_default_capacity_matches_proposal_budget() -> None:
    stego = DEFAULT_CONFIG.stego
    assert stego.subband_size == 128 #256
    assert stego.total_candidate_blocks == 8192
    assert stego.selected_block_count == 1638
    assert stego.capacity_bytes == 819
    # Harus cukup menampung bitstream 500-800 bytes sesuai Subbab 3.2.1
    assert stego.capacity_bytes >= 800


def test_reed_solomon_profiles_and_capacities() -> None:
    rs = DEFAULT_CONFIG.rs
    assert rs.correction_capacity(RSProfile.LIGHT) == 16
    assert rs.correction_capacity(RSProfile.MEDIUM) == 32
    assert rs.correction_capacity(RSProfile.HIGH) == 64
    assert rs.max_data_bytes_per_block(RSProfile.HIGH) == 127


def test_config_is_immutable() -> None:
    with pytest.raises(AttributeError):
        DEFAULT_CONFIG.stego.qim_delta = 25.0  # type: ignore[misc]


def test_config_can_be_tuned_safely_via_replace() -> None:
    tuned_stego = replace(DEFAULT_CONFIG.stego, qim_delta=24.0, wavelet="db2")
    assert tuned_stego.qim_delta == 24.0
    assert tuned_stego.wavelet == "db2"
    # Konfigurasi default tetap tidak berubah
    assert DEFAULT_CONFIG.stego.qim_delta == 51.0 #36.0 #18.0
    assert DEFAULT_CONFIG.stego.wavelet == "db4"


def test_invalid_stego_params_raise_value_error() -> None:
    with pytest.raises(ValueError):
        StegoConfig(adaptive_block_ratio=0.0)
    with pytest.raises(ValueError):
        StegoConfig(dct_block_size=4, embed_positions=((0, 0), (4, 0)))
