"""Unit tests for forward model mask support, unit hygiene, and baseline consistency."""

import numpy as np

from src.classical_baseline import solve_classical_fft
from src.forward_model import synthesize_interferogram
from src.metrics import compute_wavefront_metrics, remove_piston_tilt


def test_mask_support_and_units():
    data = synthesize_interferogram(
        n_samples=128,
        wavelength_nm=632.8,
        zernike_coeffs_waves={(2, 2): 0.25, (4, 0): 0.10},
        snr_db=40.0,
        seed=0,
    )
    mask = data["mask"]
    assert mask.dtype == bool
    assert np.all(data["opd_nm"][~mask] == 0.0)
    assert np.all(data["interferogram"][~mask] == 0.0)
    assert np.isclose(data["wavelength_nm"], 632.8)
    # Check OPD scaling: opd_nm == opd_waves * wavelength_nm
    assert np.allclose(data["opd_nm"], data["opd_waves"] * 632.8)


def test_piston_tilt_removal_invariance():
    data = synthesize_interferogram(
        n_samples=128,
        zernike_coeffs_waves={(2, 2): 0.20, (3, 1): -0.10},
        snr_db=40.0,
        seed=1,
    )
    mask = data["mask"]
    x, y = data["x"], data["y"]
    opd = data["opd_nm"]

    # Add arbitrary piston + tip + tilt
    perturbed = opd + (50.0 + 12.0 * x - 8.0 * y) * mask
    cleaned_orig = remove_piston_tilt(opd, x, y, mask)
    cleaned_pert = remove_piston_tilt(perturbed, x, y, mask)
    assert np.allclose(cleaned_orig[mask], cleaned_pert[mask], atol=1e-6)


def test_classical_fft_recovers_clean_wavefront():
    data = synthesize_interferogram(
        n_samples=128,
        wavelength_nm=632.8,
        zernike_coeffs_waves={(2, 2): 0.25, (3, -1): -0.15, (4, 0): 0.10},
        tilt_waves_x=10.0,
        snr_db=35.0,
        seed=42,
    )
    res = solve_classical_fft(
        interferogram=data["interferogram"],
        x=data["x"],
        y=data["y"],
        mask=data["mask"],
        carrier_rad=data["carrier_rad"],
        wavelength_nm=data["wavelength_nm"],
    )
    metrics = compute_wavefront_metrics(
        opd_est_nm=res["opd_nm"],
        opd_gt_nm=data["opd_nm"],
        x=data["x"],
        y=data["y"],
        mask=data["mask"],
        wavelength_nm=data["wavelength_nm"],
    )
    assert metrics["rms_error_nm"] < 15.0
