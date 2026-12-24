"""Metrology metrics: mask-aware RMS/PV (nm), Strehl ratio, MTF, and GR&R repeatability."""

from __future__ import annotations

import numpy as np


def remove_piston_tilt(
    opd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    remove_defocus: bool = False,
) -> np.ndarray:
    """Fit and subtract piston, tip, tilt (and optionally defocus) strictly inside mask.

    Explicitly separates alignment terms (piston/tip/tilt) from figure error,
    which is standard in interferometry and lithography metrology.
    """
    valid = mask.astype(bool)
    xv = x[valid]
    yv = y[valid]
    zv = opd[valid]

    if remove_defocus:
        r2 = xv ** 2 + yv ** 2
        A = np.column_stack([np.ones_like(xv), xv, yv, r2])
    else:
        A = np.column_stack([np.ones_like(xv), xv, yv])

    coeffs, _, _, _ = np.linalg.lstsq(A, zv, rcond=None)
    fit = np.zeros_like(opd, dtype=np.float64)
    if remove_defocus:
        fit[valid] = coeffs[0] + coeffs[1] * xv + coeffs[2] * yv + coeffs[3] * (xv ** 2 + yv ** 2)
    else:
        fit[valid] = coeffs[0] + coeffs[1] * xv + coeffs[2] * yv

    return (opd - fit) * valid


def compute_wavefront_metrics(
    opd_est_nm: np.ndarray,
    opd_gt_nm: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    wavelength_nm: float = 632.8,
    remove_defocus: bool = False,
) -> dict[str, float]:
    """Compute metrology KPIs strictly inside the clear aperture mask."""
    valid = mask.astype(bool)

    est_aligned = remove_piston_tilt(opd_est_nm, x, y, valid, remove_defocus=remove_defocus)
    gt_aligned = remove_piston_tilt(opd_gt_nm, x, y, valid, remove_defocus=remove_defocus)

    residual = (est_aligned - gt_aligned)[valid]
    rms_error_nm = float(np.sqrt(np.mean(residual ** 2)))
    pv_error_nm = float(np.max(residual) - np.min(residual))

    gt_vals = gt_aligned[valid]
    gt_rms_nm = float(np.sqrt(np.mean(gt_vals ** 2)))
    est_vals = est_aligned[valid]
    est_rms_nm = float(np.sqrt(np.mean(est_vals ** 2)))

    # Marechal Strehl ratio approximation: S ≈ exp(-(2π * σ_waves)^2)
    sigma_waves_gt = gt_rms_nm / wavelength_nm
    sigma_waves_est = est_rms_nm / wavelength_nm
    strehl_gt = float(np.exp(-((2.0 * np.pi * sigma_waves_gt) ** 2)))
    strehl_est = float(np.exp(-((2.0 * np.pi * sigma_waves_est) ** 2)))

    # Cross-check with coherent PSF peak ratio (diffraction-limited vs aberrated)
    psf_strehl_est = _compute_psf_strehl(est_aligned, valid, wavelength_nm)

    return {
        "rms_error_nm": rms_error_nm,
        "pv_error_nm": pv_error_nm,
        "gt_rms_nm": gt_rms_nm,
        "est_rms_nm": est_rms_nm,
        "strehl_marechal_gt": strehl_gt,
        "strehl_marechal_est": strehl_est,
        "strehl_psf_est": psf_strehl_est,
        "strehl_abs_error": float(abs(strehl_est - strehl_gt)),
    }


def _compute_psf_strehl(opd_nm: np.ndarray, mask: np.ndarray, wavelength_nm: float) -> float:
    """Compute Strehl ratio from coherent pupil FFT peak intensity."""
    phase_rad = 2.0 * np.pi * (opd_nm / wavelength_nm)
    pupil_aberrated = mask * np.exp(1j * phase_rad)
    pupil_ideal = mask.astype(np.complex128)

    # Zero-pad 2x for Nyquist-sampled PSF peak
    n = opd_nm.shape[0]
    psf_aberrated = np.abs(np.fft.fftshift(np.fft.fft2(pupil_aberrated, s=(2 * n, 2 * n)))) ** 2
    psf_ideal = np.abs(np.fft.fftshift(np.fft.fft2(pupil_ideal, s=(2 * n, 2 * n)))) ** 2
    return float(np.max(psf_aberrated) / (np.max(psf_ideal) + 1e-12))


def compute_mtf_1d(opd_nm: np.ndarray, mask: np.ndarray, wavelength_nm: float) -> np.ndarray:
    """Compute radially averaged 1D MTF slice along x-axis from coherent pupil."""
    phase_rad = 2.0 * np.pi * (opd_nm / wavelength_nm)
    pupil = mask * np.exp(1j * phase_rad)
    n = opd_nm.shape[0]
    psf = np.abs(np.fft.fftshift(np.fft.fft2(pupil, s=(2 * n, 2 * n)))) ** 2
    otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    mtf = np.abs(otf) / (np.abs(otf[n, n]) + 1e-12)
    return mtf[n, n:]


def summarize_monte_carlo(
    rms_errors_nm: list[float],
    acceptance_rms_nm: float = 15.0,
) -> dict[str, float]:
    """Summarize Monte Carlo repeatability: mean, std, 95% CI, and outlier rate."""
    arr = np.asarray(rms_errors_nm, dtype=np.float64)
    n = len(arr)
    mean_nm = float(np.mean(arr))
    std_nm = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95_nm = float(1.96 * std_nm / np.sqrt(max(n, 1)))
    outlier_rate = float(np.mean(arr > acceptance_rms_nm))
    return {
        "n_trials": n,
        "mean_rms_nm": mean_nm,
        "std_rms_nm": std_nm,
        "ci95_nm": ci95_nm,
        "max_rms_nm": float(np.max(arr)),
        "outlier_rate": outlier_rate,
    }
