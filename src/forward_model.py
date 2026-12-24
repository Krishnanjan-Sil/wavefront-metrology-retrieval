"""Physics forward model for interferometric wavefront synthesis using prysm."""

from __future__ import annotations

import numpy as np
from prysm.coordinates import cart_to_polar, make_xy_grid
from prysm.polynomials import zernike_nm


def get_zernike_indices(max_n: int = 4, include_piston_tilt: bool = False) -> list[tuple[int, int]]:
    """Return standard (n, m) Zernike mode indices up to radial order max_n."""
    indices: list[tuple[int, int]] = []
    start_n = 0 if include_piston_tilt else 2
    for n in range(start_n, max_n + 1):
        for m in range(-n, n + 1, 2):
            indices.append((n, m))
    return indices


def build_zernike_basis(
    rho: np.ndarray,
    phi: np.ndarray,
    mask: np.ndarray,
    max_n: int = 4,
    include_piston_tilt: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build masked Zernike basis tensor of shape (K, H, W)."""
    indices = get_zernike_indices(max_n=max_n, include_piston_tilt=include_piston_tilt)
    basis = np.stack([zernike_nm(n, m, rho, phi) * mask for (n, m) in indices], axis=0)
    return basis.astype(np.float64), indices


def synthesize_interferogram(
    n_samples: int = 256,
    pupil_radius_mm: float = 5.0,
    wavelength_nm: float = 632.8,
    zernike_coeffs_waves: dict[tuple[int, int], float] | None = None,
    tilt_waves_x: float = 12.0,
    tilt_waves_y: float = 0.0,
    mid_spatial_ripple_waves: float = 0.0,
    mid_spatial_freq_cycles: float = 6.0,
    snr_db: float = 30.0,
    occlusion_fraction: float = 0.0,
    seed: int = 42,
) -> dict[str, np.ndarray | float]:
    """Synthesize paired ground-truth wavefront OPD and noisy carrier-fringe interferogram.

    Args:
        n_samples: Grid size (N x N).
        pupil_radius_mm: Clear aperture radius in mm.
        wavelength_nm: Laser wavelength in nm.
        zernike_coeffs_waves: Mapping of (n, m) -> amplitude in waves.
        tilt_waves_x: Carrier fringe tilt in waves across pupil radius along x.
        tilt_waves_y: Carrier fringe tilt in waves across pupil radius along y.
        mid_spatial_ripple_waves: Optional mid-spatial-frequency ripple amplitude (waves).
        mid_spatial_freq_cycles: Spatial frequency of MSF ripple (cycles per radius).
        snr_db: Signal-to-noise ratio in dB for additive Gaussian intensity noise.
        occlusion_fraction: Optional central obscuration radius fraction (0 to <1).
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing coordinate grids, mask, ground-truth OPD (nm & waves),
        carrier phase (rad), and noisy interferogram.
    """
    rng = np.random.default_rng(seed)
    x, y = make_xy_grid(n_samples, diameter=2.0 * pupil_radius_mm)
    rho, phi = cart_to_polar(x / pupil_radius_mm, y / pupil_radius_mm)

    mask = rho <= 1.0
    if occlusion_fraction > 0.0:
        mask = mask & (rho >= occlusion_fraction)

    # Wavefront OPD in waves
    opd_waves = np.zeros_like(rho, dtype=np.float64)
    if zernike_coeffs_waves:
        for (n, m), amp in zernike_coeffs_waves.items():
            opd_waves += amp * zernike_nm(n, m, rho, phi)

    if mid_spatial_ripple_waves != 0.0:
        opd_waves += mid_spatial_ripple_waves * np.sin(
            2.0 * np.pi * mid_spatial_freq_cycles * rho
        ) * np.cos(2.0 * phi)

    opd_waves = opd_waves * mask

    # Carrier tilt for single-frame spatial-carrier interferometry
    carrier_waves = tilt_waves_x * (x / pupil_radius_mm) + tilt_waves_y * (y / pupil_radius_mm)
    phase_rad = 2.0 * np.pi * (opd_waves + carrier_waves)

    # Intensity interferogram with shot/read-style noise
    clean_fringes = 0.5 * (1.0 + np.cos(phase_rad)) * mask
    signal_power = float(np.mean(clean_fringes[mask] ** 2))
    noise_std = float(np.sqrt(signal_power / (10.0 ** (snr_db / 10.0))))
    noise = rng.normal(0.0, noise_std, size=clean_fringes.shape)
    noisy_fringes = np.clip(clean_fringes + noise, 0.0, 1.0) * mask

    return {
        "x": x,
        "y": y,
        "rho": rho,
        "phi": phi,
        "mask": mask,
        "opd_waves": opd_waves,
        "opd_nm": opd_waves * wavelength_nm,
        "carrier_rad": (2.0 * np.pi * carrier_waves) * mask,
        "interferogram": noisy_fringes,
        "wavelength_nm": float(wavelength_nm),
        "noise_std": noise_std,
    }
