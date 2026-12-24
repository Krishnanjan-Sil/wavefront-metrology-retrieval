"""Classical carrier-fringe Fourier demodulation + phase unwrapping baseline."""

from __future__ import annotations

import time
import numpy as np
from skimage.restoration import unwrap_phase

from src.metrics import remove_piston_tilt


def solve_classical_fft(
    interferogram: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    carrier_rad: np.ndarray,
    wavelength_nm: float = 632.8,
    filter_radius_ratio: float = 0.35,
) -> dict[str, np.ndarray | float]:
    """Recover wavefront OPD (nm) via 2D FFT sideband filtering and phase unwrapping.

    Steps:
        1. 2D FFT of interferogram.
        2. Locate first-order carrier sideband peak in positive frequency half-plane.
        3. Bandpass-filter around the sideband and shift to DC (or inverse-FFT).
        4. Extract wrapped phase, unwrap with skimage.restoration.unwrap_phase,
           subtract known carrier_rad, and remove piston/tip/tilt inside mask.
    """
    t0 = time.perf_counter()
    h, w = interferogram.shape
    valid = mask.astype(bool)

    # 1. Subtract DC (mean intensity) inside mask and compute 2D FFT
    dc_removed = (interferogram - np.mean(interferogram[valid])) * valid
    spectrum = np.fft.fftshift(np.fft.fft2(dc_removed))

    # 2. Find carrier sideband peak in positive kx half-plane (excluding DC)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dc_excl = ((yy - cy) ** 2 + (xx - cx) ** 2) > (max(4, int(0.03 * h)) ** 2)
    pos_half = (xx > cx) & dc_excl

    mag = np.abs(spectrum) * pos_half
    peak_y, peak_x = np.unravel_index(np.argmax(mag), mag.shape)

    # 3. Super-Gaussian bandpass filter around sideband (preserves phase modulation)
    radius = max(10.0, 0.65 * np.hypot(peak_y - cy, peak_x - cx))
    dist_sq = (yy - peak_y) ** 2 + (xx - peak_x) ** 2
    bp_mask = np.exp(-((dist_sq / (radius ** 2)) ** 2))

    filtered_spec = spectrum * bp_mask
    analytic_signal = np.fft.ifft2(np.fft.ifftshift(filtered_spec))
    wrapped_phase = np.angle(analytic_signal)

    # 4. Unwrap phase (mask-aware via masked array)
    masked_wrapped = np.ma.array(wrapped_phase, mask=~valid)
    unwrapped = unwrap_phase(masked_wrapped)
    unwrapped_arr = np.asarray(unwrapped.filled(0.0), dtype=np.float64)

    # Subtract carrier and convert rad -> nm
    opd_rad = (unwrapped_arr - carrier_rad) * valid
    opd_nm = opd_rad * (wavelength_nm / (2.0 * np.pi))
    opd_nm = remove_piston_tilt(opd_nm, x, y, valid)

    elapsed_s = time.perf_counter() - t0
    return {
        "opd_nm": opd_nm,
        "runtime_s": float(elapsed_s),
    }
