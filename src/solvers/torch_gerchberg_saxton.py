"""PyTorch differentiable forward-model phase retrieval solver."""

from __future__ import annotations

import time
import numpy as np
import torch

from src.forward_model import build_zernike_basis
from src.metrics import remove_piston_tilt


def _masked_tv_loss(field: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute anisotropic Total Variation strictly on valid interior edges."""
    dx = field[:, 1:] - field[:, :-1]
    mx = mask[:, 1:] * mask[:, :-1]
    dy = field[1:, :] - field[:-1, :]
    my = mask[1:, :] * mask[:-1, :]
    return (torch.sum(torch.abs(dx) * mx) + torch.sum(torch.abs(dy) * my)) / (
        torch.sum(mx) + torch.sum(my) + 1e-8
    )


def solve_torch_differentiable(
    interferogram: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    rho: np.ndarray,
    phi: np.ndarray,
    mask: np.ndarray,
    carrier_rad: np.ndarray,
    wavelength_nm: float = 632.8,
    init_opd_nm: np.ndarray | None = None,
    max_zernike_n: int = 4,
    lr: float = 0.05,
    steps: int = 250,
    tv_weight: float = 0.01,
    l2_residual_weight: float = 0.005,
    device: str | None = None,
) -> dict[str, np.ndarray | float | list[float]]:
    """Recover wavefront OPD (nm) via differentiable interferogram forward-model fitting.

    Parameterizes:
        opd_waves = sum_k c_k * Z_k(rho, phi) + opd_residual(x, y)
    and minimizes:
        MSE(I_pred, I_obs) + tv_weight * TV(opd_residual) + l2_weight * ||opd_residual||^2
    strictly inside the clear aperture mask.
    """
    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    basis_np, _ = build_zernike_basis(rho, phi, mask, max_n=max_zernike_n, include_piston_tilt=False)
    basis_t = torch.from_numpy(basis_np).to(dev, dtype=torch.float32)  # (K, H, W)
    mask_t = torch.from_numpy(mask.astype(np.float32)).to(dev)
    target_t = torch.from_numpy(interferogram.astype(np.float32)).to(dev)
    carrier_t = torch.from_numpy(carrier_rad.astype(np.float32)).to(dev)

    # Initialize Zernike coefficients from classical estimate if provided
    n_modes = basis_t.shape[0]
    if init_opd_nm is not None:
        init_waves = (init_opd_nm / wavelength_nm) * mask
        # Project onto Zernike basis via least squares on mask
        valid = mask.astype(bool)
        B = basis_np[:, valid].T  # (N_pix, K)
        c_init, _, _, _ = np.linalg.lstsq(B, init_waves[valid], rcond=None)
        coeffs = torch.nn.Parameter(torch.from_numpy(c_init.astype(np.float32)).to(dev))
        res_init = init_waves - np.tensordot(c_init, basis_np, axes=(0, 0))
        opd_residual = torch.nn.Parameter(torch.from_numpy((res_init * mask).astype(np.float32)).to(dev))
    else:
        coeffs = torch.nn.Parameter(torch.zeros(n_modes, device=dev, dtype=torch.float32))
        opd_residual = torch.nn.Parameter(torch.zeros_like(target_t))

    optimizer = torch.optim.Adam([coeffs, opd_residual], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    loss_history: list[float] = []
    n_valid = torch.sum(mask_t) + 1e-8

    for _ in range(steps):
        optimizer.zero_grad()
        opd_waves = torch.tensordot(coeffs, basis_t, dims=([0], [0])) + opd_residual * mask_t
        phase_rad = 2.0 * np.pi * opd_waves + carrier_t
        pred_intensity = 0.5 * (1.0 + torch.cos(phase_rad)) * mask_t

        data_loss = torch.sum(((pred_intensity - target_t) ** 2) * mask_t) / n_valid
        tv_loss = _masked_tv_loss(opd_residual, mask_t)
        l2_loss = torch.sum((opd_residual ** 2) * mask_t) / n_valid
        loss = data_loss + tv_weight * tv_loss + l2_residual_weight * l2_loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.detach().cpu().item()))

    with torch.no_grad():
        opd_waves_final = (
            torch.tensordot(coeffs, basis_t, dims=([0], [0])) + opd_residual * mask_t
        ).cpu().numpy()

    opd_nm = remove_piston_tilt(opd_waves_final * wavelength_nm, x, y, mask)
    elapsed_s = time.perf_counter() - t0
    return {
        "opd_nm": opd_nm,
        "runtime_s": float(elapsed_s),
        "loss_history": loss_history,
        "zernike_coeffs_waves": coeffs.detach().cpu().numpy(),
    }
