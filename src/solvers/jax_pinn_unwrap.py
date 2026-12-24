"""JAX/Optax physics-informed residual phase & Zernike coefficient solver."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.forward_model import build_zernike_basis
from src.metrics import remove_piston_tilt


def solve_jax_optax(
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
    lr: float = 0.03,
    steps: int = 200,
    smoothness_weight: float = 0.015,
) -> dict[str, np.ndarray | float | list[float]]:
    """Refine wavefront OPD (nm) using JAX + Optax Adam with spatial-gradient smoothness."""
    t0 = time.perf_counter()

    basis_np, _ = build_zernike_basis(rho, phi, mask, max_n=max_zernike_n, include_piston_tilt=False)
    basis_j = jnp.asarray(basis_np, dtype=jnp.float32)
    mask_j = jnp.asarray(mask.astype(np.float32))
    target_j = jnp.asarray(interferogram.astype(np.float32))
    carrier_j = jnp.asarray(carrier_rad.astype(np.float32))
    n_valid = jnp.sum(mask_j) + 1e-8

    if init_opd_nm is not None:
        init_waves = (init_opd_nm / wavelength_nm) * mask
        valid = mask.astype(bool)
        B = basis_np[:, valid].T
        c_init, _, _, _ = np.linalg.lstsq(B, init_waves[valid], rcond=None)
        res_init = (init_waves - np.tensordot(c_init, basis_np, axes=(0, 0))) * mask
        params = {
            "coeffs": jnp.asarray(c_init.astype(np.float32)),
            "residual": jnp.asarray(res_init.astype(np.float32)),
        }
    else:
        params = {
            "coeffs": jnp.zeros((basis_j.shape[0],), dtype=jnp.float32),
            "residual": jnp.zeros_like(target_j),
        }

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    def loss_fn(p):
        opd_waves = jnp.tensordot(p["coeffs"], basis_j, axes=([0], [0])) + p["residual"] * mask_j
        phase_rad = 2.0 * jnp.pi * opd_waves + carrier_j
        pred_intensity = 0.5 * (1.0 + jnp.cos(phase_rad)) * mask_j

        data_loss = jnp.sum(((pred_intensity - target_j) ** 2) * mask_j) / n_valid
        dx = (p["residual"][:, 1:] - p["residual"][:, :-1]) * (mask_j[:, 1:] * mask_j[:, :-1])
        dy = (p["residual"][1:, :] - p["residual"][:-1, :]) * (mask_j[1:, :] * mask_j[:-1, :])
        smooth_loss = (jnp.sum(dx ** 2) + jnp.sum(dy ** 2)) / n_valid
        return data_loss + smoothness_weight * smooth_loss

    @jax.jit
    def step(p, state):
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_state = optimizer.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_state, loss

    loss_history: list[float] = []
    for _ in range(steps):
        params, opt_state, loss_val = step(params, opt_state)
        loss_history.append(float(loss_val))

    opd_waves_final = np.asarray(
        jnp.tensordot(params["coeffs"], basis_j, axes=([0], [0])) + params["residual"] * mask_j
    )
    opd_nm = remove_piston_tilt(opd_waves_final * wavelength_nm, x, y, mask)
    elapsed_s = time.perf_counter() - t0
    return {
        "opd_nm": opd_nm,
        "runtime_s": float(elapsed_s),
        "loss_history": loss_history,
        "zernike_coeffs_waves": np.asarray(params["coeffs"]),
    }
