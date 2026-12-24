"""End-to-end metrology benchmarking pipeline, report exporter, and hero figure generator."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.classical_baseline import solve_classical_fft
from src.forward_model import synthesize_interferogram
from src.metrics import compute_mtf_1d, compute_wavefront_metrics, summarize_monte_carlo
from src.solvers.jax_pinn_unwrap import solve_jax_optax
from src.solvers.torch_gerchberg_saxton import solve_torch_differentiable


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_z = cfg["aberrations"]["zernike_coeffs_waves"]
    cfg["aberrations"]["zernike_coeffs_waves"] = {
        ast.literal_eval(k) if isinstance(k, str) else tuple(k): float(v)
        for k, v in raw_z.items()
    }
    return cfg


def run_benchmark(cfg: dict, out_dir: Path, n_trials_override: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    optics = cfg["optics"]
    aberr = cfg["aberrations"]
    noise = cfg["noise"]
    bench = cfg["benchmark"]
    n_trials = n_trials_override or bench["n_trials"]
    base_seed = bench["base_seed"]
    acceptance_nm = bench["acceptance_rms_nm"]

    results_table: list[dict] = []
    hero_sample: dict | None = None

    for snr_db in noise["snr_db_levels"]:
        rms_by_solver = {"classical_fft": [], "torch_diff": [], "jax_optax": []}
        time_by_solver = {"classical_fft": [], "torch_diff": [], "jax_optax": []}

        for i in range(n_trials):
            seed = base_seed + i
            data = synthesize_interferogram(
                n_samples=optics["n_samples"],
                pupil_radius_mm=optics["pupil_radius_mm"],
                wavelength_nm=optics["wavelength_nm"],
                zernike_coeffs_waves=aberr["zernike_coeffs_waves"],
                tilt_waves_x=optics["tilt_waves_x"],
                tilt_waves_y=optics["tilt_waves_y"],
                mid_spatial_ripple_waves=aberr.get("mid_spatial_ripple_waves", 0.0),
                mid_spatial_freq_cycles=aberr.get("mid_spatial_freq_cycles", 6.0),
                snr_db=snr_db,
                occlusion_fraction=noise.get("occlusion_fraction", 0.0),
                seed=seed,
            )

            # 1. Classical FFT baseline
            res_fft = solve_classical_fft(
                data["interferogram"], data["x"], data["y"], data["mask"],
                data["carrier_rad"], data["wavelength_nm"],
            )
            m_fft = compute_wavefront_metrics(
                res_fft["opd_nm"], data["opd_nm"], data["x"], data["y"],
                data["mask"], data["wavelength_nm"],
            )
            rms_by_solver["classical_fft"].append(m_fft["rms_error_nm"])
            time_by_solver["classical_fft"].append(res_fft["runtime_s"])

            # 2. PyTorch differentiable solver (warm-started from classical FFT)
            t_cfg = cfg["solvers"]["torch_gs"]
            res_torch = solve_torch_differentiable(
                data["interferogram"], data["x"], data["y"], data["rho"], data["phi"],
                data["mask"], data["carrier_rad"], data["wavelength_nm"],
                init_opd_nm=res_fft["opd_nm"],
                max_zernike_n=t_cfg["max_zernike_n"],
                lr=t_cfg["lr"],
                steps=t_cfg["steps"],
                tv_weight=t_cfg["tv_weight"],
                l2_residual_weight=t_cfg["l2_residual_weight"],
            )
            m_torch = compute_wavefront_metrics(
                res_torch["opd_nm"], data["opd_nm"], data["x"], data["y"],
                data["mask"], data["wavelength_nm"],
            )
            rms_by_solver["torch_diff"].append(m_torch["rms_error_nm"])
            time_by_solver["torch_diff"].append(res_torch["runtime_s"])

            # 3. JAX/Optax physics-informed refiner
            j_cfg = cfg["solvers"]["jax_pinn"]
            res_jax = solve_jax_optax(
                data["interferogram"], data["x"], data["y"], data["rho"], data["phi"],
                data["mask"], data["carrier_rad"], data["wavelength_nm"],
                init_opd_nm=res_fft["opd_nm"],
                max_zernike_n=j_cfg["max_zernike_n"],
                lr=j_cfg["lr"],
                steps=j_cfg["steps"],
                smoothness_weight=j_cfg["smoothness_weight"],
            )
            m_jax = compute_wavefront_metrics(
                res_jax["opd_nm"], data["opd_nm"], data["x"], data["y"],
                data["mask"], data["wavelength_nm"],
            )
            rms_by_solver["jax_optax"].append(m_jax["rms_error_nm"])
            time_by_solver["jax_optax"].append(res_jax["runtime_s"])

            if snr_db == noise["default_snr_db"] and i == 0:
                hero_sample = {
                    "data": data,
                    "fft": res_fft,
                    "torch": res_torch,
                    "jax": res_jax,
                    "metrics": {"fft": m_fft, "torch": m_torch, "jax": m_jax},
                }

        for solver_name in ["classical_fft", "torch_diff", "jax_optax"]:
            summary = summarize_monte_carlo(rms_by_solver[solver_name], acceptance_nm)
            summary["snr_db"] = snr_db
            summary["solver"] = solver_name
            summary["mean_runtime_s"] = float(np.mean(time_by_solver[solver_name]))
            results_table.append(summary)

    # Export JSON, CSV, Markdown, and Hero Figures
    (out_dir / "benchmark_results.json").write_text(
        json.dumps(results_table, indent=2), encoding="utf-8"
    )
    _export_csv(results_table, out_dir / "benchmark_results.csv")
    _export_markdown(results_table, acceptance_nm, out_dir / "benchmark_summary.md")
    if hero_sample is not None:
        _generate_hero_figures(hero_sample, results_table, out_dir)

    return {"results": results_table}


def _export_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "snr_db", "solver", "n_trials", "mean_rms_nm", "std_rms_nm",
        "ci95_nm", "max_rms_nm", "outlier_rate", "mean_runtime_s",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})


def _export_markdown(rows: list[dict], acceptance_nm: float, path: Path) -> None:
    lines = [
        "# Wavefront Metrology Benchmark Summary",
        "",
        f"Acceptance threshold: **{acceptance_nm:.1f} nm RMS** (after piston/tip/tilt removal inside clear aperture `rho <= 1.0`).",
        "",
        "| SNR (dB) | Solver | Mean RMS (nm) | 95% CI (nm) | Max RMS (nm) | Outlier Rate | Mean Time (s) |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['snr_db']:.1f} | `{r['solver']}` | {r['mean_rms_nm']:.2f} | "
            f"±{r['ci95_nm']:.2f} | {r['max_rms_nm']:.2f} | "
            f"{100.0 * r['outlier_rate']:.1f}% | {r['mean_runtime_s']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_hero_figures(hero: dict, results_table: list[dict], out_dir: Path) -> None:
    data = hero["data"]
    mask = data["mask"]
    gt = np.where(mask, data["opd_nm"], np.nan)
    fft_opd = np.where(mask, hero["fft"]["opd_nm"], np.nan)
    torch_opd = np.where(mask, hero["torch"]["opd_nm"], np.nan)
    vmin, vmax = np.nanmin(gt), np.nanmax(gt)

    # Hero 1: Interferogram + Ground Truth + Recovered Wavefronts
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    axes[0].imshow(data["interferogram"], cmap="gray")
    axes[0].set_title("Noisy Interferogram (25 dB)")
    im1 = axes[1].imshow(gt, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[1].set_title("Ground Truth OPD (nm)")
    axes[2].imshow(fft_opd, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[2].set_title(f"Classical FFT\nRMS err: {hero['metrics']['fft']['rms_error_nm']:.2f} nm")
    axes[3].imshow(torch_opd, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[3].set_title(f"PyTorch Diff.\nRMS err: {hero['metrics']['torch']['rms_error_nm']:.2f} nm")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im1, ax=axes[1:], shrink=0.85, label="OPD (nm)")
    fig.savefig(out_dir / "hero_wavefront_comparison.png", dpi=180)
    plt.close(fig)

    # Hero 2: SNR Sweep & Uncertainty Bar Chart
    snrs = sorted({r["snr_db"] for r in results_table})
    solvers = ["classical_fft", "torch_diff", "jax_optax"]
    labels = ["Classical FFT", "PyTorch Diff.", "JAX/Optax"]
    x_pos = np.arange(len(snrs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for idx, (s_key, s_lbl) in enumerate(zip(solvers, labels)):
        means = [next(r["mean_rms_nm"] for r in results_table if r["snr_db"] == s and r["solver"] == s_key) for s in snrs]
        cis = [next(r["ci95_nm"] for r in results_table if r["snr_db"] == s and r["solver"] == s_key) for s in snrs]
        ax.bar(x_pos + idx * width, means, width, yerr=cis, capsize=4, label=s_lbl)
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels([f"{int(s)} dB" for s in snrs])
    ax.set_ylabel("Wavefront RMS Error (nm)")
    ax.set_title("Monte Carlo Wavefront Recovery Accuracy Across SNR")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_dir / "hero_snr_benchmark.png", dpi=180)
    plt.close(fig)

    # Hero 3: MTF Comparison
    mtf_gt = compute_mtf_1d(data["opd_nm"], mask, data["wavelength_nm"])
    mtf_fft = compute_mtf_1d(hero["fft"]["opd_nm"], mask, data["wavelength_nm"])
    mtf_torch = compute_mtf_1d(hero["torch"]["opd_nm"], mask, data["wavelength_nm"])
    freq = np.linspace(0, 1, len(mtf_gt))

    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    ax.plot(freq, mtf_gt, "k-", lw=2, label="Ground Truth")
    ax.plot(freq, mtf_fft, "--", lw=1.8, label="Classical FFT")
    ax.plot(freq, mtf_torch, "-.", lw=1.8, label="PyTorch Diff.")
    ax.set_xlabel("Normalized Spatial Frequency")
    ax.set_ylabel("MTF")
    ax.set_title("Modulation Transfer Function (MTF) Consistency")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out_dir / "hero_mtf_consistency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run wavefront metrology benchmark pipeline.")
    parser.add_argument("--config", type=str, default="configs/metrology_spec.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--trials", type=int, default=None, help="Override Monte Carlo trial count")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_benchmark(cfg, Path(args.output_dir), n_trials_override=args.trials)
    print(f"Benchmark complete. Reports and figures saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
