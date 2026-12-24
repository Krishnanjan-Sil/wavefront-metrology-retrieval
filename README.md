# Wavefront Metrology & Differentiable Phase Retrieval

A modular, physics-consistent optical metrology benchmark for **single-frame carrier-fringe interferometry** and **differentiable wavefront retrieval**, built with `prysm`, `scikit-image`, `PyTorch`, and `JAX/Optax`.

Designed to mirror industrial optical metrology workflows (e.g., Fizeau/Twyman-Green interferometry, lithography pupil qualification, and Gage R&R repeatability).

## Architecture

```mermaid
flowchart LR
    A[prysm Forward Model<br/>Zernike + MSF Ripple + Carrier] --> B[Noisy Interferogram<br/>SNR 15 / 25 / 35 dB]
    B --> C[Classical Baseline<br/>2D FFT + unwrap_phase]
    C --> D[PyTorch Diff. Solver<br/>Zernike + TV Residual]
    C --> E[JAX/Optax Refiner<br/>Zernike + Smoothness]
    D --> F[Metrology Metrics<br/>RMS/PV nm, Strehl, MTF, 95% CI]
    E --> F
```

## Key Engineering Highlights

1. **Mask-Aware Losses & Projections:** All RMS, Total Variation (TV), and Zernike least-squares projections are computed strictly inside the clear aperture (`rho <= 1.0`), preventing boundary-bleed artifacts.
2. **Unit & Reference-Frame Hygiene:** Wavefront figure errors are reported in **nm** *after* least-squares piston, tip, and tilt removal (`remove_piston_tilt`), separating alignment terms from optical surface/wavefront figure.
3. **Physics-Consistent Differentiable Solvers:** Instead of black-box image-to-image networks that can hallucinate fringes, both the PyTorch and JAX/Optax solvers optimize a low-rank Zernike + regularized residual grid through the exact interferometric intensity equation:
   $$I(x, y) = \frac{1}{2}\left[1 + \cos\big(2\pi \cdot \text{OPD}_{\text{waves}}(x, y) + \phi_{\text{carrier}}(x, y)\big)\right] \cdot M(x, y)$$

## Repository Structure

```text
wavefront-metrology-retrieval/
├── README.md
├── requirements.txt
├── configs/
│   └── metrology_spec.yaml          # Wavelength, NA, pupil grid, noise levels, Zernike bounds
├── notebooks/
│   └── 00_colab_quickstart.ipynb    # Google Colab Drive mount + CLI runner
├── src/
│   ├── __init__.py
│   ├── forward_model.py             # prysm pupil/Zernike synthesis + noisy interferograms
│   ├── classical_baseline.py        # 2D FFT sideband demodulation + unwrap_phase
│   ├── solvers/
│   │   ├── torch_gerchberg_saxton.py # PyTorch differentiable forward-model solver
│   │   └── jax_pinn_unwrap.py       # JAX/Optax physics-informed residual refiner
│   ├── metrics.py                   # PV, RMS (nm), Marechal/PSF Strehl, MTF, 95% CI
│   └── pipeline.py                  # End-to-end CLI runner + JSON/CSV/MD/figure export
├── tests/
│   └── test_forward_consistency.py  # Unit checks on mask support, units, and baseline
└── outputs/                         # Hero figures & benchmark summary
```

## Quickstart

```bash
pip install -r requirements.txt
python3 -m pytest -v tests/
python3 -m src.pipeline --config configs/metrology_spec.yaml --output-dir outputs --trials 10
```

## Results & Hero Figures

- [Benchmark Summary Table](outputs/benchmark_summary.md)
- `outputs/hero_wavefront_comparison.png` — Interferogram, ground-truth OPD, Classical FFT, and PyTorch Differentiable recovery.
- `outputs/hero_snr_benchmark.png` — Monte Carlo RMS error (nm) with 95% confidence intervals across 15, 25, and 35 dB SNR.
- `outputs/hero_mtf_consistency.png` — Modulation Transfer Function (MTF) consistency against ground truth.

## Failure-Mode Analysis: Where Classical Unwrapping Breaks

Classical 2D FFT carrier-fringe demodulation + `skimage.restoration.unwrap_phase` fails when:
- **Low SNR (< 15 dB) or heavy speckle:** Noise-induced $2\pi$ phase singularities cause localized unwrapping tears that propagate across the pupil.
- **Dense fringes / aliasing:** When local wavefront slopes approach the carrier frequency, the first-order sideband overlaps with DC or higher harmonics, causing bandpass truncation artifacts.

**How the differentiable solvers help:** By warm-starting from the classical estimate and optimizing directly against the cosine intensity forward model with mask-aware TV/smoothness regularization, the PyTorch and JAX/Optax solvers suppress high-frequency noise and heal localized unwrapping tears without violating physical fringe consistency.

## Author

**Krishnanjan Sil**

## References & Citations

1. Dube, B. D. (2019). *prysm: A Python optics module*. Journal of Open Source Software, 4(37), 1352. https://doi.org/10.21105/joss.01352
2. Takeda, M., Ina, H., & Kobayashi, S. (1982). *Fourier-transform method of fringe-pattern analysis for computer-based topography and interferometry*. Journal of the Optical Society of America, 72(1), 156–160.
3. Herráez, M. A., Burton, D. R., Lalor, M. J., & Gdeisat, M. A. (2002). *Fast two-dimensional phase-unwrapping algorithm based on sorting by reliability following a noncontinuous path*. Applied Optics, 41(35), 7437–7444. (`skimage.restoration.unwrap_phase`)
4. Malacara, D. (Ed.). (2007). *Optical Shop Testing* (3rd ed.). John Wiley & Sons.
5. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS.
6. Bradbury, J., et al. (2018). *JAX: composable transformations of Python+NumPy programs*; DeepMind Optax.

