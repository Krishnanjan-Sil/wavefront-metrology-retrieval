# Wavefront Metrology Benchmark Summary

Acceptance threshold: **15.0 nm RMS** (after piston/tip/tilt removal inside clear aperture `rho <= 1.0`).

| SNR (dB) | Solver | Mean RMS (nm) | 95% CI (nm) | Max RMS (nm) | Outlier Rate | Mean Time (s) |
|---:|:---|---:|---:|---:|---:|---:|
| 15.0 | `classical_fft` | 8.97 | ±0.08 | 9.20 | 0.0% | 0.021 |
| 15.0 | `torch_diff` | 76.10 | ±0.16 | 76.53 | 100.0% | 0.763 |
| 15.0 | `jax_optax` | 48.95 | ±0.18 | 49.49 | 100.0% | 0.589 |
| 25.0 | `classical_fft` | 8.62 | ±0.02 | 8.70 | 0.0% | 0.021 |
| 25.0 | `torch_diff` | 72.10 | ±0.10 | 72.37 | 100.0% | 0.662 |
| 25.0 | `jax_optax` | 42.59 | ±0.10 | 42.90 | 100.0% | 0.541 |
| 35.0 | `classical_fft` | 8.58 | ±0.01 | 8.60 | 0.0% | 0.020 |
| 35.0 | `torch_diff` | 71.58 | ±0.09 | 71.79 | 100.0% | 0.652 |
| 35.0 | `jax_optax` | 42.39 | ±0.06 | 42.48 | 100.0% | 0.538 |
