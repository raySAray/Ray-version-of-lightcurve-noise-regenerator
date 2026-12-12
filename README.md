# Light-Curve Residual Noise Regenerator

A Python script to inspect light-curve residual time series (`res_lc.dat`), train a 5-fold cross-validated machine learning`RandomForestRegressor` to predict binned `log10(PSD)` spectra, generate synthetic residual realizations with empirical quantile mapping and a residual peak component, and evaluate summary/spectral metrics.

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `matplotlib`
- `networkx`
- `scipy`
- `scikit-learn`
- `ts2vg` (optional; required if you want `HVG ACC` computed)

Install dependencies:

```bash
pip install numpy pandas matplotlib networkx scipy scikit-learn ts2vg
```

## Input Format

Pass a root directory via `--data-dir` that contains subdirectories with `res_lc.dat` files (any `outputs` folder is skipped).

- If a `res_lc.dat` file has 2 or more columns, the second column is read as the residual value.
- If it has 1 column, the first column is read.
- Series with fewer than 32 finite points or zero standard deviation are skipped.

## Usage

```bash
python noise_regenerator.py --data-dir /path/to/residuals --sim-len 6527 --n-bins 64 --sample-idx 0
```

### Arguments

- `--data-dir`: Root directory containing `res_lc.dat` files (default: `.`).
- `--sim-len`: Length of each regenerated time series (default: `6527`).
- `--n-bins`: Number of frequency bins for `log10(PSD)` targets (default: `64`).
- `--sample-idx`: Index of the sample used for the single-sample comparison figure (default: `0`).

## Outputs

- `outputs/tables/regenerated_summary.csv`: Per-sample real vs. regenerated `std`, `skew`, `kurtosis`, `HVG ACC`, and max FFT amplitude.
- `outputs/figures/single_sample_comparison.png`: Amplitude distribution and binned `log10(PSD)` comparison for the selected sample.
