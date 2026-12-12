from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from ts2vg import HorizontalVG
    HAS_TS2VG = True
except ImportError:
    HorizontalVG = None
    HAS_TS2VG = False


def load_residual_flux(res_path: Path) -> np.ndarray:
    arr = np.atleast_2d(np.loadtxt(res_path))
    vals = arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0]
    return vals[np.isfinite(vals)]


def compute_hvg_acc(signal: np.ndarray, max_len: int = 6527) -> float:
    if not HAS_TS2VG or HorizontalVG is None:
        return float("nan")
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)][:max_len]
    if len(x) < 4:
        return float("nan")
    graph = HorizontalVG().build(x)
    return float(nx.average_clustering(graph.as_networkx()))


def extract_features_and_psd(signal: np.ndarray, sim_len: int = 6527, n_bins: int = 64):
    xc = signal - np.mean(signal)
    std_val = float(np.std(xc, ddof=1))
    var_val = float(np.var(xc, ddof=1))

    lag1 = float(np.corrcoef(xc[:-1], xc[1:])[0, 1]) if len(xc) > 2 else 0.0
    if not np.isfinite(lag1):
        lag1 = 0.0

    power = (np.abs(np.fft.rfft(xc, n=sim_len)) ** 2) / (sim_len * var_val)
    pos_power = power[1:]
    mid = len(pos_power) // 2
    hf_lf_ratio = float(np.mean(pos_power[mid:]) / (np.mean(pos_power[:mid]) + 1e-12))

    bins = np.array_split(pos_power, n_bins)
    log_psd = np.array([np.log10(np.mean(b) + 1e-12) for b in bins], dtype=float)

    s = pd.Series(xc)
    features = np.array([
        np.log10(std_val + 1e-12),
        float(s.skew()),
        float(s.kurtosis()),
        lag1,
        hf_lf_ratio,
    ], dtype=float)
    return features, log_psd


def synth_from_log_psd(
    pred_log_psd: np.ndarray,
    target_std: float,
    length: int = 6527,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(123)

    n_pos = length // 2
    bin_power = 10.0 ** np.asarray(pred_log_psd, dtype=float)
    splits = np.array_split(np.arange(n_pos), len(bin_power))

    pos_power = np.zeros(n_pos, dtype=float)
    for idxs, p_val in zip(splits, bin_power):
        if len(idxs) > 0:
            pos_power[idxs] = max(float(p_val), 1e-15)

    rfft_len = (length // 2) + 1
    mag = np.zeros(rfft_len, dtype=float)
    mag[1 : 1 + n_pos] = np.sqrt(pos_power * length)

    phases = rng.uniform(0.0, 2.0 * np.pi, size=rfft_len)
    phases[0] = 0.0
    if length % 2 == 0:
        phases[-1] = 0.0

    series = np.fft.irfft(mag * np.exp(1j * phases), n=length)
    curr_std = float(np.std(series, ddof=1))
    if curr_std > 0 and target_std > 0:
        series = (series - np.mean(series)) * (target_std / curr_std)
    return series


def map_empirical_quantiles(synth: np.ndarray, ref_sample: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ref = np.asarray(ref_sample, dtype=float)
    ref = ref[np.isfinite(ref)]
    if len(ref) < 8:
        return synth

    target_std = float(np.std(ref, ddof=1))
    n = len(synth)
    drawn = rng.choice(ref, size=n, replace=(len(ref) < n))
    sorted_drawn = np.sort(drawn)
    ranks = np.argsort(np.argsort(synth))
    mapped = sorted_drawn[ranks]
    mapped = mapped - np.mean(mapped)
    curr_std = float(np.std(mapped, ddof=1))
    if curr_std > 0 and target_std > 0:
        mapped = mapped * (target_std / curr_std)
    return mapped


def add_residual_peak_component(
    series: np.ndarray,
    ref_residual: np.ndarray,
    rng: np.random.Generator,
    scale: float = 0.5,
) -> np.ndarray:
    ref = np.asarray(ref_residual, dtype=float)
    ref = ref[np.isfinite(ref)]
    if len(ref) < 16:
        return series

    target_std = float(np.std(ref, ddof=1))
    n = len(series)
    mag_ref = (2.0 / len(ref)) * np.abs(np.fft.rfft(ref - np.mean(ref)))
    peak_amp = float(np.max(mag_ref[1:])) if len(mag_ref) > 1 else 0.0

    k_bin = int(rng.integers(1, max(2, n // 4)))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    idx = np.arange(n)
    tonal = (scale * peak_amp) * np.sin(2.0 * np.pi * k_bin * idx / n + phase)

    out = series + tonal
    out = out - np.mean(out)
    curr_std = float(np.std(out, ddof=1))
    if curr_std > 0 and target_std > 0:
        out = out * (target_std / curr_std)
    return out


def collect_residuals(base_dir: Path, sim_len: int = 6527, n_bins: int = 64):
    res_files = sorted(
        p for p in base_dir.rglob("res_lc.dat")
        if "outputs" not in p.parts
    )

    records = []
    for res_path in res_files:
        vals = load_residual_flux(res_path)
        if len(vals) < 32:
            continue
        xc = vals - np.mean(vals)
        if float(np.std(xc, ddof=1)) <= 0:
            continue

        feats, log_psd = extract_features_and_psd(xc, sim_len=sim_len, n_bins=n_bins)
        target = str(res_path.parent.relative_to(base_dir))
        records.append({
            "target": target,
            "xc": xc,
            "features": feats,
            "log_psd": log_psd,
            "acc_real": compute_hvg_acc(xc, max_len=sim_len),
        })

    return records


def run_cv_and_compare(base_dir: Path, sim_len: int = 6527, n_bins: int = 64, sample_idx: int = 0) -> None:
    out_tables = base_dir / "outputs" / "tables"
    out_figs = base_dir / "outputs" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    records = collect_residuals(base_dir, sim_len=sim_len, n_bins=n_bins)
    if len(records) < 10:
        raise RuntimeError(f"Expected at least 10 valid residual files, found {len(records)}.")

    X = np.vstack([r["features"] for r in records])
    Y = np.vstack([r["log_psd"] for r in records])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros_like(Y)
    model = make_pipeline(
        StandardScaler(),
        MultiOutputRegressor(RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
    )
    for tr_idx, va_idx in kf.split(X):
        model.fit(X[tr_idx], Y[tr_idx])
        oof_pred[va_idx] = model.predict(X[va_idx])

    rng = np.random.default_rng(2026)
    regen_series = []
    summary_rows = []

    for i, rec in enumerate(records):
        xc = rec["xc"]
        std_val = float(np.std(xc, ddof=1))
        ts_psd = synth_from_log_psd(oof_pred[i], target_std=std_val, length=sim_len, rng=rng)
        ts_qm = map_empirical_quantiles(ts_psd, xc, rng=rng)
        ts_final = add_residual_peak_component(ts_qm, xc, rng=rng, scale=0.5)
        regen_series.append(ts_final)

        mag_real = (2.0 / len(xc)) * np.abs(np.fft.rfft(xc))[1:]
        mag_regen = (2.0 / len(ts_final)) * np.abs(np.fft.rfft(ts_final))[1:]
        s_real = pd.Series(xc)
        s_regen = pd.Series(ts_final)

        summary_rows.append({
            "target": rec["target"],
            "std_real": std_val,
            "std_regen": float(np.std(ts_final, ddof=1)),
            "skew_real": float(s_real.skew()),
            "skew_regen": float(s_regen.skew()),
            "kurt_real": float(s_real.kurtosis()),
            "kurt_regen": float(s_regen.kurtosis()),
            "acc_real": rec["acc_real"],
            "acc_regen": compute_hvg_acc(ts_final, max_len=sim_len),
            "max_fft_real": float(np.max(mag_real)),
            "max_fft_regen": float(np.max(mag_regen)),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_tables / "regenerated_summary.csv", index=False)

    # Single-sample diagnostic comparison
    idx = min(max(0, sample_idx), len(records) - 1)
    xc_real = records[idx]["xc"][:sim_len]
    if len(xc_real) < sim_len:
        xc_real = np.pad(xc_real, (0, sim_len - len(xc_real)), mode="wrap")
    ts_one = regen_series[idx]

    r_pearson, _ = pearsonr(xc_real, ts_one)
    r_spearman, _ = spearmanr(xc_real, ts_one)
    _, bins_real = extract_features_and_psd(xc_real, sim_len=sim_len, n_bins=n_bins)
    _, bins_regen = extract_features_and_psd(ts_one, sim_len=sim_len, n_bins=n_bins)
    r_psd, _ = pearsonr(bins_real, bins_regen)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(xc_real, bins=35, density=True, alpha=0.6, label="Real")
    axes[0].hist(ts_one, bins=35, density=True, alpha=0.6, label="Regenerated")
    axes[0].set_title(f"Distribution: {records[idx]['target']}")
    axes[0].legend()

    axes[1].plot(bins_real, marker="o", markersize=3, label="Real Binned Log10-PSD")
    axes[1].plot(bins_regen, marker="x", markersize=3, linestyle="--", label="Regen Binned Log10-PSD")
    axes[1].set_title(f"Binned Log10-PSD (r={r_psd:.3f}, time r={r_pearson:.3f}, rho={r_spearman:.3f})")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_figs / "single_sample_comparison.png", dpi=150)
    plt.close(fig)

    print(f"Processed {len(records)} samples.")
    print(f"Mean HVG ACC real:  {df_summary['acc_real'].mean():.6f}")
    print(f"Mean HVG ACC regen: {df_summary['acc_regen'].mean():.6f}")
    print(f"Saved summary to:   {out_tables / 'regenerated_summary.csv'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Regenerate light-curve residual noise and evaluate metrics.")
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Directory containing residual folders.")
    parser.add_argument("--sim-len", type=int, default=6527, help="Length of generated series.")
    parser.add_argument("--n-bins", type=int, default=64, help="Number of log-PSD frequency bins.")
    parser.add_argument("--sample-idx", type=int, default=0, help="Index of sample used in diagnostic plot.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cv_and_compare(
        base_dir=args.data_dir,
        sim_len=args.sim_len,
        n_bins=args.n_bins,
        sample_idx=args.sample_idx,
    )
