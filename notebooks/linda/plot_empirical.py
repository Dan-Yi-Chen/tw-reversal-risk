"""Empirical feature analysis for frozen LightGBM development-period events.

Run from any directory:
    python notebooks/linda/plot_empirical.py
    python notebooks/linda/plot_empirical.py --data data/shap_frozen/shap_dev.parquet

Requires: pandas, numpy, matplotlib, pyarrow (for parquet).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

FEATURES = ["w_high_gap_52", "w_macd_hist", "ma_gap_5"]
COLORS = {"actual": "#277da1", "shap": "#805ad5", "pred": "#e18d38"}


def locate_data(script: Path, specified: str | None) -> Path:
    if specified:
        path = Path(specified).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        return path
    for parent in [Path.cwd(), *script.parents]:
        path = parent / "data" / "shap_frozen" / "shap_dev.parquet"
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Cannot find data/shap_frozen/shap_dev.parquet. "
        "Run from the repository root or pass --data /path/to/shap_dev.parquet."
    )


def configure_font() -> None:
    for path in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]:
        if Path(path).exists():
            try:
                font_manager.fontManager.addfont(path)
                name = font_manager.FontProperties(fname=path).get_name()
                plt.rcParams["font.family"] = name
                print(f"Using font: {name}")
                break
            except Exception:
                pass
    plt.rcParams["axes.unicode_minus"] = False


def read_data(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            raise RuntimeError("Reading Parquet requires pyarrow: pip install pyarrow") from exc
    if path.suffix.lower() == ".csv":
        print("WARNING: Using CSV. Confirm it contains ALL 9,235 development events, not a 1,000-row sample.")
        return pd.read_csv(path)
    raise ValueError("--data must be a .parquet or .csv file")


def wilson_interval(k: np.ndarray, n: np.ndarray, z: float = 1.96):
    """Approximate 95% Wilson interval for a binomial event proportion."""
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def summarize(df: pd.DataFrame, feature: str, n_bins: int) -> pd.DataFrame:
    needed = [feature, "shap_" + feature, "y", "score"]
    part = df[needed].copy()
    for c in needed:
        part[c] = pd.to_numeric(part[c], errors="coerce")
    part = part.replace([np.inf, -np.inf], np.nan).dropna()
    if part.empty:
        raise ValueError(f"No valid rows for {feature}")
    if not part["y"].isin([0, 1]).all():
        raise ValueError(f"y must be binary 0/1 for {feature}")
    if not part["score"].between(0, 1).all():
        raise ValueError(f"score must be a probability between 0 and 1 for {feature}")
    # Quantile binning. duplicates='drop' handles repeated feature values.
    bins = pd.qcut(part[feature], q=n_bins, duplicates="drop")
    part["bin"] = bins
    agg = part.groupby("bin", observed=True).agg(
        n=("y", "size"),
        reversals=("y", "sum"),
        actual_reversal_rate=("y", "mean"),
        mean_shap=("shap_" + feature, "mean"),
        mean_predicted_probability=("score", "mean"),
        feature_min=(feature, "min"),
        feature_max=(feature, "max"),
        feature_mean=(feature, "mean"),
    ).reset_index()
    agg["bin_number"] = np.arange(1, len(agg) + 1)
    agg["feature"] = feature
    agg["bin_interval"] = agg["bin"].astype(str)
    low, high = wilson_interval(agg["reversals"].to_numpy(), agg["n"].to_numpy())
    agg["actual_ci_lower"] = low
    agg["actual_ci_upper"] = high
    return agg.drop(columns="bin")


def plot_panel(ax, stats: pd.DataFrame, kind: str, feature: str) -> None:
    x = stats["bin_number"].to_numpy()
    if kind == "actual":
        y = stats["actual_reversal_rate"].to_numpy() * 100
        low = stats["actual_ci_lower"].to_numpy() * 100
        high = stats["actual_ci_upper"].to_numpy() * 100
        ax.errorbar(x, y, yerr=np.vstack([y-low, high-y]), marker="o",
                    linewidth=2, capsize=3, color=COLORS[kind])
        ax.set_ylabel("Actual reversal rate (%)")
        ax.set_title("Feature vs. Actual Reversal Rate")
        ax.set_ylim(bottom=0, top=100)
    elif kind == "shap":
        ax.plot(x, stats["mean_shap"], marker="o", linewidth=2, color=COLORS[kind])
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel("Mean SHAP (log-odds)")
        ax.set_title("Feature vs. Mean SHAP")
    else:
        ax.plot(x, stats["mean_predicted_probability"] * 100, marker="o",
                linewidth=2, color=COLORS[kind])
        ax.set_ylabel("Mean predicted reversal probability (%)")
        ax.set_title("Feature vs. Mean Predicted Probability")
        ax.set_ylim(bottom=0, top=100)
    ax.set_xticks(x)
    ax.set_xlabel(f"{feature} quantile bin (low → high)")
    ax.grid(axis="y", alpha=0.2)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to full shap_dev.parquet (or explicit CSV)")
    parser.add_argument("--bins", type=int, default=10, help="Number of quantile bins (default 10)")
    parser.add_argument("--features", nargs="+", default=FEATURES, help="Features to analyze")
    args = parser.parse_args()
    if args.bins < 2:
        parser.error("--bins must be >= 2")
    script = Path(__file__).resolve()
    data_path = locate_data(script, args.data)
    out = script.parent / "empirical_charts"
    out.mkdir(parents=True, exist_ok=True)
    configure_font()
    df = read_data(data_path)
    required = {"y", "score"} | set(args.features) | {"shap_" + f for f in args.features}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    print(f"Data: {data_path}\nRows loaded: {len(df)}")
    if len(df) < 9000:
        print("WARNING: Fewer than 9,000 rows; results may not represent the full development set.")
    results = []
    for feature in args.features:
        stats = summarize(df, feature, args.bins)
        results.append(stats)
        print(f"{feature}: {stats['n'].sum()} valid events, {len(stats)} bins")
        for kind, number in [("actual", "01"), ("shap", "02"), ("pred", "03")]:
            fig, ax = plt.subplots(figsize=(9, 5))
            plot_panel(ax, stats, kind, feature)
            save(fig, out / f"{feature}_{number}_{kind}.png")
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        for ax, kind in zip(axes, ["actual", "shap", "pred"]):
            plot_panel(ax, stats, kind, feature)
        fig.suptitle(f"Empirical Feature Analysis — {feature}", fontsize=15)
        save(fig, out / f"{feature}_00_combined.png")
    all_stats = pd.concat(results, ignore_index=True)
    all_stats.to_csv(out / "empirical_bin_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(args.features) * 4} PNG charts and summary CSV to: {out}")


if __name__ == "__main__":
    main()
