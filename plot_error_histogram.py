"""Plot the distribution of per-row forecast error for scored rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_forecast_accuracy import BASE_DENOM_GROUPS, VALUE_SCALES, read_scaled_detail


HISTOGRAM_NAME = "error_histogram.png"


def scored_errors(detail: pd.DataFrame) -> np.ndarray:
    scored = detail.loc[detail["accuracy_status"].eq("scored")]
    return (scored["best_forecast"] - scored["actualDemand"]).to_numpy(dtype=float)


def write_error_histogram(errors: np.ndarray, value_scale: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    absolute = np.abs(errors)
    positive = absolute[absolute > 0]
    zero_errors = int((errors == 0).sum())
    over_forecast = int((errors > 0).sum())
    under_forecast = int((errors < 0).sum())

    figure, axis = plt.subplots(figsize=(10, 6))
    try:
        if positive.size:
            lower = float(positive.min())
            upper = float(positive.max())
            if lower == upper:
                lower = upper / 10
            axis.hist(
                positive,
                bins=np.geomspace(lower, upper, 41),
                color="#4C78A8",
                edgecolor="white",
            )
            median = float(np.median(positive))
            axis.axvline(
                median,
                color="#E45756",
                linestyle="--",
                label=f"Median: {median:,.3g}",
            )
            axis.set_xscale("log")
            axis.legend()
        else:
            axis.text(
                0.5,
                0.5,
                "No positive forecast errors to plot",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set(
            title=f"Forecast error by scored row ({value_scale} values)",
            xlabel="|forecast - actual| (log scale for positive values)",
            ylabel="Number of scored rows",
        )
        axis.text(
            0.99,
            0.98,
            f"Exact-zero error: {zero_errors:,}\n"
            f"Over-forecast: {over_forecast:,}\n"
            f"Under-forecast: {under_forecast:,}",
            ha="right",
            va="top",
            transform=axis.transAxes,
        )
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        type=Path,
        required=True,
        help="Combined forecast/actuals CSV or CSV.GZ file.",
    )
    parser.add_argument(
        "--base-denom-group",
        choices=sorted(BASE_DENOM_GROUPS),
        help="Keep only series in this inclusive baseDenomId group.",
    )
    parser.add_argument(
        "--value-scale",
        choices=sorted(VALUE_SCALES),
        default="raw",
        help="raw uses best_forecast/actualDemand; normalized divides both by denom_value.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output folder for the histogram.",
    )
    args = parser.parse_args()
    try:
        detail = read_scaled_detail(args.file, args.value_scale, args.base_denom_group)
        errors = scored_errors(detail)
        histogram_path = args.out / HISTOGRAM_NAME
        write_error_histogram(errors, args.value_scale, histogram_path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not plot forecast error: {exc}\n")
    print(f"Wrote error histogram for {errors.size:,} scored rows to {histogram_path}")


if __name__ == "__main__":
    main()
