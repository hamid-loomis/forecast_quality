"""Compare per-series NRMSE_RMS distributions across forecast runs."""

import argparse
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_forecast_accuracy import BASE_DENOM_GROUPS, OUTPUT_NAME


PLOT_NAME = "nrmse_rms_comparison.png"
STATS_NAME = "nrmse_rms_run_statistics.csv"


def load_run_data(
    folder: Path, base_denom_group: str
) -> tuple[pd.DataFrame, list[tuple[str, np.ndarray]], pd.DataFrame]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Accuracy output folder does not exist: {folder}")

    group_folder = f"base-denom-{base_denom_group}"
    paths = sorted(
        path for path in folder.rglob(OUTPUT_NAME)
        if path.parent.name == group_folder
    )
    if not paths:
        raise FileNotFoundError(f"No {group_folder} accuracy summaries found in {folder}")

    summaries = []
    scores_by_run = []
    seen_dates = set()
    for path in paths:
        try:
            frame = pd.read_csv(
                path,
                usecols=["unique_id", "ForecastRunDate", "base_denom_group", "nrmse_rms"],
                dtype={"unique_id": "string"},
            )
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

        if frame["unique_id"].isna().any():
            raise ValueError(f"{path}: unique_id must not be null.")
        if frame["unique_id"].duplicated().any():
            raise ValueError(f"{path}: expected at most one row per series.")

        labels = set(frame["base_denom_group"].dropna().astype(str))
        if labels != {base_denom_group}:
            raise ValueError(f"{path}: expected base_denom_group {base_denom_group}.")
        run_dates = pd.to_datetime(frame["ForecastRunDate"], errors="coerce")
        if run_dates.isna().any() or run_dates.nunique() != 1:
            raise ValueError(f"{path}: expected exactly one non-null ForecastRunDate.")
        run_date = run_dates.iloc[0].strftime("%Y-%m-%d")
        if run_date in seen_dates:
            raise ValueError(f"More than one accuracy summary found for {run_date}.")
        seen_dates.add(run_date)

        raw_scores = frame["nrmse_rms"]
        scores = pd.to_numeric(raw_scores, errors="coerce").to_numpy(dtype=float)
        invalid_scores = raw_scores.notna().to_numpy() & np.isnan(scores)
        if invalid_scores.any():
            raise ValueError(f"{path}: NRMSE_RMS values must be blank or numeric.")
        if np.isinf(scores).any():
            raise ValueError(f"{path}: NRMSE_RMS values must be finite.")
        scored = scores[np.isfinite(scores)]
        tolerance = 1e-10
        if (scored < -tolerance).any():
            raise ValueError(f"{path}: NRMSE_RMS values must be non-negative.")
        scored = np.clip(scored, 0, None)
        scores = np.clip(scores, 0, None)
        zero_scores = int((scored == 0).sum())
        plotted = scored[scored > 0]
        summaries.append(
            {
                "ForecastRunDate": run_date,
                "base_denom_group": base_denom_group,
                "series_count": len(frame),
                "scored_series": len(scored),
                "zero_score_series": zero_scores,
                "unscored_series": len(frame) - len(scored),
                "plotted_series": len(plotted),
                "median_plotted_nrmse_rms": float(np.median(plotted)) if plotted.size else np.nan,
                "mean_plotted_nrmse_rms": float(np.mean(plotted)) if plotted.size else np.nan,
            }
        )
        scores_by_run.append(
            pd.Series(
                scores,
                index=pd.Index(frame["unique_id"], name="unique_id"),
                name=run_date,
            )
        )

    score_matrix = pd.concat(scores_by_run, axis=1, join="outer", sort=True)
    score_matrix = score_matrix.reindex(sorted(seen_dates), axis=1)
    distributions = []
    for run_date in score_matrix.columns:
        scores = score_matrix[run_date].to_numpy(dtype=float)
        distributions.append((run_date, scores[np.isfinite(scores) & (scores > 0)]))
    summary = pd.DataFrame(summaries).sort_values("ForecastRunDate", ignore_index=True)
    return summary, distributions, score_matrix


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running_max = 0.0
    total = len(p_values)
    for rank, position in enumerate(order):
        running_max = max(running_max, (total - rank) * p_values[position])
        adjusted[position] = min(1.0, running_max)
    return adjusted


def run_statistical_tests(score_matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scipy.stats import friedmanchisquare, wilcoxon

    if score_matrix.shape[1] < 3:
        raise ValueError("At least three forecast runs are required for the global Friedman test.")
    paired = score_matrix.loc[score_matrix.gt(0).all(axis=1)]
    if paired.empty:
        raise ValueError("No series has a positive NRMSE_RMS in every forecast run.")

    run_dates = list(paired.columns)
    run_values = [paired[run_date].to_numpy(dtype=float) for run_date in run_dates]
    if paired.nunique(axis=1).le(1).all():
        statistic, p_value = 0.0, 1.0
    else:
        result = friedmanchisquare(*run_values)
        statistic, p_value = float(result.statistic), float(result.pvalue)
    run_count = len(run_dates)
    series_count = len(paired)
    global_summary = pd.DataFrame(
        [
            {
                "test": "Friedman repeated-measures rank test",
                "score_filter": "positive NRMSE_RMS in every run",
                "run_count": run_count,
                "paired_series": series_count,
                "degrees_of_freedom": run_count - 1,
                "chi_square_statistic": statistic,
                "p_value": p_value,
                "kendalls_w": statistic / (series_count * (run_count - 1)),
            }
        ]
    )

    pairwise = []
    for left_index, left_date in enumerate(run_dates):
        left = run_values[left_index]
        for right_index in range(left_index + 1, run_count):
            right_date = run_dates[right_index]
            right = run_values[right_index]
            differences = right - left
            nonzero_differences = differences[differences != 0]
            if nonzero_differences.size:
                test = wilcoxon(
                    nonzero_differences,
                    alternative="two-sided",
                    method="approx",
                    zero_method="wilcox",
                )
                wilcoxon_statistic, raw_p_value = float(test.statistic), float(test.pvalue)
            else:
                wilcoxon_statistic, raw_p_value = 0.0, 1.0
            pairwise.append(
                {
                    "run_date_a": left_date,
                    "run_date_b": right_date,
                    "paired_series": series_count,
                    "nonzero_differences": int(nonzero_differences.size),
                    "median_delta_b_minus_a": float(np.median(differences)),
                    "wilcoxon_statistic": wilcoxon_statistic,
                    "p_value": raw_p_value,
                }
            )

    pairwise_results = pd.DataFrame(pairwise)
    pairwise_results["p_value_holm"] = holm_adjust(pairwise_results["p_value"].to_numpy())
    pairwise_results["significant_at_0_05"] = pairwise_results["p_value_holm"] < 0.05
    return global_summary, pairwise_results


def write_comparison_histogram(
    distributions: list[tuple[str, np.ndarray]], base_denom_group: str, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not distributions:
        raise ValueError("No forecast-run distributions to plot.")
    positive = np.concatenate([values for _, values in distributions])
    if positive.size:
        lower = float(positive.min())
        upper = float(positive.max())
        if lower == upper:
            lower = upper / 10 if upper else 0.1
        bins = np.geomspace(lower, upper, 41)

    columns = min(5, len(distributions))
    rows = ceil(len(distributions) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(18, 3.2 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    try:
        for axis, (run_date, values) in zip(axes.flat, distributions):
            if values.size:
                weights = np.full(values.size, 100.0 / values.size)
                axis.hist(
                    values,
                    bins=bins,
                    weights=weights,
                    color="#4C78A8",
                    edgecolor="white",
                    linewidth=0.3,
                )
                axis.set_xscale("log")
                axis.axvline(
                    np.median(values),
                    color="#E45756",
                    linestyle="--",
                    linewidth=1,
                )
            else:
                axis.text(0.5, 0.5, "No nonzero scores", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(run_date)
            axis.grid(axis="y", alpha=0.2)

        for axis in axes.flat[len(distributions):]:
            axis.set_visible(False)

        figure.suptitle(f"NRMSE_RMS by run (baseDenomId {base_denom_group})")
        figure.supxlabel("NRMSE_RMS (log scale for positive values)")
        figure.supylabel("Series per bin (%)")
        figure.legend(
            handles=[
                Line2D([0], [0], color="#E45756", linestyle="--", label="Run median")
            ],
            loc="upper right",
        )
        figure.tight_layout(rect=(0.02, 0.02, 0.98, 0.96))
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path("forecast_accuracy_output"),
        help="Root folder containing per-run accuracy output directories.",
    )
    parser.add_argument(
        "--base-denom-group",
        choices=sorted(BASE_DENOM_GROUPS),
        default="1-5",
        help="Compare this baseDenomId group.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output folder (default: <folder>\\comparison\\base-denom-<group>).",
    )
    args = parser.parse_args()
    output = args.out or args.folder / "comparison" / f"base-denom-{args.base_denom_group}"

    try:
        summary, distributions, score_matrix = load_run_data(args.folder, args.base_denom_group)
        global_test, pairwise_tests = run_statistical_tests(score_matrix)
        output.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output / STATS_NAME, index=False)
        global_test.to_csv(output / "nrmse_rms_global_test.csv", index=False)
        pairwise_tests.to_csv(output / "nrmse_rms_pairwise_tests.csv", index=False)
        write_comparison_histogram(
            distributions,
            args.base_denom_group,
            output / PLOT_NAME,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not compare forecast accuracy: {exc}\n")

    print(f"Compared {len(summary):,} forecast runs.")
    print(
        f"Friedman test: statistic={global_test.loc[0, 'chi_square_statistic']:.3f}, "
        f"p={global_test.loc[0, 'p_value']:.3g}, "
        f"Kendall's W={global_test.loc[0, 'kendalls_w']:.4f}"
    )
    print(f"Wrote comparison plot and statistical reports to {output}")


if __name__ == "__main__":
    main()
