"""Plot forecast error distributions by historical score and series type."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SCORE_EDGES = (0.0, 1.5, 2.5, 3.5, 4.5, 5.0)
SERIES_TYPES = ["regular", "intermittent", "insufficient_data", "unknown"]
REQUIRED_COLUMNS = [
    "unique_id",
    "ForecastRunDate",
    "nrmse_rms",
    "historical_score_0_to_5",
    "historical_series_type",
]
CAP_STATE_COLUMN = "historical_score_cap_state"
CAP_STATES = {"applied", "condition_only", "none", "no_score_row", "unknown"}
PLOT_NAMES = {
    "regular": "nrmse_rms_regular_by_score_group.png",
    "intermittent": "nrmse_rms_intermittent_by_score_group.png",
    "insufficient_data": "nrmse_rms_insufficient_data_by_score_group.png",
}
OVERALL_PLOT_NAMES = {
    "all_series": "nrmse_rms_all_series_overall.png",
    "regular": "nrmse_rms_regular_overall.png",
    "intermittent": "nrmse_rms_intermittent_overall.png",
}
STATS_NAME = "nrmse_rms_score_group_statistics.csv"
BINS_NAME = "nrmse_rms_score_group_bins.csv"
CAP_AUDIT_NAME = "nrmse_rms_cap_state_audit.csv"


def parse_score_bin_edges(value: str) -> tuple[float, ...]:
    try:
        edges = tuple(float(edge.strip()) for edge in value.split(","))
    except ValueError as exc:
        raise ValueError("--score-bin-edges must be a comma-separated numeric list.") from exc
    if len(edges) < 2 or not np.isfinite(edges).all():
        raise ValueError("--score-bin-edges requires at least two finite values.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("--score-bin-edges values must be strictly increasing.")
    if edges[0] != 0.0 or edges[-1] != 5.0:
        raise ValueError("--score-bin-edges must start at 0 and end at 5.")
    return edges


def score_group_labels(edges: tuple[float, ...]) -> list[str]:
    labels = []
    for index, (lower, upper) in enumerate(zip(edges, edges[1:]), start=1):
        right = "]" if index == len(edges) - 1 else ")"
        labels.append(f"group_{index} [{lower:g},{upper:g}{right}")
    return [*labels, "no_score"]


def assign_analysis_groups(
    frame: pd.DataFrame, edges: tuple[float, ...] = DEFAULT_SCORE_EDGES
) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Accuracy data is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Accuracy data contains no rows.")
    result = frame.copy()

    if result.duplicated(["unique_id", "ForecastRunDate"], keep=False).any():
        raise ValueError("Accuracy data contains duplicate (unique_id, ForecastRunDate) rows.")

    errors = pd.to_numeric(result["nrmse_rms"], errors="coerce")
    invalid_errors = result["nrmse_rms"].notna() & errors.isna()
    if invalid_errors.any() or np.isinf(errors.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("nrmse_rms must contain only blank or finite numeric values.")
    if errors.lt(0).any():
        raise ValueError("nrmse_rms must be non-negative.")
    result["nrmse_rms"] = errors

    scores = pd.to_numeric(result["historical_score_0_to_5"], errors="coerce")
    invalid_scores = result["historical_score_0_to_5"].notna() & scores.isna()
    if invalid_scores.any() or np.isinf(scores.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(
            "historical_score_0_to_5 must contain only blank or finite numeric values."
        )
    if scores.lt(edges[0]).any() or scores.gt(edges[-1]).any():
        raise ValueError(
            f"historical_score_0_to_5 must be between {edges[0]:g} and {edges[-1]:g}."
        )
    result["historical_score_0_to_5"] = scores

    types = result["historical_series_type"].astype("string").str.strip().str.lower()
    valid_types = set(SERIES_TYPES[:-1])
    unexpected = set(types.dropna()) - valid_types
    if unexpected:
        raise ValueError(
            "historical_series_type contains unsupported values: "
            + ", ".join(sorted(unexpected))
        )
    result["series_type_group"] = types.fillna("unknown")

    labels = score_group_labels(edges)
    score_groups = np.full(len(result), labels[-1], dtype=object)
    present = scores.notna().to_numpy()
    bucket = np.searchsorted(np.asarray(edges), scores[present].to_numpy(), side="right") - 1
    bucket = np.minimum(bucket, len(edges) - 2)
    score_groups[present] = np.asarray(labels[:-1])[bucket]
    result["score_group"] = score_groups

    if CAP_STATE_COLUMN in result:
        cap_states = result[CAP_STATE_COLUMN].astype("string").str.strip().str.lower()
        unexpected_caps = set(cap_states.dropna()) - CAP_STATES
        if unexpected_caps:
            raise ValueError(
                f"{CAP_STATE_COLUMN} contains unsupported values: "
                + ", ".join(sorted(unexpected_caps))
            )
        result[CAP_STATE_COLUMN] = cap_states.fillna("unknown")
    else:
        result[CAP_STATE_COLUMN] = "unknown"
    return result


def load_accuracy_data(path: Path) -> pd.DataFrame:
    columns = pd.read_csv(path, nrows=0).columns
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
    selected = [
        *REQUIRED_COLUMNS,
        *([CAP_STATE_COLUMN] if CAP_STATE_COLUMN in columns else []),
    ]
    return pd.read_csv(path, usecols=selected, low_memory=False)


def histogram_bins(
    values: pd.Series, *, count: int = 40, scale: str = "log"
) -> np.ndarray:
    if count < 2:
        raise ValueError("--histogram-bins must be at least 2.")
    positive = values[values.gt(0)].to_numpy(dtype=float)
    if not positive.size:
        return np.array([0.0, 1.0])
    lower = float(positive.min())
    upper = float(positive.max())
    if scale == "log":
        if lower == upper:
            lower = upper / 10 if upper else 0.1
        return np.geomspace(lower, upper, count + 1)
    if lower == upper:
        upper = lower + 1.0
    return np.linspace(0.0, upper, count + 1)


def summarize_groups(
    frame: pd.DataFrame, score_groups: list[str]
) -> pd.DataFrame:
    rows = []
    for series_type in SERIES_TYPES:
        for score_group in score_groups:
            subset = frame.loc[
                frame["series_type_group"].eq(series_type)
                & frame["score_group"].eq(score_group)
            ]
            finite = subset["nrmse_rms"].dropna()
            positive = finite[finite.gt(0)]
            rows.append(
                {
                    "series_type": series_type,
                    "score_group": score_group,
                    "series_count": len(subset),
                    "defined_nrmse_count": len(finite),
                    "positive_nrmse_count": len(positive),
                    "zero_nrmse_count": int(finite.eq(0).sum()),
                    "blank_nrmse_count": int(subset["nrmse_rms"].isna().sum()),
                    "mean_nrmse": float(finite.mean()) if len(finite) else np.nan,
                    "median_nrmse": float(finite.median()) if len(finite) else np.nan,
                    "p25_nrmse": float(finite.quantile(0.25)) if len(finite) else np.nan,
                    "p75_nrmse": float(finite.quantile(0.75)) if len(finite) else np.nan,
                    "p95_nrmse": float(finite.quantile(0.95)) if len(finite) else np.nan,
                    "min_positive_nrmse": float(positive.min()) if len(positive) else np.nan,
                    "max_nrmse": float(finite.max()) if len(finite) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def summarize_cap_audit(
    frame: pd.DataFrame, score_groups: list[str]
) -> pd.DataFrame:
    rows = []
    for series_type in SERIES_TYPES:
        for score_group in score_groups:
            subset = frame.loc[
                frame["series_type_group"].eq(series_type)
                & frame["score_group"].eq(score_group)
            ]
            for cap_state in sorted(CAP_STATES):
                capped = subset.loc[subset[CAP_STATE_COLUMN].eq(cap_state)]
                if capped.empty:
                    continue
                positive = capped["nrmse_rms"].dropna()
                positive = positive[positive.gt(0)]
                rows.append(
                    {
                        "series_type": series_type,
                        "score_group": score_group,
                        "score_cap_state": cap_state,
                        "series_count": len(capped),
                        "defined_nrmse_count": int(capped["nrmse_rms"].notna().sum()),
                        "zero_nrmse_count": int(capped["nrmse_rms"].eq(0).sum()),
                        "blank_nrmse_count": int(capped["nrmse_rms"].isna().sum()),
                        "median_positive_nrmse": (
                            float(positive.median()) if len(positive) else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


def summarize_histogram_bins(
    frame: pd.DataFrame, edges: np.ndarray, scale: str, score_groups: list[str]
) -> pd.DataFrame:
    rows = []
    for series_type in SERIES_TYPES:
        for score_group in score_groups:
            values = frame.loc[
                frame["series_type_group"].eq(series_type)
                & frame["score_group"].eq(score_group),
                "nrmse_rms",
            ]
            positive = values[values.gt(0)].to_numpy(dtype=float)
            counts, _ = np.histogram(positive, bins=edges)
            for index, count in enumerate(counts):
                rows.append(
                    {
                        "series_type": series_type,
                        "score_group": score_group,
                        "bin_number": index + 1,
                        "bin_left": edges[index],
                        "bin_right": edges[index + 1],
                        "positive_nrmse_count": int(count),
                        "x_scale": scale,
                    }
                )
    return pd.DataFrame(rows)


def write_score_group_histogram(
    frame: pd.DataFrame,
    path: Path,
    *,
    series_type: str,
    score_groups: list[str],
    bins: np.ndarray,
    scale: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [group for group in score_groups if group != "no_score"]
    populated_groups = [
        group
        for group in groups
        if frame.loc[
            frame["series_type_group"].eq(series_type)
            & frame["score_group"].eq(group)
        ].shape[0]
    ]
    if not populated_groups:
        raise ValueError(f"No score-group rows found for {series_type}.")
    columns = len(populated_groups)
    figure, axes = plt.subplots(
        1,
        columns,
        figsize=(max(8.0, 3.5 * columns), 4.2),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    try:
        for column_index, score_group in enumerate(populated_groups):
            axis = axes[0, column_index]
            subset = frame.loc[
                frame["series_type_group"].eq(series_type)
                & frame["score_group"].eq(score_group)
            ]
            finite = subset["nrmse_rms"].dropna()
            positive = finite[finite.gt(0)].to_numpy(dtype=float)
            zero_count = int(finite.eq(0).sum())
            blank_count = int(subset["nrmse_rms"].isna().sum())
            if positive.size:
                weights = np.full(positive.size, 100.0 / positive.size)
                axis.hist(
                    positive,
                    bins=bins,
                    weights=weights,
                    color="#4C78A8",
                    edgecolor="white",
                    linewidth=0.2,
                )
                median = float(np.median(positive))
                axis.axvline(
                    median, color="#E45756", linestyle="--", linewidth=1
                )
                axis.text(
                    0.98,
                    0.95,
                    f"median={median:.3g}",
                    ha="right",
                    va="top",
                    transform=axis.transAxes,
                    fontsize=8,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No positive NRMSE",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                    fontsize=9,
                )
            if scale == "log":
                axis.set_xscale("log")
            axis.text(
                0.02,
                0.96,
                f"n={len(subset):,}  positive={positive.size:,}\n"
                f"zero={zero_count:,}  blank={blank_count:,}",
                ha="left",
                va="top",
                transform=axis.transAxes,
                fontsize=7.5,
            )
            axis.grid(axis="y", alpha=0.2)
            axis.set_title(score_group.replace("_", " "), fontsize=10)
        figure.suptitle(
            f"{series_type.replace('_', ' ').title()} series NRMSE_RMS by score group",
            fontsize=14,
        )
        figure.supxlabel(
            "NRMSE_RMS (log scale; positive values only)"
            if scale == "log"
            else "NRMSE_RMS (positive values only)"
        )
        figure.supylabel("Positive values per bin (%)")
        figure.tight_layout(rect=(0.03, 0.03, 0.99, 0.96))
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)


def write_overall_histogram(
    frame: pd.DataFrame,
    path: Path,
    *,
    series_type: str | None,
    bins: np.ndarray,
    scale: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if series_type is None:
        subset = frame.loc[
            frame["series_type_group"].ne("unknown")
            & frame["score_group"].ne("no_score")
        ]
        title = "All series"
    else:
        subset = frame.loc[
            frame["series_type_group"].eq(series_type)
            & frame["score_group"].ne("no_score")
        ]
        title = f"{series_type.replace('_', ' ').title()} series"
    if subset.empty:
        raise ValueError(f"No rows found for the {title.lower()} overview.")
    finite = subset["nrmse_rms"].dropna()
    positive = finite[finite.gt(0)].to_numpy(dtype=float)
    zero_count = int(finite.eq(0).sum())
    blank_count = int(subset["nrmse_rms"].isna().sum())

    figure, axis = plt.subplots(figsize=(10, 6))
    try:
        if positive.size:
            weights = np.full(positive.size, 100.0 / positive.size)
            axis.hist(
                positive,
                bins=bins,
                weights=weights,
                color="#4C78A8",
                edgecolor="white",
                linewidth=0.3,
            )
            median = float(np.median(positive))
            axis.axvline(
                median,
                color="#E45756",
                linestyle="--",
                label=f"Median: {median:.3g}",
            )
            axis.legend()
        else:
            axis.text(
                0.5,
                0.5,
                "No positive NRMSE",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        if scale == "log":
            axis.set_xscale("log")
        axis.set(
            title=f"{title}: overall NRMSE_RMS",
            xlabel=(
                "NRMSE_RMS (log scale; positive values only)"
                if scale == "log"
                else "NRMSE_RMS (positive values only)"
            ),
            ylabel="Positive values per bin (%)",
        )
        axis.text(
            0.98,
            0.95,
            f"n={len(subset):,}\npositive={positive.size:,}\n"
            f"zero={zero_count:,}\nblank={blank_count:,}",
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
        "--accuracy-file",
        type=Path,
        required=True,
        help="Enriched forecast_accuracy_by_series.csv input.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Folder for the grouped histogram and CSV summaries.",
    )
    parser.add_argument(
        "--score-bin-edges",
        default=",".join(str(value) for value in DEFAULT_SCORE_EDGES),
        help="Comma-separated score edges from 0 to 5 (default: 0,1.5,2.5,3.5,4.5,5).",
    )
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=40,
        help="Number of shared NRMSE bins (default: 40).",
    )
    parser.add_argument(
        "--x-scale",
        choices=["log", "linear"],
        default="log",
        help="X-axis scale for NRMSE (default: log).",
    )
    args = parser.parse_args()

    try:
        score_edges = parse_score_bin_edges(args.score_bin_edges)
        frame = assign_analysis_groups(load_accuracy_data(args.accuracy_file), score_edges)
        score_groups = score_group_labels(score_edges)
        bins = histogram_bins(
            frame["nrmse_rms"], count=args.histogram_bins, scale=args.x_scale
        )
        args.out.mkdir(parents=True, exist_ok=True)
        statistics = summarize_groups(frame, score_groups)
        bin_summary = summarize_histogram_bins(
            frame, bins, args.x_scale, score_groups
        )
        cap_audit = summarize_cap_audit(frame, score_groups)
        statistics.to_csv(args.out / STATS_NAME, index=False)
        bin_summary.to_csv(args.out / BINS_NAME, index=False)
        cap_audit.to_csv(args.out / CAP_AUDIT_NAME, index=False)
        for series_type, filename in PLOT_NAMES.items():
            write_score_group_histogram(
                frame,
                args.out / filename,
                series_type=series_type,
                score_groups=score_groups,
                bins=bins,
                scale=args.x_scale,
            )
        for overview, filename in OVERALL_PLOT_NAMES.items():
            write_overall_histogram(
                frame,
                args.out / filename,
                series_type=None if overview == "all_series" else overview,
                bins=bins,
                scale=args.x_scale,
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not plot NRMSE by score group: {exc}\n")

    print(
        f"Analyzed {len(frame):,} series across "
        f"{len(SERIES_TYPES) - 1} plotted types and "
        f"{len(score_groups) - 1} score groups."
    )
    print(f"Wrote grouped histogram and summaries to {args.out}")


if __name__ == "__main__":
    main()
