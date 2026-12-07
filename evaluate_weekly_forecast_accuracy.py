"""Calculate Monday-Sunday aggregate forecast accuracy per series and run."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_forecast_accuracy import (
    BASE_DENOM_GROUPS,
    SERIES_METADATA_COLUMNS,
    SERIES_TYPE_CHOICES,
    VALUE_SCALES,
    filter_series_type,
    nrmse_rms_histogram_values,
    prepare_accuracy_data,
    read_combined,
    select_value_scale,
    summarize_accuracy,
)


WEEK_SUMMARY_KEYS = [
    "unique_id",
    "ForecastRunDate",
    "baseDenomId",
    "week_start_date",
]
SERIES_KEYS = ["unique_id", "ForecastRunDate", "baseDenomId"]
WEEK_OUTPUT_NAME = "forecast_accuracy_by_week.csv"
SERIES_OUTPUT_NAME = "forecast_accuracy_by_series_weekly.csv"
HISTOGRAM_NAME = "weekly_nrmse_rms_histogram.png"
NRMSE_BY_WEEK_OUTPUT_NAME = "nrmse_rms_by_week.csv"
NRMSE_BY_WEEK_HISTOGRAM_NAME = "nrmse_rms_by_week_histograms.png"
WEEKLY_AGGREGATE_BY_WEEK_HISTOGRAM_NAME = "weekly_aggregate_nrmse_rms_by_week_histograms.png"


def metadata_for_groups(
    frame: pd.DataFrame, keys: list[str]
) -> tuple[list[str], pd.DataFrame]:
    metadata_columns = [
        column for column in SERIES_METADATA_COLUMNS if column in frame.columns
    ]
    for column in metadata_columns:
        distinct = frame.groupby(keys, sort=False, dropna=False)[column].nunique(
            dropna=False
        )
        if distinct.gt(1).any():
            raise ValueError(f"{column} must be constant within each group.")
    if not metadata_columns:
        return [], pd.DataFrame()
    metadata = (
        frame.groupby(keys, as_index=False, sort=True)
        .agg(**{column: (column, "first") for column in metadata_columns})
    )
    return metadata_columns, metadata


def prepare_weekly_detail(frame: pd.DataFrame) -> pd.DataFrame:
    detail = prepare_accuracy_data(frame)
    if detail.duplicated(["unique_id", "ForecastRunDate", "ds"]).any():
        raise ValueError(
            "Combined data contains duplicate (unique_id, ForecastRunDate, target day) rows."
        )
    detail = detail.assign(
        week_start_date=detail["ds"] - pd.to_timedelta(
            detail["ds"].dt.day_of_week, unit="D"
        ),
        week_end_date=lambda rows: rows["week_start_date"] + pd.Timedelta(days=6),
        _scored=detail["accuracy_status"].eq("scored").astype("int64"),
        _no_actual=detail["accuracy_status"].eq("no_actual_row").astype("int64"),
        _invalid_actual=detail["accuracy_status"].eq("invalid_actual").astype("int64"),
        _invalid_forecast=detail["accuracy_status"].eq("invalid_forecast").astype("int64"),
        _pre_run=detail["accuracy_status"].eq("pre_run_target").astype("int64"),
    )
    return detail


def weekly_metric(
    frame: pd.DataFrame, error_sum: str, actual_sum: str, scored_days: str
) -> pd.Series:
    error = frame[error_sum].to_numpy(dtype=float)
    actual = frame[actual_sum].to_numpy(dtype=float)
    scorable = frame[scored_days].to_numpy(dtype=int) > 0
    result = np.full(len(frame), np.nan)
    defined = scorable & (np.square(actual) > 0)
    result[defined] = np.sqrt(np.square(error[defined]) / np.square(actual[defined]))
    result[scorable & (actual == 0.0) & (error == 0.0)] = 0.0
    return pd.Series(result, index=frame.index)


def summarize_weeks(detail: pd.DataFrame) -> pd.DataFrame:
    metadata_columns, metadata = metadata_for_groups(detail, WEEK_SUMMARY_KEYS)
    scored_forecast = detail["best_forecast"].where(detail["accuracy_status"].eq("scored"))
    scored_actual = detail["actualDemand"].where(detail["accuracy_status"].eq("scored"))
    work = detail.assign(
        _scored_forecast=scored_forecast,
        _scored_actual=scored_actual,
    )
    summary = (
        work.groupby(WEEK_SUMMARY_KEYS, as_index=False, sort=True, dropna=False)
        .agg(
            week_end_date=("week_end_date", "first"),
            forecast_calendar_days=("ds", "nunique"),
            scored_days=("_scored", "sum"),
            no_actual_days=("_no_actual", "sum"),
            invalid_actual_days=("_invalid_actual", "sum"),
            invalid_forecast_days=("_invalid_forecast", "sum"),
            pre_run_days=("_pre_run", "sum"),
            weekly_forecast=("_scored_forecast", "sum"),
            weekly_actual=("_scored_actual", "sum"),
        )
    )
    summary["week_status"] = np.select(
        [
            summary["forecast_calendar_days"].lt(7),
            summary["scored_days"].eq(7),
            summary["scored_days"].eq(0),
        ],
        ["horizon_partial", "complete", "unscored"],
        default="data_partial",
    )
    summary["daily_coverage"] = summary["scored_days"] / 7.0
    summary["weekly_error"] = summary["weekly_forecast"] - summary["weekly_actual"]
    summary["weekly_absolute_error"] = summary["weekly_error"].abs()
    summary["weekly_squared_error"] = np.square(summary["weekly_error"])
    summary["weekly_actual_squared"] = np.square(summary["weekly_actual"])
    summary["weekly_nrmse_rms"] = weekly_metric(
        summary, "weekly_error", "weekly_actual", "scored_days"
    )
    if metadata_columns:
        summary = summary.merge(
            metadata, on=WEEK_SUMMARY_KEYS, how="left", validate="one_to_one"
        )
    return summary


def summarize_weekly_horizon(weeks: pd.DataFrame) -> pd.DataFrame:
    metadata_columns, metadata = metadata_for_groups(weeks, SERIES_KEYS)
    complete = weeks.loc[weeks["week_status"].eq("complete")].copy()
    complete = complete.assign(
        _complete_week=1,
        _partial_week=0,
    )
    excluded = weeks.loc[~weeks["week_status"].eq("complete")].copy()
    excluded = excluded.assign(
        _complete_week=0,
        _partial_week=1,
    )
    work = pd.concat([complete, excluded], ignore_index=True)
    work["_weekly_squared_error"] = work["weekly_squared_error"].where(
        work["week_status"].eq("complete"), 0.0
    )
    work["_weekly_actual_squared"] = work["weekly_actual_squared"].where(
        work["week_status"].eq("complete"), 0.0
    )
    work["_complete_scored_days"] = work["scored_days"].where(
        work["week_status"].eq("complete"), 0
    )
    summary = (
        work.groupby(SERIES_KEYS, as_index=False, sort=True)
        .agg(
            forecast_weeks=("week_start_date", "size"),
            complete_weeks=("_complete_week", "sum"),
            excluded_partial_or_data_weeks=("_partial_week", "sum"),
            complete_scored_days=("_complete_scored_days", "sum"),
            horizon_week_start=("week_start_date", "min"),
            horizon_week_end=("week_end_date", "max"),
            weekly_squared_error=("_weekly_squared_error", "sum"),
            weekly_actual_squared=("_weekly_actual_squared", "sum"),
        )
    )
    has_weeks = summary["complete_weeks"].to_numpy() > 0
    squared_error = summary["weekly_squared_error"].to_numpy(dtype=float)
    squared_actual = summary["weekly_actual_squared"].to_numpy(dtype=float)
    metric = np.full(len(summary), np.nan)
    defined = has_weeks & (squared_actual > 0)
    metric[defined] = np.sqrt(squared_error[defined] / squared_actual[defined])
    metric[
        has_weeks & (squared_actual == 0.0) & (squared_error == 0.0)
    ] = 0.0
    summary["weekly_nrmse_rms"] = metric
    if metadata_columns:
        summary = summary.merge(
            metadata, on=SERIES_KEYS, how="left", validate="one_to_one"
        )
    return summary


def load_weekly_detail(
    path: Path,
    base_denom_group: str | None = None,
    value_scale: str = "raw",
    trust_pickle: bool = False,
    series_type: str | None = None,
) -> pd.DataFrame:
    required = [
        "unique_id",
        "baseDenomId",
        "ds",
        "ForecastRunDate",
        "horizon_days",
        "best_forecast",
        "actualDemand",
        "actual_match_status",
    ]
    value_sources = list(VALUE_SCALES[value_scale].values())
    loaded = read_combined(path, value_sources, trust_pickle)
    missing = [column for column in [*required, *value_sources] if column not in loaded.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
    available_metadata = [
        column for column in SERIES_METADATA_COLUMNS if column in loaded.columns
    ]
    frame = loaded[[*required, *value_sources, *available_metadata]]
    try:
        frame = select_value_scale(frame, value_scale)
        frame = filter_series_type(frame, series_type)
        if base_denom_group is not None:
            lower, upper = BASE_DENOM_GROUPS[base_denom_group]
            frame = frame.loc[frame["baseDenomId"].between(lower, upper)]
        if frame.empty:
            raise ValueError(f"No rows found in baseDenomId group {base_denom_group}.")
        return prepare_weekly_detail(frame)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def summarize_nrmse_by_week(detail: pd.DataFrame, weeks: pd.DataFrame) -> pd.DataFrame:
    """Series NRMSE_RMS over only the scored days of each Monday-Sunday week."""
    summaries = []
    for week_start, rows in detail.groupby("week_start_date", sort=True):
        summary = summarize_accuracy(rows)
        summary.insert(3, "week_start_date", week_start)
        summaries.append(summary)
    by_week = pd.concat(summaries, ignore_index=True)
    return by_week.merge(
        weeks[[*WEEK_SUMMARY_KEYS, "week_status"]],
        on=WEEK_SUMMARY_KEYS,
        how="left",
        validate="one_to_one",
    )


def summarize_file(
    path: Path,
    base_denom_group: str | None = None,
    value_scale: str = "raw",
    trust_pickle: bool = False,
    series_type: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    detail = load_weekly_detail(
        path, base_denom_group, value_scale, trust_pickle, series_type
    )
    try:
        weeks = summarize_weeks(detail)
        horizon = summarize_weekly_horizon(weeks)
        by_week = summarize_nrmse_by_week(detail, weeks)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return weeks, horizon, by_week


def evaluate_file(
    path: Path,
    base_denom_group: str | None = None,
    value_scale: str = "raw",
    trust_pickle: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks, horizon, _ = summarize_file(path, base_denom_group, value_scale, trust_pickle)
    return weeks, horizon


def weekly_histogram_values(summary: pd.DataFrame) -> tuple[np.ndarray, int, int]:
    scored = pd.to_numeric(
        summary["weekly_nrmse_rms"], errors="coerce"
    ).dropna().to_numpy()
    tolerance = 1e-10
    if (~np.isfinite(scored)).any() or (scored < -tolerance).any():
        raise ValueError("weekly_nrmse_rms values must be finite and non-negative.")
    scored = np.clip(scored, 0, None)
    zero_scores = int((scored == 0).sum())
    return scored[scored > 0], zero_scores, len(summary) - len(scored)


def write_weekly_histogram(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, zero_scores, unscored = weekly_histogram_values(summary)
    figure, axis = plt.subplots(figsize=(10, 6))
    try:
        if values.size:
            lower = float(values.min())
            upper = float(values.max())
            if lower == upper:
                lower = upper / 10 if upper else 0.1
            axis.hist(
                values,
                bins=np.geomspace(lower, upper, 41),
                color="#4C78A8",
                edgecolor="white",
            )
            median = float(np.median(values))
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
                "No positive weekly NRMSE_RMS scores to plot",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set(
            title="Weekly aggregate NRMSE_RMS by series and run",
            xlabel="Weekly NRMSE_RMS (log scale for positive values)",
            ylabel="Number of series",
        )
        axis.text(
            0.99,
            0.98,
            f"Exact-zero NRMSE_RMS: {zero_scores:,}\nBlank: {unscored:,}",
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


def write_nrmse_by_week_histograms(
    by_week: pd.DataFrame,
    path: Path,
    title: str = "Series NRMSE_RMS within each complete week",
) -> None:
    """One log-scale histogram per complete week, sharing bins and y-axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    complete = by_week.loc[by_week["week_status"].eq("complete")]
    week_starts = [pd.Timestamp(week) for week in sorted(complete["week_start_date"].unique())]
    if not week_starts:
        raise ValueError("No complete weeks to plot.")
    panels = [
        (week, *nrmse_rms_histogram_values(complete.loc[complete["week_start_date"].eq(week)]))
        for week in week_starts
    ]
    all_positive = np.concatenate([values for _, values, _, _ in panels])
    if all_positive.size:
        lower = float(all_positive.min())
        upper = float(all_positive.max())
        if lower == upper:
            lower = upper / 10
        bins = np.geomspace(lower, upper, 41)

    figure, axes = plt.subplots(
        1, len(panels), figsize=(6 * len(panels), 5.5), sharey=True, squeeze=False
    )
    try:
        for axis, (week, values, zero_scores, unscored) in zip(axes[0], panels):
            if values.size:
                axis.hist(values, bins=bins, color="#4C78A8", edgecolor="white")
                median = float(np.median(values))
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
                    "No positive NRMSE_RMS scores to plot",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            week_end = week + pd.Timedelta(days=6)
            axis.set(
                title=f"{week:%b %d} to {week_end:%b %d, %Y}",
                xlabel="NRMSE_RMS (log scale for positive values)",
            )
            axis.text(
                0.99,
                0.98,
                f"Exact-zero NRMSE_RMS: {zero_scores:,}\nBlank: {unscored:,}",
                ha="right",
                va="top",
                transform=axis.transAxes,
            )
            axis.grid(axis="y", alpha=0.25)
        axes[0][0].set_ylabel("Number of series")
        figure.suptitle(title)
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
        help="Combined forecast/actuals CSV, CSV.GZ, or pandas pickle file.",
    )
    parser.add_argument(
        "--trust-pickle",
        action="store_true",
        help="Allow reading pandas pickles. Only use for files from a trusted producer.",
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
        "--series-type",
        choices=SERIES_TYPE_CHOICES,
        default="all",
        help="Keep only series with this historical_series_type (default: all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output folder for weekly and series-level reports.",
    )
    args = parser.parse_args()
    try:
        weeks, horizon, by_week = summarize_file(
            args.file,
            args.base_denom_group,
            args.value_scale,
            args.trust_pickle,
            args.series_type,
        )
        weeks.insert(0, "value_scale", args.value_scale)
        horizon.insert(0, "value_scale", args.value_scale)
        by_week.insert(0, "value_scale", args.value_scale)
        args.out.mkdir(parents=True, exist_ok=True)
        week_path = args.out / WEEK_OUTPUT_NAME
        series_path = args.out / SERIES_OUTPUT_NAME
        histogram_path = args.out / HISTOGRAM_NAME
        by_week_path = args.out / NRMSE_BY_WEEK_OUTPUT_NAME
        by_week_histogram_path = args.out / NRMSE_BY_WEEK_HISTOGRAM_NAME
        weekly_aggregate_histogram_path = args.out / WEEKLY_AGGREGATE_BY_WEEK_HISTOGRAM_NAME
        weeks.to_csv(week_path, index=False)
        horizon.to_csv(series_path, index=False)
        write_weekly_histogram(horizon, histogram_path)
        by_week.to_csv(by_week_path, index=False)
        has_complete_weeks = by_week["week_status"].eq("complete").any()
        if has_complete_weeks:
            write_nrmse_by_week_histograms(by_week, by_week_histogram_path)
            write_nrmse_by_week_histograms(
                weeks.rename(columns={"weekly_nrmse_rms": "nrmse_rms"}),
                weekly_aggregate_histogram_path,
                "Weekly-aggregated NRMSE_RMS within each complete week",
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not evaluate weekly forecast accuracy: {exc}\n")

    print(f"Wrote {len(weeks):,} series/week rows to {week_path}")
    print(f"Wrote {len(horizon):,} series/horizon rows to {series_path}")
    print(f"Wrote weekly NRMSE_RMS histogram to {histogram_path}")
    print(f"Wrote {len(by_week):,} series/week NRMSE_RMS rows to {by_week_path}")
    if has_complete_weeks:
        print(f"Wrote per-week NRMSE_RMS histograms to {by_week_histogram_path}")
        print(
            "Wrote weekly-aggregated per-week NRMSE_RMS histograms to "
            f"{weekly_aggregate_histogram_path}"
        )
    else:
        print("No complete weeks; per-week NRMSE_RMS histograms not written.")
    print(
        "Complete-week NRMSE defined: "
        f"{int(horizon['weekly_nrmse_rms'].notna().sum()):,}"
    )
    print(
        "Series with no complete scored week: "
        f"{int((horizon['complete_weeks'] == 0).sum()):,}"
    )


if __name__ == "__main__":
    main()
