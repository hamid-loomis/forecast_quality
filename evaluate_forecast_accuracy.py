"""Calculate horizon-wide NRMSE_RMS for each forecast series and run."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from forecast_reader import read_export


REQUIRED_COLUMNS = [
    "unique_id",
    "baseDenomId",
    "ds",
    "ForecastRunDate",
    "horizon_days",
    "best_forecast",
    "actualDemand",
    "actual_match_status",
]
SUMMARY_KEYS = ["unique_id", "ForecastRunDate", "baseDenomId"]
SERIES_METADATA_COLUMNS = [
    "historical_as_of_date",
    "historical_activity_score_0_to_5",
    "historical_score_0_to_5",
    "historical_scoring_method",
    "historical_series_type",
    "historical_score_status",
    "historical_status",
    "historical_is_intermittent",
    "historical_score_cap",
    "historical_score_cap_applied",
    "historical_recent_inactive_run_cap_triggered",
    "historical_score_cap_state",
    "score_match_status",
    "scores_file",
]
MATCH_STATUSES = {"matched", "no_actual_row", "invalid_actual"}
BASE_DENOM_GROUPS = {"1-5": (1, 5), "6-14": (6, 14)}
SERIES_TYPE_CHOICES = ("all", "regular", "intermittent")
OUTPUT_NAME = "forecast_accuracy_by_series.csv"
NRMSE_RMS_HISTOGRAM_NAME = "nrmse_rms_histogram.png"
PICKLE_SUFFIXES = (".pkl", ".pickle")
INPUT_SUFFIXES = (".csv", ".csv.gz", *PICKLE_SUFFIXES)
VALUE_SCALES = {
    "raw": {},
    "normalized": {
        "best_forecast": "best_forecast_normalized",
        "actualDemand": "actualDemand_normalized",
    },
}


def input_paths(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.name.lower().endswith(INPUT_SUFFIXES)
    )
    if not paths:
        raise FileNotFoundError(f"No .csv, .csv.gz, or pickle files in {folder}")
    return paths


def calendar_days(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if (
        not is_datetime64_any_dtype(parsed.dtype)
        or parsed.dt.tz is not None
        or parsed.isna().any()
    ):
        raise ValueError(f"{values.name} must contain non-null dates without time zones.")
    return parsed.dt.normalize()


def prepare_accuracy_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Combined forecast/actuals data is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Combined forecast/actuals data contains no rows.")

    result = frame.copy()
    if result["unique_id"].isna().any():
        raise ValueError("Combined forecast/actuals data contains a null unique_id.")
    base_denom = pd.to_numeric(result["baseDenomId"], errors="coerce")
    finite_base_denom = np.isfinite(base_denom.to_numpy(dtype=float))
    if (
        base_denom.isna().any()
        or not finite_base_denom.all()
        or not np.equal(base_denom, np.floor(base_denom)).all()
    ):
        raise ValueError("baseDenomId must contain non-null integer IDs.")
    result["baseDenomId"] = base_denom.astype("int64")
    if result.groupby("unique_id", sort=False)["baseDenomId"].nunique().gt(1).any():
        raise ValueError("baseDenomId must be constant within each series.")
    result["ds"] = calendar_days(result["ds"])
    result["ForecastRunDate"] = calendar_days(result["ForecastRunDate"])

    expected_horizon = (result["ds"] - result["ForecastRunDate"]).dt.days
    supplied_horizon = pd.to_numeric(result["horizon_days"], errors="coerce")
    valid_horizon = supplied_horizon.notna() & np.isfinite(supplied_horizon.to_numpy(dtype=float))
    if not valid_horizon.all() or not supplied_horizon.eq(expected_horizon).all():
        raise ValueError("horizon_days must equal ds minus ForecastRunDate in calendar days.")
    result["horizon_days"] = expected_horizon.astype("int64")

    status = result["actual_match_status"].astype("string")
    if status.isna().any() or not status.isin(MATCH_STATUSES).all():
        raise ValueError(
            "actual_match_status must contain only matched, no_actual_row, or invalid_actual."
        )

    result["best_forecast"] = pd.to_numeric(result["best_forecast"], errors="coerce").astype(float)
    result["actualDemand"] = pd.to_numeric(result["actualDemand"], errors="coerce").astype(float)
    forecast = result["best_forecast"].to_numpy()
    actual = result["actualDemand"].to_numpy()
    finite_forecast = np.isfinite(forecast)
    finite_actual = np.isfinite(actual)

    row_status = np.full(len(result), "scored", dtype=object)
    row_status[status.eq("no_actual_row").to_numpy()] = "no_actual_row"
    invalid_actual = status.eq("invalid_actual").to_numpy()
    invalid_actual |= status.eq("matched").to_numpy() & ~finite_actual
    row_status[invalid_actual] = "invalid_actual"
    invalid_forecast = status.eq("matched").to_numpy() & finite_actual & ~finite_forecast
    row_status[invalid_forecast] = "invalid_forecast"
    row_status[(result["horizon_days"].to_numpy() < 0)] = "pre_run_target"

    result["accuracy_status"] = row_status
    return result


def summarize_accuracy(detail: pd.DataFrame) -> pd.DataFrame:
    metadata_columns = [
        column for column in SERIES_METADATA_COLUMNS if column in detail.columns
    ]
    for column in metadata_columns:
        distinct = detail.groupby(SUMMARY_KEYS, sort=False, dropna=False)[column].nunique(
            dropna=False
        )
        if distinct.gt(1).any():
            raise ValueError(f"{column} must be constant within each forecast series and run.")

    forecast = detail["best_forecast"].to_numpy()
    actual = detail["actualDemand"].to_numpy()
    scoreable = detail["accuracy_status"].eq("scored").to_numpy()
    work = detail.assign(
        _scored=scoreable.astype("int64"),
        _no_actual=detail["accuracy_status"].eq("no_actual_row").astype("int64"),
        _invalid_actual=detail["accuracy_status"].eq("invalid_actual").astype("int64"),
        _invalid_forecast=detail["accuracy_status"].eq("invalid_forecast").astype("int64"),
        _pre_run=detail["accuracy_status"].eq("pre_run_target").astype("int64"),
        _squared_error=np.where(scoreable, np.square(forecast - actual), 0.0),
        _squared_actual=np.where(scoreable, np.square(actual), 0.0),
        _scored_horizon=detail["horizon_days"].where(scoreable),
    )
    summary = (
        work.groupby(SUMMARY_KEYS, as_index=False, sort=True)
        .agg(
            forecast_rows=("unique_id", "size"),
            forecast_horizon_min_days=("horizon_days", "min"),
            forecast_horizon_max_days=("horizon_days", "max"),
            scored_periods=("_scored", "sum"),
            scored_horizon_min_days=("_scored_horizon", "min"),
            scored_horizon_max_days=("_scored_horizon", "max"),
            no_actual_rows=("_no_actual", "sum"),
            invalid_actual_rows=("_invalid_actual", "sum"),
            invalid_forecast_rows=("_invalid_forecast", "sum"),
            pre_run_rows=("_pre_run", "sum"),
            _squared_error=("_squared_error", "sum"),
            _squared_actual=("_squared_actual", "sum"),
        )
    )
    has_scores = summary["scored_periods"].to_numpy() > 0
    squared_error = summary["_squared_error"].to_numpy()
    squared_actual = summary["_squared_actual"].to_numpy()
    nrmse_rms = np.full(len(summary), np.nan)
    defined = has_scores & (squared_actual > 0)
    nrmse_rms[defined] = np.sqrt(squared_error[defined] / squared_actual[defined])
    nrmse_rms[has_scores & (squared_actual == 0) & (squared_error == 0)] = 0.0
    summary["nrmse_rms"] = nrmse_rms
    summary = summary.drop(
        columns=["_squared_error", "_squared_actual"]
    )
    if metadata_columns:
        metadata = (
            work.groupby(SUMMARY_KEYS, as_index=False, sort=True)
            .agg(**{column: (column, "first") for column in metadata_columns})
        )
        summary = summary.merge(metadata, on=SUMMARY_KEYS, how="left", validate="one_to_one")
    return summary


def select_value_scale(frame: pd.DataFrame, value_scale: str) -> pd.DataFrame:
    """Use the chosen value scale as best_forecast and actualDemand."""
    mapping = VALUE_SCALES[value_scale]
    missing = [source for source in mapping.values() if source not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return frame.assign(**{target: frame[source] for target, source in mapping.items()})


def filter_series_type(frame: pd.DataFrame, series_type: str | None) -> pd.DataFrame:
    if series_type in (None, "all"):
        return frame
    if "historical_series_type" not in frame.columns:
        raise ValueError("historical_series_type is required to filter by series type.")
    return frame.loc[frame["historical_series_type"].eq(series_type)]


def read_combined(
    path: Path, value_sources: list[str], trust_pickle: bool = False
) -> pd.DataFrame:
    if path.name.lower().endswith(PICKLE_SUFFIXES):
        return read_export(path, trust_pickle=trust_pickle)
    columns = pd.read_csv(path, nrows=0).columns
    wanted = [*REQUIRED_COLUMNS, *value_sources, *SERIES_METADATA_COLUMNS]
    return pd.read_csv(
        path,
        usecols=[column for column in wanted if column in columns],
        low_memory=False,
    )


def read_scaled_detail(
    path: Path,
    value_scale: str = "raw",
    base_denom_group: str | None = None,
    trust_pickle: bool = False,
    series_type: str | None = None,
) -> pd.DataFrame:
    value_sources = list(VALUE_SCALES[value_scale].values())
    frame = read_combined(path, value_sources, trust_pickle)
    missing = [
        column for column in [*REQUIRED_COLUMNS, *value_sources] if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    available_metadata = [
        column for column in SERIES_METADATA_COLUMNS if column in frame.columns
    ]
    frame = frame[[*REQUIRED_COLUMNS, *value_sources, *available_metadata]]
    detail = prepare_accuracy_data(select_value_scale(frame, value_scale))
    detail = filter_series_type(detail, series_type)
    if base_denom_group is not None:
        lower, upper = BASE_DENOM_GROUPS[base_denom_group]
        detail = detail.loc[detail["baseDenomId"].between(lower, upper)]
    return detail


def evaluate_paths(
    paths: list[Path],
    base_denom_group: str | None = None,
    value_scale: str = "raw",
    trust_pickle: bool = False,
    series_type: str | None = None,
) -> pd.DataFrame:
    summaries = []
    for path in paths:
        try:
            detail = read_scaled_detail(
                path, value_scale, base_denom_group, trust_pickle, series_type
            )
            if detail.empty:
                continue
            summary = summarize_accuracy(detail)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        summary.insert(0, "combined_file", path.name)
        summary.insert(1, "base_denom_group", base_denom_group or "all")
        summary.insert(2, "value_scale", value_scale)
        summaries.append(summary)
    if not summaries:
        group = f" in baseDenomId group {base_denom_group}" if base_denom_group else ""
        raise ValueError(f"No series found{group}.")
    return pd.concat(summaries, ignore_index=True)


def nrmse_rms_histogram_values(summary: pd.DataFrame) -> tuple[np.ndarray, int, int]:
    scored = pd.to_numeric(summary["nrmse_rms"], errors="coerce").dropna().to_numpy()
    tolerance = 1e-10
    if (~np.isfinite(scored)).any() or (scored < -tolerance).any():
        raise ValueError("NRMSE_RMS values must be finite and non-negative.")
    scored = np.clip(scored, 0, None)
    zero_scores = int((scored == 0).sum())
    return scored[scored > 0], zero_scores, len(summary) - len(scored)


def write_nrmse_rms_histogram(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, zero_scores, unscored = nrmse_rms_histogram_values(summary)

    fig, axis = plt.subplots(figsize=(10, 6))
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
            axis.axvline(median, color="#E45756", linestyle="--", label=f"Median: {median:,.1f}")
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
        axis.set(
            title="NRMSE_RMS by series and run",
            xlabel="NRMSE_RMS (log scale for positive values)",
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
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--file",
        type=Path,
        help="One combined forecast/actuals CSV, CSV.GZ, or pandas pickle file.",
    )
    source.add_argument(
        "--folder",
        type=Path,
        help="Folder of combined forecast/actuals CSV, CSV.GZ, or pickle files.",
    )
    parser.add_argument(
        "--trust-pickle",
        action="store_true",
        help="Allow reading pandas pickles. Only use for files from a trusted producer.",
    )
    parser.add_argument(
        "--base-denom-group",
        choices=sorted(BASE_DENOM_GROUPS),
        help="Keep only forecast series with baseDenomId in this inclusive range.",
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
        default=Path("forecast_accuracy_output"),
        help="Output folder for the summary CSV and histogram.",
    )
    args = parser.parse_args()

    try:
        paths = [args.file] if args.file is not None else input_paths(args.folder)
        summary_path = args.out / OUTPUT_NAME
        paths = [path for path in paths if path.resolve() != summary_path.resolve()]
        if not paths:
            raise ValueError("No combined forecast/actuals inputs remain after excluding the output.")
        summary = evaluate_paths(
            paths, args.base_denom_group, args.value_scale, args.trust_pickle, args.series_type
        )
        args.out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)
        nrmse_rms_histogram_path = args.out / NRMSE_RMS_HISTOGRAM_NAME
        write_nrmse_rms_histogram(summary, nrmse_rms_histogram_path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not evaluate forecast accuracy: {exc}\n")
    print(f"Wrote {len(summary):,} per-series accuracy rows to {summary_path}")
    print(f"Wrote NRMSE_RMS histogram to {nrmse_rms_histogram_path}")
    print(f"Defined NRMSE_RMS series/run pairs: {int(summary['nrmse_rms'].notna().sum()):,}")


if __name__ == "__main__":
    main()
