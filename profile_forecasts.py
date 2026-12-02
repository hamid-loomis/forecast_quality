"""Profile every forecast export in a folder and write per-file statistics.

Usage:
    python .\\profile_forecasts.py --folder ".\\october 2026 r2 forecasts" --trust-pickle
    python .\\profile_forecasts.py --file .\\one-export.csv --trust-pickle

Writes three CSVs to --out (default: profile_output):
    file_summary.csv  one row per file: row/series counts, date coverage, check results
    model_stats.csv   one row per file and model column: distribution and sign stats
    series_flags.csv  one row per series and warning, with an example period

Hard checks (each is True/False; None when not applicable). checks_failed counts the False ones:
    required_columns            all columns the pipeline reads are present
    unique_keys                 no duplicate (unique_id, ds) pairs
    no_nulls                    no missing values in any column
    single_run_date             ForecastRunDate has exactly one value
    run_date_matches_filename   ForecastRunDate equals the YYYY-MM-DD in the file name (None if no date)
    calendar_consistent         iso_week matches ds's ISO week and month matches ds's month
    best_model_known            every best_model names a model column
    best_forecast_finite        every best_forecast is numeric and finite
    best_forecast_matches_model best_forecast equals the chosen model's value (within 0.01)
    denom_value_positive        every denom_value is > 0

Observations (reported, not pass/fail):
    rows_before_run_date            rows whose ds is earlier than the run date
    series_starting_before_run_date series whose first ds is earlier than the run date
    rows_per_series_min/max         spread of rows per unique_id
    best_model_top(_share)          most frequently chosen model and its share of rows
    best_forecast_negative_share    share of best_forecast values below zero
    best_forecast_zero_share        share of best_forecast values equal to zero

Model columns are any column starting with LGBM_, RF_ or XGB_.
"""

from __future__ import annotations

import argparse
import gc
from datetime import date
from pathlib import Path
import re

import numpy as np
import pandas as pd

from forecast_reader import read_export


MODEL_COLUMN = re.compile(r"^(LGBM|RF|XGB)_")
REQUIRED_COLUMNS = [
    "unique_id",
    "ds",
    "best_model",
    "best_forecast",
    "ForecastRunDate",
    "iso_week",
    "month",
    "denom_value",
]
FILENAME_DATE = re.compile(r"-(\d{4}-\d{2}-\d{2})\.(?:csv|pkl)$", re.IGNORECASE)
TOLERANCE = 0.01
SERIES_FLAG_COLUMNS = [
    "file", "run_date", "unique_id", "flag", "affected_periods", "example_date", "example_value",
]


def model_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if MODEL_COLUMN.match(column)]


def filename_date(path: Path) -> date | None:
    match = FILENAME_DATE.search(path.name)
    return date.fromisoformat(match[1]) if match else None


def numeric_forecast(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["best_forecast"], errors="coerce").astype(float)


def run_checks(df: pd.DataFrame, models: list[str], file_day: date | None) -> dict[str, bool | None]:
    """Hard checks from the module docstring. Assumes REQUIRED_COLUMNS are present."""
    ds = pd.to_datetime(df["ds"])
    run_dates = pd.to_datetime(df["ForecastRunDate"]).dt.date
    position = df["best_model"].map({name: i for i, name in enumerate(models)})
    known = position.notna()
    values = df[models].to_numpy(dtype=float)
    chosen = values[np.arange(len(df)), position.fillna(0).astype(int).to_numpy()]
    best = numeric_forecast(df).to_numpy()
    finite = np.isfinite(best)
    comparable = known.to_numpy() & finite & np.isfinite(chosen)
    matches = np.abs(chosen[comparable] - best[comparable]) <= TOLERANCE
    iso_week = ds.dt.isocalendar().week.astype(int).to_numpy()
    return {
        "required_columns": True,
        "unique_keys": not df.duplicated(["unique_id", "ds"]).any(),
        "no_nulls": not df.isna().any().any(),
        "single_run_date": run_dates.nunique() == 1,
        "run_date_matches_filename": None
        if file_day is None
        else bool((run_dates == file_day).all()),
        "calendar_consistent": bool(
            (
                (iso_week == df["iso_week"].astype(int).to_numpy())
                & (ds.dt.month.to_numpy() == df["month"].astype(int).to_numpy())
            ).all()
        ),
        "best_model_known": bool(known.all()),
        "best_forecast_finite": bool(finite.all()),
        "best_forecast_matches_model": bool(comparable.all() and matches.all()),
        "denom_value_positive": bool((df["denom_value"] > 0).all()),
    }


def observed_flags(points: pd.DataFrame, flag: str, *, latest: bool = False) -> pd.DataFrame:
    counts = points.groupby("unique_id", sort=False, observed=True)["ds"].nunique()
    examples = points.drop_duplicates("unique_id", keep="last" if latest else "first")
    examples = examples.set_index("unique_id").rename(
        columns={"ds": "example_date", "value": "example_value"}
    )
    return counts.rename("affected_periods").to_frame().join(examples).assign(flag=flag)


def missing_period_flags(points: pd.DataFrame, step_days: int, expected_periods: int) -> pd.DataFrame:
    periods = points[["unique_id", "ds"]].drop_duplicates()
    starts = periods.drop_duplicates("unique_id").set_index("unique_id")["ds"]
    offsets = (periods["ds"] - periods["unique_id"].map(starts)).dt.days
    slots, remainder = offsets // step_days, offsets % step_days
    on_schedule = remainder.eq(0) & slots.lt(expected_periods)
    matched_slots = slots[on_schedule]
    ids = periods.loc[on_schedule, "unique_id"]
    matched = matched_slots.groupby(ids, sort=False, observed=True)
    counts = matched.size()
    incomplete = counts[counts.lt(expected_periods)]

    # In a sorted, unique sequence of slots, the first slot unequal to its rank marks a gap.
    ranks = matched.cumcount()
    gaps = ranks[matched_slots.ne(ranks)].groupby(ids, sort=False, observed=True).min()
    first_missing_slots = gaps.reindex(incomplete.index).fillna(incomplete).astype(int)
    return pd.DataFrame(
        {
            "affected_periods": expected_periods - incomplete,
            "example_date": starts.reindex(incomplete.index)
            + pd.to_timedelta(first_missing_slots * step_days, unit="D"),
            "example_value": np.nan,
            "flag": "missing_periods",
        }
    )


def summarize_series(
    path: Path, df: pd.DataFrame, summary: dict, schedule: tuple[int, int] | None = None
) -> pd.DataFrame:
    points = pd.DataFrame(
        {
            "unique_id": df["unique_id"],
            "ds": pd.to_datetime(df["ds"]).dt.normalize(),
            "value": numeric_forecast(df),
        }
    ).dropna(subset=["unique_id", "ds"]).sort_values("ds", kind="stable", ignore_index=True)
    ids = points["unique_id"]
    finite = np.isfinite(points["value"])
    all_zero = points["value"].eq(0).groupby(ids, sort=False, observed=True).transform("all")
    flags = [
        observed_flags(points[~finite], "invalid_forecast"),
        observed_flags(points[finite & points["value"].lt(0)], "negative_forecast"),
        observed_flags(points[all_zero], "all_zero_forecast"),
    ]
    if summary["check_single_run_date"] and summary["check_run_date_matches_filename"] is not False:
        last_dates = points.groupby("unique_id", sort=False, observed=True)["ds"].transform("max")
        stale = last_dates.lt(pd.Timestamp(summary["run_date"]))
        flags.append(observed_flags(points[stale], "ends_before_run_date", latest=True))
    if schedule is not None:
        flags.append(missing_period_flags(points, *schedule))

    nonempty = [flag for flag in flags if not flag.empty]
    if not nonempty:
        return pd.DataFrame(columns=SERIES_FLAG_COLUMNS)
    return (
        pd.concat(nonempty)
        .reset_index()
        .assign(file=path.name, run_date=summary["run_date"])
        .reindex(columns=SERIES_FLAG_COLUMNS)
    )


def summarize_file(path: Path, df: pd.DataFrame) -> tuple[dict, list[dict]]:
    models = model_columns(df)
    if not models:
        raise ValueError("No model columns (LGBM_/RF_/XGB_) found.")
    checks = run_checks(df, models, filename_date(path))

    ds = pd.to_datetime(df["ds"])
    run_day = pd.to_datetime(df["ForecastRunDate"]).dt.date.mode().iloc[0]
    run_ts = pd.Timestamp(run_day)
    first_ds = ds.groupby(df["unique_id"]).min()
    rows_per_series = df.groupby("unique_id").size()
    top_model = df["best_model"].value_counts(normalize=True)
    best = numeric_forecast(df)
    best = best.where(np.isfinite(best))

    summary = {
        "file": path.name,
        "rows": len(df),
        "columns": len(df.columns),
        "model_columns": len(models),
        "series": df["unique_id"].nunique(),
        "run_date": str(run_day),
        "ds_min": ds.min().date(),
        "ds_max": ds.max().date(),
        "ds_distinct": ds.nunique(),
        "rows_before_run_date": int((ds < run_ts).sum()),
        "series_starting_before_run_date": int((first_ds < run_ts).sum()),
        "rows_per_series_min": int(rows_per_series.min()),
        "rows_per_series_max": int(rows_per_series.max()),
        "null_cells": int(df.isna().sum().sum()),
        "best_model_top": top_model.index[0],
        "best_model_top_share": round(float(top_model.iloc[0]), 4),
        "best_forecast_negative_share": round(float((best < 0).mean()), 4),
        "best_forecast_zero_share": round(float((best == 0).mean()), 4),
        "denom_value_min": float(df["denom_value"].min()),
        "denom_value_max": float(df["denom_value"].max()),
    }
    summary.update({f"check_{name}": value for name, value in checks.items()})
    summary["checks_failed"] = sum(value is False for value in checks.values())

    model_rows = []
    for name in models:
        column = df[name].astype(float)
        quantiles = column.quantile([0.01, 0.5, 0.99])
        model_rows.append(
            {
                "file": path.name,
                "model": name,
                "count": int(column.count()),
                "mean": column.mean(),
                "std": column.std(),
                "min": column.min(),
                "p01": quantiles.loc[0.01],
                "p50": quantiles.loc[0.5],
                "p99": quantiles.loc[0.99],
                "max": column.max(),
                "zero_share": round(float((column == 0).mean()), 4),
                "negative_share": round(float((column < 0).mean()), 4),
                "best_share": round(float((df["best_model"] == name).mean()), 4),
            }
        )
    return summary, model_rows


def export_paths(folder: Path) -> list[Path]:
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".pkl"})
    if not paths:
        raise FileNotFoundError(f"No .csv or .pkl files in {folder}")
    return paths


def profile_paths(
    paths: list[Path],
    trust_pickle: bool,
    *,
    include_series: bool = True,
    schedule: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries, model_rows, series_flags = [], [], []
    for path in paths:
        df = None
        try:
            df = read_export(path, trust_pickle=trust_pickle)
            missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
            if missing:
                raise ValueError(f"Missing required columns: {missing}")
            summary, rows = summarize_file(path, df)
            if include_series:
                flags = summarize_series(path, df, summary, schedule)
                summary.update(
                    series_flagged=flags["unique_id"].nunique(),
                    series_flag_rows=len(flags),
                    period_check_step_days=schedule[0] if schedule is not None else None,
                    period_check_expected_periods=schedule[1] if schedule is not None else None,
                )
                if not flags.empty:
                    series_flags.append(flags)
        except (OSError, ValueError) as exc:
            summary, rows = {"file": path.name, "error": str(exc)}, []
        summaries.append(summary)
        model_rows.extend(rows)
        print(f"{path.name}: {summary.get('rows', 'ERROR')} rows, checks_failed={summary.get('checks_failed', '-')}")
        del df
        gc.collect()
    flags = pd.concat(series_flags, ignore_index=True) if series_flags else pd.DataFrame(columns=SERIES_FLAG_COLUMNS)
    return pd.DataFrame(summaries), pd.DataFrame(model_rows), flags


def profile_folder(folder: Path, trust_pickle: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, models, _ = profile_paths(export_paths(folder), trust_pickle, include_series=False)
    return summaries, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--folder", type=Path, help="Folder with the export files.")
    source.add_argument("--file", type=Path, help="One forecast export to profile.")
    parser.add_argument("--out", type=Path, default=Path("profile_output"), help="Output folder for the CSVs.")
    parser.add_argument("--trust-pickle", action="store_true", help="Allow reading pandas pickles.")
    parser.add_argument("--step-days", type=int, help="Expected calendar days between forecast periods.")
    parser.add_argument("--expected-periods", type=int, help="Expected number of periods from each series' first date.")
    args = parser.parse_args()

    schedule = None
    if args.step_days is not None or args.expected_periods is not None:
        if (args.step_days or 0) < 1 or (args.expected_periods or 0) < 1:
            parser.error("--step-days and --expected-periods must both be positive integers.")
        schedule = (args.step_days, args.expected_periods)
    paths = [args.file] if args.file is not None else export_paths(args.folder)
    file_summary, model_stats, series_flags = profile_paths(paths, args.trust_pickle, schedule=schedule)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, report in (
        ("file_summary.csv", file_summary), ("model_stats.csv", model_stats), ("series_flags.csv", series_flags)
    ):
        report.to_csv(args.out / name, index=False)
    failed = file_summary.get("checks_failed", pd.Series(dtype=float)).fillna(-1)
    print(f"Wrote file_summary.csv, model_stats.csv, and series_flags.csv to {args.out}")
    if schedule is None:
        print("Missing-period check skipped: set both --step-days and --expected-periods to enable it.")
    print(f"Series flags: {len(series_flags)}")
    print(f"Files: {len(file_summary)}, with errors: {file_summary['error'].notna().sum() if 'error' in file_summary else 0}, with failed checks: {(failed > 0).sum()}")


if __name__ == "__main__":
    main()
