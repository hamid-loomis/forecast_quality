"""Join preprocessed forecasts to preprocessed demand for the in-window target days.

Forecast rows whose target day falls between the window start and end are
joined on (clientId, c3BranchId, clientDenomId, activityDate).
Missing actuals are filled with 0 and flagged in actual_filled. The joined output
also carries the columns the accuracy evaluator reads: actual_match_status,
horizon_days, and the *_normalized values (divided by denom_value).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
FORECAST_FILE = OUTPUT_DIR / "forecasts_preprocessed_2026-10-29.pkl"
DEMAND_FILE = OUTPUT_DIR / "demand_preprocessed_2026-11-29.pkl"
JOIN_KEYS = ["clientId", "c3BranchId", "clientDenomId", "activityDate"]


def load_forecast(path: Path) -> pd.DataFrame:
    forecast = pd.read_pickle(path)
    parts = forecast["unique_id"].str.split("-", expand=True).astype("int64")
    forecast = forecast.assign(
        clientId=parts[0].to_numpy(),
        c3BranchId=parts[1].to_numpy(),
        clientDenomId=parts[2].to_numpy(),
        activityDate=forecast["ds"],
    )
    return forecast


def filter_window(forecast: pd.DataFrame, window_start: pd.Timestamp, window_end: pd.Timestamp) -> pd.DataFrame:
    in_window = forecast["activityDate"].between(window_start, window_end)
    return forecast.loc[in_window].reset_index(drop=True)


def load_demand(path: Path) -> pd.DataFrame:
    demand = pd.read_pickle(path)
    return demand[JOIN_KEYS + ["actualDemand"]]


def add_derived_columns(joined: pd.DataFrame) -> pd.DataFrame:
    """Add the match status, horizon, and normalized values that accuracy evaluation reads."""
    joined["actual_match_status"] = np.where(
        joined["actual_filled"], "no_actual_row", "matched"
    )
    run_date = pd.to_datetime(joined["ForecastRunDate"]).dt.normalize()
    joined["horizon_days"] = (joined["ds"].dt.normalize() - run_date).dt.days
    denom = pd.to_numeric(joined["denom_value"], errors="coerce")
    if not (denom > 0).all():
        raise ValueError("denom_value must be positive to derive normalized values.")
    joined["best_forecast_normalized"] = joined["best_forecast"] / denom
    joined["actualDemand_normalized"] = joined["actualDemand"] / denom
    return joined


def join(forecast: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    joined = forecast.merge(
        demand,
        on=JOIN_KEYS,
        how="left",
        validate="one_to_one",
    )
    missing = joined["actualDemand"].isna()
    joined["actual_filled"] = missing
    joined["actualDemand"] = joined["actualDemand"].fillna(0.0).astype("float64")
    return add_derived_columns(joined)


def validate(forecast: pd.DataFrame, joined: pd.DataFrame, window_start: pd.Timestamp, window_end: pd.Timestamp) -> None:
    if len(joined) != len(forecast):
        raise ValueError("Joined row count differs from in-window forecast row count")
    if joined.duplicated(["unique_id", "activityDate"]).any():
        raise ValueError("Duplicate (unique_id, activityDate) rows in joined output")
    if joined["actualDemand"].isna().any():
        raise ValueError("Joined output still contains null actualDemand values")
    if joined["activityDate"].min() < window_start or joined["activityDate"].max() > window_end:
        raise ValueError("Joined output has rows outside the window")

    print(f"Forecast rows in window: {len(forecast):,}")
    print(f"Series in window:        {joined['unique_id'].nunique():,}")
    print(f"Actuals matched:         {int((~joined['actual_filled']).sum()):,}")
    print(f"Actuals filled with 0:   {int(joined['actual_filled'].sum()):,}")
    print(
        f"Date range:              {joined['activityDate'].min().date()} "
        f"to {joined['activityDate'].max().date()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=FORECAST_FILE)
    parser.add_argument("--demand", type=Path, default=DEMAND_FILE)
    parser.add_argument(
        "--window-start",
        type=pd.Timestamp,
        default=None,
        help="Defaults to the single ForecastRunDate value in the forecast data.",
    )
    parser.add_argument(
        "--window-end",
        type=pd.Timestamp,
        default=None,
        help="Defaults to the earlier of the last forecast date and the last demand date.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    forecast = load_forecast(args.forecast)
    demand = load_demand(args.demand)
    if args.window_start is None:
        run_dates = forecast["ForecastRunDate"].unique()
        if len(run_dates) != 1:
            raise ValueError(f"Expected one ForecastRunDate in forecast data, found {run_dates}")
        args.window_start = pd.Timestamp(run_dates[0])
    if args.window_end is None:
        args.window_end = min(forecast["activityDate"].max(), demand["activityDate"].max())
    if args.output is None:
        args.output = OUTPUT_DIR / f"forecast_demand_joined_{args.window_start:%Y-%m-%d}.pkl"

    forecast = filter_window(forecast, args.window_start, args.window_end)
    joined = join(forecast, demand)
    validate(forecast, joined, args.window_start, args.window_end)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_pickle(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
