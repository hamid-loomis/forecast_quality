"""Pair one forecast export with PROD demand by series and target calendar day."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_integer_dtype

from forecast_reader import latest_forecast, read_export
from join_scores_forecast_accuracy import SCORE_ANALYSIS_COLUMNS, attach_score_features


ID_PARTS = ["clientId", "c3BranchId", "clientDenomId"]
EXTRA_IDS = ["EntityTypeId", "baseDenomId"]
FORECAST_COLUMNS = [
    "unique_id", "ds", "ForecastRunDate", "best_model", "best_forecast", *EXTRA_IDS, "denom_value",
]
ACTUAL_COLUMNS = [*ID_PARTS, "activityDate", "actualDemand"]
CHUNK_SIZE = 2_000_000


def require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def calendar_days(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values)
    if (
        not is_datetime64_any_dtype(parsed.dtype)
        or parsed.dt.tz is not None
        or parsed.isna().any()
    ):
        raise ValueError(f"{values.name} must contain non-null dates without time zones.")
    return parsed.dt.normalize()


def prepare_forecast(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, FORECAST_COLUMNS, "Forecast")
    if frame.empty:
        raise ValueError("Forecast contains no rows.")
    result = frame[FORECAST_COLUMNS].reset_index(drop=True).copy()
    result["ds"] = calendar_days(result["ds"])
    result["ForecastRunDate"] = calendar_days(result["ForecastRunDate"])
    if result["ForecastRunDate"].nunique() != 1:
        raise ValueError("Forecast must have exactly one ForecastRunDate.")

    series_ids = pd.Series(result["unique_id"].unique(), dtype="string")
    if not series_ids.str.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", na=False).all():
        raise ValueError("Forecast unique_id must have the form clientId-c3BranchId-clientDenomId.")
    parts = series_ids.str.split("-", expand=True).astype("int64")
    parts.index = series_ids
    for i, column in enumerate(ID_PARTS):
        result[column] = result["unique_id"].map(parts[i])
    for column in EXTRA_IDS:
        if not is_integer_dtype(result[column]) or result[column].isna().any():
            raise ValueError(f"Forecast {column} must contain non-null integer IDs.")
    if result.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Forecast contains duplicate (unique_id, target day) rows.")
    result["horizon_days"] = (result["ds"] - result["ForecastRunDate"]).dt.days
    return result


def attach_actuals(
    forecast: pd.DataFrame, actuals: pd.DataFrame, *, chunk_size: int = CHUNK_SIZE
) -> pd.DataFrame:
    """Left join a prepared forecast to actuals; scan large demand files in slices."""
    require_columns(actuals, ACTUAL_COLUMNS, "Actuals")
    for column in ID_PARTS:
        if not is_integer_dtype(actuals[column]):
            raise ValueError(f"Actuals {column} must contain integer IDs.")

    key_columns = [*ID_PARTS, "ds"]
    lookup = pd.MultiIndex.from_frame(forecast[key_columns])
    if not lookup.is_unique:
        raise ValueError("Multiple forecast rows map to the same PROD series and target day.")
    target_days = forecast["ds"].unique()
    found = np.zeros(len(forecast), dtype=bool)
    demand = np.full(len(forecast), np.nan)

    for start in range(0, len(actuals), chunk_size):
        chunk = actuals.iloc[start : start + chunk_size]
        days = calendar_days(chunk["activityDate"])
        relevant = days.isin(target_days)
        candidates = chunk.loc[relevant, ID_PARTS].assign(ds=days[relevant])
        positions = lookup.get_indexer(pd.MultiIndex.from_frame(candidates))
        matches = positions >= 0
        slots = positions[matches]
        if pd.Index(slots).has_duplicates or found[slots].any():
            raise ValueError("Actuals contain duplicate rows for a requested PROD series and target day.")
        values = pd.to_numeric(chunk.loc[relevant, "actualDemand"].iloc[matches], errors="coerce")
        demand[slots] = values.to_numpy(dtype=float, na_value=np.nan)
        found[slots] = True

    finite = np.isfinite(demand)
    demand[~finite] = np.nan
    status = np.where(finite, "matched", np.where(found, "invalid_actual", "no_actual_row"))
    return forecast.assign(actualDemand=demand, actual_match_status=status)


def write_output(combined: pd.DataFrame, path: Path) -> None:
    compression = (
        {"method": "gzip", "compresslevel": 1} if path.name.lower().endswith(".csv.gz") else None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        combined.to_csv(temporary, index=False, compression=compression)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-file", type=Path, required=True, help="One forecast export.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--actuals-file", type=Path, help="Use this exact PROD demand export.")
    source.add_argument("--actuals-folder", type=Path, help="Find the newest all-demand export here (default: PROD-data).")
    parser.add_argument("--out", type=Path, required=True, help="Output .csv or .csv.gz path.")
    parser.add_argument("--trust-pickle", action="store_true", help="Allow reading trusted pandas pickles.")
    parser.add_argument(
        "--scores-file",
        type=Path,
        help="Optional historical-demand score snapshot to attach by series.",
    )
    parser.add_argument(
        "--score-lead-days",
        type=int,
        default=1,
        help="Days after score as_of_date for the forecast run (default: 1).",
    )
    args = parser.parse_args()
    if not args.out.name.lower().endswith((".csv", ".csv.gz")):
        parser.error("--out must end in .csv or .csv.gz.")

    try:
        actuals_path = args.actuals_file or latest_forecast(
            args.actuals_folder or Path("PROD-data"), prefix="all-demand"
        )
        input_paths = {args.forecast_file.resolve(), actuals_path.resolve()}
        if args.scores_file is not None:
            input_paths.add(args.scores_file.resolve())
        if args.out.resolve() in input_paths:
            raise ValueError("--out must not overwrite an input export.")
        forecast = prepare_forecast(read_export(args.forecast_file, trust_pickle=args.trust_pickle))
        joined = attach_actuals(forecast, read_export(actuals_path, trust_pickle=args.trust_pickle))
        provenance = {
            "forecast_file": args.forecast_file.name,
            "actuals_file": actuals_path.name,
        }
        if args.scores_file is not None:
            scores = pd.read_csv(args.scores_file, low_memory=False)
            joined = attach_score_features(
                joined,
                scores,
                score_lead_days=args.score_lead_days,
                score_columns=SCORE_ANALYSIS_COLUMNS,
            )
            provenance["scores_file"] = args.scores_file.name
        joined = joined.assign(**provenance)
        write_output(joined, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not combine forecast and actuals: {exc}\n")

    print(f"Wrote {len(joined):,} forecast rows to {args.out} using {actuals_path.name}")
    counts = joined["actual_match_status"].value_counts()
    for status in ("matched", "no_actual_row", "invalid_actual"):
        print(f"  {status}: {counts.get(status, 0):,}")
    if args.scores_file is not None:
        score_counts = joined["score_match_status"].value_counts()
        for status in ("matched", "no_score_row"):
            print(f"  score {status}: {score_counts.get(status, 0):,}")


if __name__ == "__main__":
    main()
