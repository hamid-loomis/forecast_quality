"""Join historical-demand scores to one per-series forecast-accuracy summary."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


ID_COLUMNS = ["clientId", "c3BranchId", "clientDenomId", "baseDenomId"]
SCORE_GROUPING_COLUMNS = [
    "scoring_method",
    "score_status",
    "status",
    "is_intermittent",
    "score_cap",
    "score_cap_applied",
    "recent_inactive_run_cap_triggered",
    "reason",
    "evidence",
]
SCORE_ANALYSIS_COLUMNS = [
    "as_of_date",
    "activity_score_0_to_5",
    "score_0_to_5",
    "scoring_method",
    "score_status",
    "status",
    "is_intermittent",
    "score_cap",
    "score_cap_applied",
    "recent_inactive_run_cap_triggered",
]
SCORE_REQUIRED_COLUMNS = [
    *ID_COLUMNS,
    "as_of_date",
    "score_0_to_5",
    *SCORE_GROUPING_COLUMNS,
]
ACCURACY_REQUIRED_COLUMNS = [
    "unique_id",
    "ForecastRunDate",
    "baseDenomId",
    "nrmse_rms",
]


def require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def calendar_days(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if (
        not is_datetime64_any_dtype(parsed.dtype)
        or parsed.dt.tz is not None
        or parsed.isna().any()
    ):
        raise ValueError(f"{values.name} must contain non-null dates without time zones.")
    return parsed.dt.normalize()


def integer_ids(values: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(values, errors="coerce")
    finite = np.isfinite(parsed.to_numpy(dtype=float))
    integral = np.equal(parsed, np.floor(parsed)).to_numpy()
    if parsed.isna().any() or not finite.all() or not integral.all():
        raise ValueError(f"{values.name} must contain non-null integer IDs.")
    if (parsed < 0).any():
        raise ValueError(f"{values.name} must contain non-negative integer IDs.")
    return parsed.astype("int64")


def boolean_values(values: pd.Series) -> pd.Series:
    parsed: list[object] = []
    for value in values:
        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            parsed.append(pd.NA)
        elif isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
        elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            parsed.append(bool(value))
        elif isinstance(value, str) and value.strip().lower() in {
            "true",
            "false",
            "1",
            "0",
        }:
            parsed.append(value.strip().lower() in {"true", "1"})
        else:
            raise ValueError(
                f"{values.name} must contain only true/false, 1/0, or blank values."
            )
    return pd.Series(pd.array(parsed, dtype="boolean"), index=values.index, name=values.name)


def prepare_scores(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, SCORE_REQUIRED_COLUMNS, "Scores")
    if frame.empty:
        raise ValueError("Scores contains no rows.")
    result = frame.copy()
    for column in ID_COLUMNS:
        result[column] = integer_ids(result[column])
    result["as_of_date"] = calendar_days(result["as_of_date"])
    if result["as_of_date"].nunique() != 1:
        raise ValueError("Scores must have exactly one as_of_date.")
    if result.duplicated(ID_COLUMNS).any():
        raise ValueError(
            "Scores contain duplicate (clientId, c3BranchId, clientDenomId, baseDenomId) rows."
        )

    score = pd.to_numeric(result["score_0_to_5"], errors="coerce")
    invalid = result["score_0_to_5"].notna() & score.isna()
    if invalid.any() or np.isinf(score.to_numpy(dtype=float)).any():
        raise ValueError("score_0_to_5 must contain only blank or finite numeric values.")
    result["score_0_to_5"] = score
    score_cap = pd.to_numeric(result["score_cap"], errors="coerce")
    invalid_cap = result["score_cap"].notna() & score_cap.isna()
    if invalid_cap.any() or np.isinf(score_cap.to_numpy(dtype=float)).any():
        raise ValueError("score_cap must contain only blank or finite numeric values.")
    result["score_cap"] = score_cap
    for column in (
        "is_intermittent",
        "score_cap_applied",
        "recent_inactive_run_cap_triggered",
    ):
        result[column] = boolean_values(result[column])
    return result


def attach_score_features(
    frame: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    score_lead_days: int = 1,
    score_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Left join series-level score features to forecast rows."""
    require_columns(frame, [*ID_COLUMNS, "ForecastRunDate"], "Forecast data")
    if frame.empty:
        raise ValueError("Forecast data contains no rows.")
    if score_lead_days < 0:
        raise ValueError("score_lead_days must be zero or greater.")

    prepared_scores = prepare_scores(scores)
    run_dates = calendar_days(frame["ForecastRunDate"])
    if run_dates.nunique() != 1:
        raise ValueError("Forecast data must have exactly one ForecastRunDate.")
    as_of_date = prepared_scores["as_of_date"].iloc[0]
    expected_run_date = as_of_date + pd.Timedelta(days=score_lead_days)
    forecast_run_date = run_dates.iloc[0]
    if forecast_run_date != expected_run_date:
        raise ValueError(
            "Score date and forecast run date do not align: "
            f"as_of_date {as_of_date.date()} + {score_lead_days} day(s) is "
            f"{expected_run_date.date()}, but ForecastRunDate is {forecast_run_date.date()}."
        )

    if score_columns is None:
        selected_columns = [
            column for column in prepared_scores.columns if column not in ID_COLUMNS
        ]
    else:
        require_columns(prepared_scores, score_columns, "Scores")
        selected_columns = score_columns
    score_values = prepared_scores[[*ID_COLUMNS, *selected_columns]].rename(
        columns={column: f"historical_{column}" for column in selected_columns}
    )
    output_columns = [
        *(f"historical_{column}" for column in selected_columns),
        "historical_series_type",
        "historical_score_cap_state",
        "score_match_status",
        "scores_file",
    ]
    base = frame.drop(columns=[column for column in output_columns if column in frame])
    joined = base.merge(
        score_values,
        on=ID_COLUMNS,
        how="left",
        validate="many_to_one",
        indicator="_score_merge",
    )
    joined["score_match_status"] = np.where(
        joined["_score_merge"].eq("both"), "matched", "no_score_row"
    )
    matched = joined["score_match_status"].eq("matched")
    cap_applied = joined["historical_score_cap_applied"].fillna(False).astype(bool)
    cap_condition = (
        joined["historical_recent_inactive_run_cap_triggered"]
        .fillna(False)
        .astype(bool)
    )
    joined["historical_series_type"] = joined["historical_scoring_method"]
    joined["historical_score_cap_state"] = np.select(
        [~matched, cap_applied, cap_condition],
        ["no_score_row", "applied", "condition_only"],
        default="none",
    )
    return joined.drop(columns="_score_merge")


def prepare_accuracy(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, ACCURACY_REQUIRED_COLUMNS, "Forecast accuracy")
    if frame.empty:
        raise ValueError("Forecast accuracy contains no rows.")
    result = frame.copy()
    unique_ids = result["unique_id"].astype("string")
    if unique_ids.isna().any() or not unique_ids.str.fullmatch(
        r"[0-9]+-[0-9]+-[0-9]+", na=False
    ).all():
        raise ValueError(
            "Forecast accuracy unique_id must have the form clientId-c3BranchId-clientDenomId."
        )
    parts = unique_ids.str.split("-", expand=True).astype("int64")
    for index, column in enumerate(ID_COLUMNS[:3]):
        result[column] = parts[index]
    result["baseDenomId"] = integer_ids(result["baseDenomId"])
    result["ForecastRunDate"] = calendar_days(result["ForecastRunDate"])
    if result["ForecastRunDate"].nunique() != 1:
        raise ValueError("Forecast accuracy must have exactly one ForecastRunDate.")
    if result.duplicated(ID_COLUMNS).any():
        raise ValueError(
            "Forecast accuracy contains duplicate series for one forecast run and baseDenomId."
        )

    errors = pd.to_numeric(result["nrmse_rms"], errors="coerce")
    invalid = result["nrmse_rms"].notna() & errors.isna()
    if invalid.any() or np.isinf(errors.to_numpy(dtype=float)).any():
        raise ValueError("nrmse_rms must contain only blank or finite numeric values.")
    result["nrmse_rms"] = errors
    return result


def join_scores_to_accuracy(
    scores: pd.DataFrame,
    accuracy: pd.DataFrame,
    *,
    score_lead_days: int = 1,
) -> pd.DataFrame:
    prepared_accuracy = prepare_accuracy(accuracy)
    return attach_score_features(
        prepared_accuracy,
        scores,
        score_lead_days=score_lead_days,
    )


def write_output(joined: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        joined.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-file",
        type=Path,
        required=True,
        help="Historical-demand scores CSV with one row per series.",
    )
    parser.add_argument(
        "--accuracy-file",
        type=Path,
        required=True,
        help="forecast_accuracy_by_series.csv from evaluate_forecast_accuracy.py.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output joined CSV.")
    parser.add_argument(
        "--score-lead-days",
        type=int,
        default=1,
        help="Number of days after as_of_date when the forecast run occurs (default: 1).",
    )
    args = parser.parse_args()
    if not args.out.name.lower().endswith(".csv"):
        parser.error("--out must end in .csv.")

    try:
        if args.out.resolve() in {args.scores_file.resolve(), args.accuracy_file.resolve()}:
            raise ValueError("--out must not overwrite an input file.")
        scores = pd.read_csv(args.scores_file, low_memory=False)
        accuracy = pd.read_csv(args.accuracy_file)
        joined = join_scores_to_accuracy(
            scores, accuracy, score_lead_days=args.score_lead_days
        )
        joined = joined.assign(scores_file=args.scores_file.name)
        write_output(joined, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not join scores and forecast accuracy: {exc}\n")

    matched = int(joined["score_match_status"].eq("matched").sum())
    finite_score = pd.to_numeric(
        joined["historical_score_0_to_5"], errors="coerce"
    )
    comparable = int((finite_score.notna() & joined["nrmse_rms"].notna()).sum())
    print(f"Wrote {len(joined):,} forecast-series rows to {args.out}")
    print(f"  matched score rows: {matched:,}")
    print(f"  no score row: {len(joined) - matched:,}")
    print(f"  comparable score/NRMSE_RMS pairs: {comparable:,}")


if __name__ == "__main__":
    main()
