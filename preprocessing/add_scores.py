"""Left-join historical-demand scores onto the forecast/demand join.

Every forecast row is kept. Series without a score row get blank score fields
and score_match_status = no_score_row. sufficient_data is true only when the
series has a 'scored' score status.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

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
NUMERIC_SCORE_COLUMNS = ["activity_score_0_to_5", "score_0_to_5", "score_cap"]
BOOLEAN_SCORE_COLUMNS = [
    "is_intermittent",
    "score_cap_applied",
    "recent_inactive_run_cap_triggered",
]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
JOINED_FILE = OUTPUT_DIR / "forecast_demand_joined_2026-10-29.pkl"
SCORES_FILE = REPO_ROOT / "scores" / "historical-demand-scores-2026-10-28.csv"
DEFAULT_OUTPUT = OUTPUT_DIR / "forecast_demand_scored_2026-10-29.pkl"
SCORE_LEAD_DAYS = 1
JOIN_KEYS = ["clientId", "c3BranchId", "clientDenomId"]


def to_boolean_value(value: object) -> object:
    if pd.isna(value) or (isinstance(value, str) and not value.strip()):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"Unexpected boolean value in scores: {value!r}")


def prepare_scores(scores: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in [*JOIN_KEYS, *SCORE_ANALYSIS_COLUMNS] if column not in scores]
    if missing:
        raise ValueError(f"Scores file is missing columns: {', '.join(missing)}")
    result = scores[[*JOIN_KEYS, *SCORE_ANALYSIS_COLUMNS]].copy()
    for column in JOIN_KEYS:
        if result[column].isna().any():
            raise ValueError(f"Scores {column} must not be blank.")
        result[column] = result[column].astype("int64")
    result["as_of_date"] = pd.to_datetime(result["as_of_date"]).dt.normalize()
    if result["as_of_date"].nunique() != 1:
        raise ValueError("Scores must have exactly one as_of_date.")
    if result.duplicated(JOIN_KEYS).any():
        raise ValueError("Scores contain duplicate (clientId, c3BranchId, clientDenomId) rows.")
    for column in NUMERIC_SCORE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise")
    for column in BOOLEAN_SCORE_COLUMNS:
        result[column] = result[column].map(to_boolean_value).astype("boolean")
    return result


def add_scores(joined: pd.DataFrame, scores: pd.DataFrame, allow_date_mismatch: bool = False) -> pd.DataFrame:
    prepared = prepare_scores(scores)
    as_of_date = prepared["as_of_date"].iloc[0]
    run_date = pd.to_datetime(joined["ForecastRunDate"]).dt.normalize().unique()
    if not allow_date_mismatch and (
        len(run_date) != 1 or run_date[0] != as_of_date + pd.Timedelta(days=SCORE_LEAD_DAYS)
    ):
        raise ValueError(
            f"as_of_date {as_of_date.date()} + {SCORE_LEAD_DAYS} day(s) does not match "
            f"ForecastRunDate {pd.Timestamp(run_date[0]).date()}"
        )

    values = prepared[JOIN_KEYS + SCORE_ANALYSIS_COLUMNS].rename(
        columns={column: f"historical_{column}" for column in SCORE_ANALYSIS_COLUMNS}
    )
    base = joined.copy()
    for column in JOIN_KEYS:
        base[column] = base[column].astype("int64")
    scored = base.merge(
        values,
        on=JOIN_KEYS,
        how="left",
        validate="many_to_one",
        indicator="_score_merge",
    )
    scored["score_match_status"] = scored["_score_merge"].eq("both").map(
        {True: "matched", False: "no_score_row"}
    )
    scored = scored.drop(columns="_score_merge")
    scored["historical_series_type"] = scored["historical_scoring_method"]
    scored["sufficient_data"] = (
        scored["historical_score_status"].eq("scored").fillna(False).astype(bool)
    )
    scored["scores_file"] = SCORES_FILE.name
    return scored


def validate(joined: pd.DataFrame, scored: pd.DataFrame) -> None:
    if len(scored) != len(joined):
        raise ValueError("Row count changed during score join")
    if scored["unique_id"].nunique() != joined["unique_id"].nunique():
        raise ValueError("Series count changed during score join")
    if scored.duplicated(["unique_id", "activityDate"]).any():
        raise ValueError("Duplicate (unique_id, activityDate) rows after score join")

    series = scored.groupby("unique_id", sort=False).agg(
        match=("score_match_status", "first"),
        method=("historical_scoring_method", "first"),
        sufficient=("sufficient_data", "first"),
        filled_days=("actual_filled", "sum"),
    )
    unmatched = series.index[series["match"].eq("no_score_row")]
    print(f"Forecast rows:              {len(scored):,}")
    print(f"Series:                     {len(series):,}")
    print(f"Series with score row:      {int(series['match'].eq('matched').sum()):,}")
    print(f"Series without score row:   {len(unmatched):,}")
    for uid in unmatched:
        print(f"  no score: {uid}")
    print("Series by scoring_method:")
    print(series["method"].fillna("no_score_row").value_counts().to_string())
    print(f"Sufficient data (scored):   {int(series['sufficient'].sum()):,}")
    print(f"Insufficient or missing:    {int((~series['sufficient']).sum()):,}")
    print("Series by zero-filled actual days (out of 31):")
    print(series["filled_days"].value_counts().sort_index().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=JOINED_FILE)
    parser.add_argument("--scores", type=Path, default=SCORES_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--allow-date-mismatch",
        action="store_true",
        help="Skip the check that scores as_of_date is one day before ForecastRunDate.",
    )
    args = parser.parse_args()

    joined = pd.read_pickle(args.joined)
    scores = pd.read_csv(args.scores, low_memory=False)
    scored = add_scores(joined, scores, allow_date_mismatch=args.allow_date_mismatch)
    validate(joined, scored)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_pickle(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
