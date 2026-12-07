"""Preprocess the all-demand export into a zero-filled daily dataset.

Null actualDemand values are set to 0. Each series is extended with zero-demand
rows for every calendar day from its first activityDate to the end date.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from forecast_reader import read_export  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "PROD-data" / "all-demand-686f6723-189d-4620-8e4c-d222d5194d8b-2026-11-29.pkl"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SERIES_KEYS = ["clientId", "c3BranchId", "clientDenomId"]
ATTRIBUTE_KEYS = ["EntityTypeId", "baseDenomId"]
COLUMNS = [
    "clientId",
    "c3BranchId",
    "EntityTypeId",
    "clientDenomId",
    "baseDenomId",
    "activityDate",
    "actualDemand",
]


def check_series_key(df: pd.DataFrame, end_date: pd.Timestamp) -> None:
    attribute_counts = df.groupby(SERIES_KEYS, sort=False)[ATTRIBUTE_KEYS].nunique()
    if (attribute_counts > 1).any().any():
        raise ValueError(
            "Series keys map to more than one EntityTypeId or baseDenomId; "
            "the series key needs review."
        )
    if df["activityDate"].max() > end_date:
        raise ValueError(f"Input has activityDate values after {end_date.date()}")


def collapse_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Merge duplicate (series, activityDate) rows that differ only by a null actualDemand."""
    key = SERIES_KEYS + ["activityDate"]
    dup_mask = df.duplicated(key, keep=False)
    if not dup_mask.any():
        return df, 0
    dups = df[dup_mask]
    conflicts = dups.groupby(key, sort=False)["actualDemand"].nunique(dropna=True)
    if (conflicts > 1).any():
        raise ValueError("Duplicate (series, activityDate) rows with conflicting actualDemand values")
    kept = dups.sort_values("actualDemand", na_position="last").drop_duplicates(key, keep="first")
    removed = int(dup_mask.sum() - len(kept))
    return pd.concat([df[~dup_mask], kept], ignore_index=True), removed


def build_series_calendar(df: pd.DataFrame, end_date: pd.Timestamp) -> pd.DataFrame:
    meta = df.groupby(SERIES_KEYS, sort=False, as_index=False).agg(
        EntityTypeId=("EntityTypeId", "first"),
        baseDenomId=("baseDenomId", "first"),
        start=("activityDate", "min"),
    )
    lengths = (end_date - meta["start"]).dt.days.to_numpy() + 1
    series_idx = np.repeat(np.arange(len(meta)), lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    starts = meta["start"].to_numpy()[series_idx]
    calendar = meta.iloc[series_idx].drop(columns="start").reset_index(drop=True)
    calendar["activityDate"] = starts + pd.to_timedelta(offsets, unit="D")
    return calendar


def preprocess(df: pd.DataFrame, end_date: pd.Timestamp) -> tuple[pd.DataFrame, int, int]:
    check_series_key(df, end_date)
    df, duplicates_removed = collapse_duplicates(df)
    null_count = int(df["actualDemand"].isna().sum())
    df = df.assign(actualDemand=df["actualDemand"].fillna(0.0))

    calendar = build_series_calendar(df, end_date)
    out = calendar.merge(
        df[SERIES_KEYS + ["activityDate", "actualDemand"]],
        on=SERIES_KEYS + ["activityDate"],
        how="left",
        validate="one_to_one",
    )
    out["actualDemand"] = out["actualDemand"].fillna(0.0).astype("float64")
    out = out[COLUMNS]
    for column in ["clientId", "c3BranchId", "EntityTypeId", "clientDenomId", "baseDenomId"]:
        out[column] = out[column].astype(df[column].dtype)
    return out, null_count, duplicates_removed


def validate(raw: pd.DataFrame, out: pd.DataFrame, duplicates_removed: int, end_date: pd.Timestamp) -> None:
    if out["actualDemand"].isna().any():
        raise ValueError("Output still contains null actualDemand values")
    if out.duplicated(SERIES_KEYS + ["activityDate"]).any():
        raise ValueError("Duplicate (series, activityDate) rows in output")
    per_series_end = out.groupby(SERIES_KEYS, sort=False)["activityDate"].max()
    if not (per_series_end == end_date).all():
        raise ValueError("Some output series do not end at the end date")
    per_series_days = out.groupby(SERIES_KEYS, sort=False)["activityDate"].agg(["min", "size"])
    span_days = (per_series_end - per_series_days["min"]).dt.days + 1
    if not (span_days == per_series_days["size"]).all():
        raise ValueError("Output series have gaps in activityDate")

    print(f"Input rows:        {len(raw):,}")
    print(f"Input series:      {raw.groupby(SERIES_KEYS).ngroups:,}")
    print(f"Output rows:       {len(out):,}")
    print(f"Output series:     {out.groupby(SERIES_KEYS).ngroups:,}")
    print(f"Rows added:        {len(out) - (len(raw) - duplicates_removed):,}")
    print(f"Output date range: {out['activityDate'].min().date()} to {out['activityDate'].max().date()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--end-date",
        type=pd.Timestamp,
        default=None,
        help="Defaults to the latest activityDate in the data.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    raw = read_export(args.input, trust_pickle=True)
    if args.end_date is None:
        args.end_date = raw["activityDate"].max()
    if args.output is None:
        args.output = OUTPUT_DIR / f"demand_preprocessed_{args.end_date:%Y-%m-%d}.pkl"

    out, null_count, duplicates_removed = preprocess(raw, args.end_date)
    validate(raw, out, duplicates_removed, args.end_date)
    print(f"Duplicate rows merged: {duplicates_removed:,}")
    print(f"Null actualDemand set to 0: {null_count:,}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
