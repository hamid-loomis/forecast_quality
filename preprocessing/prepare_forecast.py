"""Preprocess the October 2026 r2 forecast archive into a single pickled dataset.

The input is a ZIP archive whose single member is a pickled pandas DataFrame.
Forecasts are truncated at the cutoff, and only series that reach the cutoff are kept.
"""
import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

DEFAULT_INPUT = Path(
    r"C:\Users\hmohammadi\projects\forecast_quality\october 2026 r2 forecasts"
    r"\all-models-with-selection-constrained-ea2f0427-e585-4d2d-9c00-2531ac7197d9-2026-10-29.csv"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def load_archive(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        if len(members) != 1:
            raise ValueError(f"Expected one member in {path}, found {members}")
        return pd.read_pickle(io.BytesIO(zf.read(members[0])))


def preprocess(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    truncated = df[df["ds"] <= cutoff]
    last_ds = truncated.groupby("unique_id")["ds"].max()
    kept_ids = last_ds.index[last_ds == cutoff]
    return truncated[truncated["unique_id"].isin(kept_ids)].reset_index(drop=True)


def validate(raw: pd.DataFrame, out: pd.DataFrame, run_date: pd.Timestamp, cutoff: pd.Timestamp) -> None:
    if out.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Duplicate (unique_id, ds) rows in output")
    per_series = out.groupby("unique_id")["ds"].agg(["max", "size"])
    if not (per_series["max"] == cutoff).all():
        raise ValueError("Some output series do not end at the cutoff")

    future_days = out[out["ds"] >= run_date].groupby("unique_id").size()
    print(f"Input rows:        {len(raw):,}")
    print(f"Input series:      {raw['unique_id'].nunique():,}")
    print(f"Output rows:       {len(out):,}")
    print(f"Output series:     {out['unique_id'].nunique():,}")
    print(f"Excluded series:   {raw['unique_id'].nunique() - out['unique_id'].nunique():,}")
    print("Output series by forecast days from run date:")
    print(future_days.value_counts().sort_index().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--run-date",
        type=pd.Timestamp,
        default=None,
        help="Defaults to the single ForecastRunDate value in the data.",
    )
    parser.add_argument(
        "--cutoff",
        type=pd.Timestamp,
        default=None,
        help="Defaults to the most common last ds across series.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    raw = load_archive(args.input)
    if args.run_date is None:
        run_dates = raw["ForecastRunDate"].unique()
        if len(run_dates) != 1:
            raise ValueError(f"Expected one ForecastRunDate in data, found {run_dates}")
        args.run_date = pd.Timestamp(run_dates[0])
    if args.cutoff is None:
        last_ds = raw.groupby("unique_id")["ds"].max()
        args.cutoff = last_ds.value_counts().idxmax()
    if args.output is None:
        args.output = OUTPUT_DIR / f"forecasts_preprocessed_{args.run_date:%Y-%m-%d}.pkl"

    out = preprocess(raw, args.cutoff)
    validate(raw, out, args.run_date, args.cutoff)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
