from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from combine_forecasts_actuals import (
    ACTUAL_COLUMNS,
    attach_actuals,
    main,
    prepare_forecast,
)


def forecast_frame():
    return pd.DataFrame(
        {
            "unique_id": ["000045-026178-000616"] * 4,
            "ds": ["2026-10-06", "2026-10-07", "2026-10-08", "2026-10-09"],
            "ForecastRunDate": ["2026-10-07"] * 4,
            "best_model": ["LGBM_weekly"] * 4,
            "best_forecast": [-20.0, 0.0, 40.0, 60.0],
            "EntityTypeId": [2] * 4,
            "baseDenomId": [3] * 4,
            "denom_value": [20.0] * 4,
        }
    )


def actuals_frame():
    return pd.DataFrame(
        [
            [45, 26178, 616, "2026-10-06 07:30:00", -20.0],
            [45, 26178, 616, "2026-10-07 00:00:00", 0.0],
            [45, 26178, 616, "2026-10-08 00:00:00", None],
            [46, 26178, 616, "2026-10-09 00:00:00", 700.0],
        ],
        columns=ACTUAL_COLUMNS,
    )


def score_frame():
    return pd.DataFrame(
        {
            "clientId": [45, 46],
            "c3BranchId": [26178, 26178],
            "clientDenomId": [616, 616],
            "baseDenomId": [3, 3],
            "as_of_date": ["2026-10-06", "2026-10-06"],
            "activity_score_0_to_5": [4.8, 2.0],
            "score_0_to_5": [2.5, 2.0],
            "scoring_method": ["regular", "intermittent"],
            "score_status": ["scored", "scored"],
            "status": [np.nan, "intermittent"],
            "is_intermittent": [np.nan, True],
            "score_cap": [2.5, 5.0],
            "score_cap_applied": [True, False],
            "recent_inactive_run_cap_triggered": [True, False],
            "reason": ["Inactive demand gap", "Intermittent demand"],
            "evidence": ["Recent gap exceeded threshold", "Irregular gaps"],
        }
    )


class JoinTest(unittest.TestCase):
    def test_calendar_day_full_series_key_and_missing_status(self):
        forecast = prepare_forecast(forecast_frame())
        joined = attach_actuals(forecast, actuals_frame(), chunk_size=2)
        self.assertEqual(len(forecast), len(joined))
        self.assertEqual(forecast["unique_id"].tolist(), joined["unique_id"].tolist())
        self.assertEqual([-1, 0, 1, 2], joined["horizon_days"].tolist())
        self.assertEqual([-20.0, 0.0], joined["actualDemand"].dropna().tolist())
        self.assertEqual(
            ["matched", "matched", "invalid_actual", "no_actual_row"],
            joined["actual_match_status"].tolist(),
        )

    def test_entity_and_base_denom_ids_are_not_required_or_join_keys(self):
        forecast = prepare_forecast(forecast_frame().iloc[[0]])
        actuals = actuals_frame().iloc[[0]].copy()
        actuals["EntityTypeId"] = 999
        actuals["baseDenomId"] = 999

        joined = attach_actuals(forecast, actuals)

        self.assertEqual(-20.0, joined.loc[0, "actualDemand"])
        self.assertEqual("matched", joined.loc[0, "actual_match_status"])

    def test_duplicate_requested_actuals_fail_in_same_or_different_chunk(self):
        actuals = actuals_frame()
        duplicate = pd.concat([actuals.iloc[[0]], actuals.iloc[[0]]], ignore_index=True)
        duplicate.loc[1, "activityDate"] = "2026-10-06 09:00:00"
        for chunk_size in (1, 2):
            with self.subTest(chunk_size=chunk_size), self.assertRaisesRegex(ValueError, "duplicate rows"):
                attach_actuals(prepare_forecast(forecast_frame()), duplicate, chunk_size=chunk_size)

    def test_ambiguous_forecast_keys_fail(self):
        frame = forecast_frame()
        duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, r"duplicate \(unique_id, target day\)"):
            prepare_forecast(duplicate)
        duplicate.loc[4, "unique_id"] = "45-26178-616"
        with self.assertRaisesRegex(ValueError, "same PROD series"):
            attach_actuals(prepare_forecast(duplicate), actuals_frame())

    def test_malformed_forecast_unique_id_fails(self):
        frame = forecast_frame()
        frame.loc[0, "unique_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unique_id must have the form"):
            prepare_forecast(frame)

    def test_cli_writes_compressed_csv_using_newest_all_demand(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            forecast_path = folder / "forecast.csv"
            forecast_frame().to_csv(forecast_path, index=False)
            actuals_name = "all-demand-00000000-0000-0000-0000-000000000000-2026-11-29.csv"
            actuals_frame().to_csv(folder / actuals_name, index=False)
            output = folder / "reports" / "joined.csv.gz"
            args = ["combine_forecasts_actuals.py", "--forecast-file", str(forecast_path),
                    "--actuals-folder", str(folder), "--out", str(output)]
            with patch("sys.argv", args):
                main()
            joined = pd.read_csv(output)
        self.assertEqual(["forecast.csv"], joined["forecast_file"].unique().tolist())
        self.assertEqual([actuals_name], joined["actuals_file"].unique().tolist())
        self.assertEqual(4, len(joined))

    def test_cli_attaches_optional_score_features_to_every_forecast_row(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            forecast_path = folder / "forecast.csv"
            actuals_path = (
                folder
                / "all-demand-00000000-0000-0000-0000-000000000000-2026-11-29.csv"
            )
            scores_path = folder / "scores.csv"
            output = folder / "joined.csv.gz"
            forecast_frame().to_csv(forecast_path, index=False)
            actuals_frame().to_csv(actuals_path, index=False)
            score_frame().to_csv(scores_path, index=False)
            args = [
                "combine_forecasts_actuals.py",
                "--forecast-file",
                str(forecast_path),
                "--actuals-file",
                str(actuals_path),
                "--scores-file",
                str(scores_path),
                "--out",
                str(output),
            ]
            with patch("sys.argv", args):
                main()

            joined = pd.read_csv(output)

        self.assertEqual(["matched"], joined["score_match_status"].unique().tolist())
        self.assertEqual([2.5], joined["historical_score_0_to_5"].unique().tolist())
        self.assertEqual(["regular"], joined["historical_series_type"].unique().tolist())
        self.assertEqual(["applied"], joined["historical_score_cap_state"].unique().tolist())
        self.assertEqual(["scores.csv"], joined["scores_file"].unique().tolist())

    def test_score_date_mismatch_fails_before_writing_output(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            forecast_path = folder / "forecast.csv"
            actuals_path = folder / "actuals.csv"
            scores_path = folder / "scores.csv"
            output = folder / "joined.csv.gz"
            forecast_frame().to_csv(forecast_path, index=False)
            actuals_frame().to_csv(actuals_path, index=False)
            scores = score_frame()
            scores["as_of_date"] = "2026-10-05"
            scores.to_csv(scores_path, index=False)
            args = [
                "combine_forecasts_actuals.py",
                "--forecast-file",
                str(forecast_path),
                "--actuals-file",
                str(actuals_path),
                "--scores-file",
                str(scores_path),
                "--out",
                str(output),
            ]

            with patch("sys.argv", args), self.assertRaises(SystemExit):
                main()

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
