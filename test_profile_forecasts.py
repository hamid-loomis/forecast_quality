from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from profile_forecasts import filename_date, main, profile_folder, run_checks, summarize_series


def frame(**overrides):
    data = {
        "unique_id": ["s1", "s1", "s2", "s2"],
        "ds": ["2026-10-27", "2026-10-28", "2026-10-27", "2026-10-28"],
        "LGBM_x": [1.0, -2.0, 3.0, 0.0],
        "RF_x": [5.0, 5.0, 5.0, 5.0],
        "best_model": ["LGBM_x", "RF_x", "LGBM_x", "RF_x"],
        "best_forecast": [1.0, 5.0, 3.0, 5.0],
        "ForecastRunDate": ["2026-10-27"] * 4,
        "iso_week": [44, 44, 44, 44],
        "month": [10, 10, 10, 10],
        "denom_value": [20.0, 20.0, 20.0, 20.0],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class RunChecksTest(unittest.TestCase):
    models = ["LGBM_x", "RF_x"]

    def checks(self, df, file_day=date(2026, 10, 27)):
        return run_checks(df, self.models, file_day)

    def test_clean_frame_passes_every_check(self):
        checks = self.checks(frame())
        self.assertTrue(all(value is True for value in checks.values()), checks)

    def test_duplicate_key_fails_unique_keys(self):
        df = pd.concat([frame(), frame().iloc[[0]]], ignore_index=True)
        self.assertFalse(self.checks(df)["unique_keys"])

    def test_wrong_best_forecast_fails_match(self):
        df = frame(best_forecast=[1.0, 5.0, 3.0, 9.0])
        self.assertFalse(self.checks(df)["best_forecast_matches_model"])

    def test_unknown_best_model_fails_known_and_match(self):
        df = frame(best_model=["LGBM_x", "XGB_y", "LGBM_x", "RF_x"])
        checks = self.checks(df)
        self.assertFalse(checks["best_model_known"])
        self.assertFalse(checks["best_forecast_matches_model"])

    def test_filename_date_mismatch_and_not_applicable(self):
        self.assertFalse(self.checks(frame(), file_day=date(2026, 10, 26))["run_date_matches_filename"])
        self.assertIsNone(self.checks(frame(), file_day=None)["run_date_matches_filename"])

    def test_calendar_mismatch_and_non_positive_denom(self):
        df = frame(iso_week=[1, 1, 1, 1], denom_value=[0.0, 20.0, 20.0, 20.0])
        checks = self.checks(df)
        self.assertFalse(checks["calendar_consistent"])
        self.assertFalse(checks["denom_value_positive"])

    def test_null_fails_no_nulls(self):
        df = frame()
        df.loc[0, "RF_x"] = None
        self.assertFalse(self.checks(df)["no_nulls"])

    def test_invalid_selected_values_fail_finite_and_match(self):
        for value in ("bad", float("inf"), float("-inf"), None):
            with self.subTest(value=value):
                checks = self.checks(frame(best_forecast=[value, 5.0, 3.0, 0.0]))
                self.assertFalse(checks["best_forecast_finite"])
                self.assertFalse(checks["best_forecast_matches_model"])


class SeriesFlagsTest(unittest.TestCase):
    def flags(self, df, schedule=None):
        summary = {
            "run_date": "2026-10-27",
            "check_single_run_date": True,
            "check_run_date_matches_filename": True,
        }
        return summarize_series(Path("good-2026-10-27.csv"), df, summary, schedule)

    def test_flags_selected_values_using_earliest_example_and_distinct_dates(self):
        df = frame(best_forecast=[-2.0, -3.0, 0.0, 0.0])
        df = pd.concat([df.iloc[::-1], df.iloc[[0]]])
        flags = self.flags(df).set_index("unique_id")
        self.assertEqual({"s1": "negative_forecast", "s2": "all_zero_forecast"}, flags["flag"].to_dict())
        self.assertEqual({"s1": 2, "s2": 2}, flags["affected_periods"].to_dict())
        self.assertEqual(pd.Timestamp("2026-10-27"), flags.loc["s1", "example_date"])
        self.assertEqual(-2.0, flags.loc["s1", "example_value"])

    def test_invalid_values_are_not_zero_or_negative(self):
        flags = self.flags(frame(best_forecast=[0.0, float("-inf"), 0.0, "bad"]))
        self.assertEqual(["invalid_forecast", "invalid_forecast"], flags["flag"].tolist())
        self.assertEqual([1, 1], flags["affected_periods"].tolist())

    def test_missing_periods_use_configured_grid_and_each_series_start(self):
        df = frame(ds=["2026-10-27", "2026-10-31", "2026-10-28", "2026-10-29"])
        flags = self.flags(df, (2, 3)).set_index("unique_id")
        self.assertEqual({"s1": "missing_periods", "s2": "missing_periods"}, flags["flag"].to_dict())
        self.assertEqual({"s1": 1, "s2": 2}, flags["affected_periods"].to_dict())
        self.assertEqual(pd.Timestamp("2026-10-29"), flags.loc["s1", "example_date"])
        self.assertEqual(pd.Timestamp("2026-10-30"), flags.loc["s2", "example_date"])
        self.assertTrue(flags["example_value"].isna().all())
        self.assertTrue(self.flags(df).empty)

    def test_ends_before_run_date_uses_latest_example(self):
        df = frame(ds=["2026-10-25", "2026-10-26", "2026-10-26", "2026-10-27"])
        flags = self.flags(df)
        self.assertEqual(["ends_before_run_date"], flags["flag"].tolist())
        self.assertEqual(["s1"], flags["unique_id"].tolist())
        self.assertEqual(pd.Timestamp("2026-10-26"), flags.iloc[0]["example_date"])


class ProfileFolderTest(unittest.TestCase):
    def test_profiles_each_file_and_records_errors(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            frame().to_csv(folder / "good-2026-10-27.csv", index=False)
            frame().drop(columns=["denom_value"]).to_csv(folder / "bad.csv", index=False)
            summaries, models = profile_folder(folder, trust_pickle=False)
        by_file = summaries.set_index("file")
        self.assertEqual(0, by_file.loc["good-2026-10-27.csv", "checks_failed"])
        self.assertEqual(4, by_file.loc["good-2026-10-27.csv", "rows"])
        self.assertIn("denom_value", by_file.loc["bad.csv", "error"])
        self.assertEqual({"LGBM_x", "RF_x"}, set(models.model))
        self.assertEqual({"good-2026-10-27.csv"}, set(models.file))

    def test_single_file_cli_writes_series_report_without_reading_neighbors(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "good-2026-10-27.csv"
            frame(best_model=["LGBM_x", "LGBM_x", "LGBM_x", "RF_x"],
                  best_forecast=[1.0, -2.0, 3.0, 5.0]).to_csv(path, index=False)
            (folder / "bad.csv").touch()
            out = folder / "reports"
            args = ["profile_forecasts.py", "--file", str(path), "--out", str(out),
                    "--step-days", "1", "--expected-periods", "2"]
            with patch("sys.argv", args):
                main()
            summary = pd.read_csv(out / "file_summary.csv")
            model_stats = pd.read_csv(out / "model_stats.csv")
            flags = pd.read_csv(out / "series_flags.csv")
        self.assertEqual([path.name], summary["file"].tolist())
        self.assertEqual([0], summary["checks_failed"].tolist())
        self.assertEqual([1], summary["series_flagged"].tolist())
        self.assertEqual({"LGBM_x", "RF_x"}, set(model_stats["model"]))
        self.assertEqual(["negative_forecast"], flags["flag"].tolist())
        self.assertEqual(["s1"], flags["unique_id"].tolist())


class FilenameDateTest(unittest.TestCase):
    def test_parses_export_date(self):
        self.assertEqual(date(2026, 10, 27), filename_date(Path("all-models-abc-2026-10-27.csv")))
        self.assertIsNone(filename_date(Path("sample.csv")))


if __name__ == "__main__":
    unittest.main()
