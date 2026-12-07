from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from evaluate_weekly_forecast_accuracy import (
    evaluate_file,
    prepare_weekly_detail,
    summarize_nrmse_by_week,
    summarize_weekly_horizon,
    summarize_weeks,
    weekly_histogram_values,
    write_nrmse_by_week_histograms,
    write_weekly_histogram,
)


def frame_for_week() -> pd.DataFrame:
    days = pd.date_range("2026-10-29", periods=15, freq="D")
    return pd.DataFrame(
        {
            "unique_id": ["s1"] * len(days),
            "baseDenomId": [1] * len(days),
            "ForecastRunDate": ["2026-10-29"] * len(days),
            "ds": days,
            "horizon_days": np.arange(len(days)),
            "best_forecast": [10.0] * 4 + [10.0] * 7 + [50.0] * 4,
            "actualDemand": [10.0] * 4
            + [-10.0, 10.0, 0.0, 20.0, 20.0, 20.0, 20.0]
            + [50.0] * 4,
            "actual_match_status": ["matched"] * len(days),
        }
    )


class EvaluateWeeklyForecastAccuracyTest(unittest.TestCase):
    def test_uses_monday_sunday_weeks_and_classifies_boundary_partial_weeks(self):
        detail = prepare_weekly_detail(frame_for_week())
        weeks = summarize_weeks(detail)

        self.assertEqual(["horizon_partial", "complete", "horizon_partial"], weeks["week_status"].tolist())
        self.assertEqual(
            pd.Timestamp("2026-10-26"),
            weeks.loc[0, "week_start_date"],
        )
        self.assertEqual(
            pd.Timestamp("2026-11-02"),
            weeks.loc[1, "week_start_date"],
        )
        self.assertEqual(4, weeks.loc[0, "forecast_calendar_days"])
        self.assertEqual(7, weeks.loc[1, "forecast_calendar_days"])
        self.assertEqual(4, weeks.loc[2, "forecast_calendar_days"])

    def test_week_uses_summed_signed_values_before_nrmse(self):
        detail = prepare_weekly_detail(frame_for_week())
        weeks = summarize_weeks(detail)
        complete = weeks.loc[weeks["week_status"].eq("complete")].iloc[0]

        self.assertEqual(70.0, complete["weekly_forecast"])
        self.assertEqual(80.0, complete["weekly_actual"])
        self.assertEqual(-10.0, complete["weekly_error"])
        self.assertAlmostEqual(0.125, complete["weekly_nrmse_rms"])

    def test_series_horizon_pools_complete_week_components_not_week_nrmse_average(self):
        days = pd.date_range("2026-10-29", periods=22, freq="D")
        combined = pd.DataFrame(
            {
                "unique_id": ["s1"] * len(days),
                "baseDenomId": [1] * len(days),
                "ForecastRunDate": ["2026-10-29"] * len(days),
                "ds": days,
                "horizon_days": np.arange(len(days)),
                "best_forecast": [10.0] * len(days),
                "actualDemand": [10.0] * 4 + [20.0] * 7 + [1.0] * 7 + [10.0] * 4,
                "actual_match_status": ["matched"] * len(days),
            }
        )
        weeks = summarize_weeks(prepare_weekly_detail(combined))
        result = summarize_weekly_horizon(weeks)

        self.assertGreaterEqual(result.loc[0, "complete_weeks"], 1)
        expected = np.sqrt(
            result.loc[0, "weekly_squared_error"]
            / result.loc[0, "weekly_actual_squared"]
        )
        self.assertAlmostEqual(expected, result.loc[0, "weekly_nrmse_rms"])

    def test_data_partial_week_is_excluded_from_series_metric(self):
        frame = frame_for_week()
        frame.loc[frame["ds"].eq(pd.Timestamp("2026-11-04")), "actual_match_status"] = (
            "no_actual_row"
        )
        weeks = summarize_weeks(prepare_weekly_detail(frame))
        result = summarize_weekly_horizon(weeks)

        self.assertEqual("data_partial", weeks.loc[1, "week_status"])
        self.assertEqual(0, result.loc[0, "complete_weeks"])
        self.assertTrue(pd.isna(result.loc[0, "weekly_nrmse_rms"]))

    def test_rejects_duplicate_series_day_rows(self):
        frame = pd.concat(
            [frame_for_week(), frame_for_week().iloc[[4]]], ignore_index=True
        )

        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_weekly_detail(frame)

    def test_evaluate_file_preserves_score_metadata(self):
        frame = frame_for_week().assign(
            historical_score_0_to_5=3.5,
            historical_series_type="regular",
            historical_score_cap_state="none",
            score_match_status="matched",
            scores_file="scores.csv",
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "combined.csv.gz"
            frame.to_csv(path, index=False, compression="gzip")
            weeks, horizon = evaluate_file(path)

        self.assertEqual({"regular"}, set(weeks["historical_series_type"]))
        self.assertEqual(3.5, horizon.loc[0, "historical_score_0_to_5"])
        self.assertEqual("scores.csv", horizon.loc[0, "scores_file"])

    def test_evaluate_file_filters_base_denom_group(self):
        first = frame_for_week().assign(unique_id="s1", baseDenomId=5)
        second = frame_for_week().assign(unique_id="s2", baseDenomId=6)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "combined.csv.gz"
            pd.concat([first, second], ignore_index=True).to_csv(
                path, index=False, compression="gzip"
            )

            weeks, horizon = evaluate_file(path, "1-5")

        self.assertEqual({"s1"}, set(weeks["unique_id"]))
        self.assertEqual({"s1"}, set(horizon["unique_id"]))

    def test_evaluate_file_reads_scored_pickle_with_trust_flag(self):
        frame = frame_for_week().assign(
            ds=lambda rows: pd.to_datetime(rows["ds"]),
            actual_filled=False,
            denom_value=10.0,
            best_forecast_normalized=lambda rows: rows["best_forecast"] / 10.0,
            actualDemand_normalized=lambda rows: rows["actualDemand"] / 10.0,
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "forecast_demand_scored.pkl"
            frame.to_pickle(path)

            with self.assertRaisesRegex(ValueError, "binary pickle"):
                evaluate_file(path)
            weeks, horizon = evaluate_file(path, trust_pickle=True)
            normalized_weeks, normalized_horizon = evaluate_file(
                path, value_scale="normalized", trust_pickle=True
            )

        np.testing.assert_allclose(
            weeks["weekly_actual"].to_numpy() / 10.0,
            normalized_weeks["weekly_actual"].to_numpy(),
        )
        self.assertEqual(
            horizon.loc[0, "weekly_nrmse_rms"],
            normalized_horizon.loc[0, "weekly_nrmse_rms"],
        )

    def test_nrmse_by_week_uses_only_that_weeks_scored_days(self):
        detail = prepare_weekly_detail(frame_for_week())
        by_week = summarize_nrmse_by_week(detail, summarize_weeks(detail))

        second = by_week.loc[by_week["week_start_date"].eq(pd.Timestamp("2026-11-02"))].iloc[0]
        self.assertEqual("complete", second["week_status"])
        # Nov 2-8: forecast 10 each day; errors 20, 0, 10, -10, -10, -10, -10; actual squares sum 1800.
        self.assertAlmostEqual(np.sqrt(900 / 1800), second["nrmse_rms"])
        self.assertEqual(3, by_week["week_start_date"].nunique())

    def test_nrmse_by_week_histograms_plot_each_complete_week(self):
        days = pd.date_range("2026-11-02", periods=21, freq="D")
        frame = pd.DataFrame(
            {
                "unique_id": "s1",
                "baseDenomId": 1,
                "ForecastRunDate": "2026-10-29",
                "ds": days,
                "horizon_days": (days - pd.Timestamp("2026-10-29")).days,
                "best_forecast": 10.0,
                "actualDemand": np.arange(1, 22, dtype=float),
                "actual_match_status": "matched",
            }
        )
        detail = prepare_weekly_detail(frame)
        by_week = summarize_nrmse_by_week(detail, summarize_weeks(detail))
        self.assertEqual(3, by_week.loc[by_week["week_status"].eq("complete")]["week_start_date"].nunique())

        with TemporaryDirectory() as temp:
            path = Path(temp) / "by_week.png"
            write_nrmse_by_week_histograms(by_week, path)
            self.assertGreater(path.stat().st_size, 0)

    def test_weekly_histogram_keeps_positive_zero_and_blank_separate(self):
        summary = pd.DataFrame(
            {"weekly_nrmse_rms": [0.0, 0.5, 10.0, np.nan]}
        )

        values, zeros, blanks = weekly_histogram_values(summary)

        self.assertEqual([0.5, 10.0], values.tolist())
        self.assertEqual(1, zeros)
        self.assertEqual(1, blanks)

        with TemporaryDirectory() as temp:
            path = Path(temp) / "weekly.png"
            write_weekly_histogram(summary, path)
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
