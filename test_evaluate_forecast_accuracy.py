from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluate_forecast_accuracy import (
    evaluate_paths,
    main,
    nrmse_rms_histogram_values,
    prepare_accuracy_data,
    summarize_accuracy,
    write_nrmse_rms_histogram,
)


def combined_frame():
    return pd.DataFrame(
        {
            "unique_id": ["s1"] * 8,
            "baseDenomId": [1] * 8,
            "ForecastRunDate": ["2026-10-07"] * 8,
            "ds": [
                "2026-10-06",
                "2026-10-07",
                "2026-10-08",
                "2026-10-09",
                "2026-10-10",
                "2026-10-11",
                "2026-10-12",
                "2026-10-13",
            ],
            "horizon_days": [-1, 0, 1, 2, 3, 4, 5, 6],
            "best_forecast": [10.0, 0.0, 20.0, -20.0, 10.0, 10.0, np.inf, 10.0],
            "actualDemand": [10.0, 0.0, 10.0, -10.0, np.nan, 0.0, 10.0, np.nan],
            "actual_match_status": [
                "matched",
                "matched",
                "matched",
                "matched",
                "no_actual_row",
                "matched",
                "matched",
                "invalid_actual",
            ],
        }
    )


class EvaluateAccuracyTest(unittest.TestCase):
    def test_rows_are_classified_for_horizon_wide_scoring(self):
        detail = prepare_accuracy_data(combined_frame())

        self.assertEqual("pre_run_target", detail.loc[0, "accuracy_status"])
        self.assertEqual("scored", detail.loc[1, "accuracy_status"])
        self.assertEqual("scored", detail.loc[2, "accuracy_status"])
        self.assertEqual("scored", detail.loc[3, "accuracy_status"])
        self.assertEqual("no_actual_row", detail.loc[4, "accuracy_status"])
        self.assertEqual("scored", detail.loc[5, "accuracy_status"])
        self.assertEqual("invalid_forecast", detail.loc[6, "accuracy_status"])
        self.assertEqual("invalid_actual", detail.loc[7, "accuracy_status"])

    def test_summary_calculates_one_nrmse_rms_per_series_and_run(self):
        detail = prepare_accuracy_data(combined_frame())

        summary = summarize_accuracy(detail)

        self.assertEqual(1, len(summary))
        scored = summary.iloc[0]
        self.assertEqual("s1", scored["unique_id"])
        self.assertEqual(pd.Timestamp("2026-10-07"), scored["ForecastRunDate"])
        self.assertEqual(8, scored["forecast_rows"])
        self.assertEqual(4, scored["scored_periods"])
        self.assertEqual(-1, scored["forecast_horizon_min_days"])
        self.assertEqual(6, scored["forecast_horizon_max_days"])
        self.assertEqual(0, scored["scored_horizon_min_days"])
        self.assertEqual(4, scored["scored_horizon_max_days"])
        self.assertAlmostEqual(np.sqrt(1.5), scored["nrmse_rms"])
        self.assertEqual(1, scored["no_actual_rows"])
        self.assertEqual(1, scored["invalid_forecast_rows"])
        self.assertEqual(1, scored["invalid_actual_rows"])
        self.assertEqual(1, scored["pre_run_rows"])

    def test_summary_preserves_series_score_metadata(self):
        frame = combined_frame().assign(
            historical_as_of_date="2026-10-06",
            historical_score_0_to_5=2.5,
            historical_series_type="regular",
            historical_score_cap=2.5,
            historical_score_cap_applied=True,
            historical_recent_inactive_run_cap_triggered=True,
            historical_score_cap_state="applied",
            score_match_status="matched",
            scores_file="scores.csv",
        )

        summary = summarize_accuracy(prepare_accuracy_data(frame))

        self.assertEqual(1, len(summary))
        self.assertEqual(2.5, summary.loc[0, "historical_score_0_to_5"])
        self.assertEqual("regular", summary.loc[0, "historical_series_type"])
        self.assertEqual("applied", summary.loc[0, "historical_score_cap_state"])
        self.assertEqual("scores.csv", summary.loc[0, "scores_file"])

    def test_inconsistent_series_score_metadata_fails(self):
        frame = combined_frame().assign(
            historical_series_type="regular",
            score_match_status="matched",
        )
        frame.loc[1, "historical_series_type"] = "intermittent"

        with self.assertRaisesRegex(
            ValueError, "historical_series_type must be constant"
        ):
            summarize_accuracy(prepare_accuracy_data(frame))

    def test_evaluate_paths_preserves_metadata_and_filename_context(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "combined.csv.gz"
            enriched = combined_frame().assign(
                historical_as_of_date="2026-10-06",
                historical_score_0_to_5=2.5,
                historical_series_type="regular",
                historical_score_cap=2.5,
                historical_score_cap_applied=True,
                historical_recent_inactive_run_cap_triggered=True,
                historical_score_cap_state="applied",
                score_match_status="matched",
                scores_file="scores.csv",
            )
            enriched.to_csv(source, index=False, compression="gzip")

            summary = evaluate_paths([source])

            self.assertEqual(2.5, summary.loc[0, "historical_score_0_to_5"])
            self.assertEqual("regular", summary.loc[0, "historical_series_type"])
            self.assertEqual("combined.csv.gz", summary.loc[0, "combined_file"])

            inconsistent = enriched.copy()
            inconsistent.loc[1, "historical_series_type"] = "intermittent"
            inconsistent.to_csv(source, index=False, compression="gzip")
            with self.assertRaisesRegex(
                ValueError,
                r"combined\.csv\.gz: historical_series_type must be constant",
            ):
                evaluate_paths([source])

    def test_evaluate_paths_combines_legacy_and_score_enriched_files(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            legacy = folder / "legacy.csv"
            enriched = folder / "enriched.csv"
            combined_frame().to_csv(legacy, index=False)
            combined_frame().assign(
                unique_id="s2",
                historical_series_type="intermittent",
                historical_score_0_to_5=3.5,
                historical_score_cap_state="none",
                score_match_status="matched",
                scores_file="scores.csv",
            ).to_csv(enriched, index=False)

            summary = evaluate_paths([legacy, enriched])

        self.assertEqual({"s1", "s2"}, set(summary["unique_id"]))
        self.assertTrue(pd.isna(summary.loc[summary["unique_id"].eq("s1"), "historical_score_0_to_5"].iloc[0]))
        self.assertEqual(
            3.5,
            summary.loc[
                summary["unique_id"].eq("s2"), "historical_score_0_to_5"
            ].iloc[0],
        )

    def test_all_zero_pairs_have_zero_nrmse_rms(self):
        frame = combined_frame().iloc[[1]].copy()

        summary = summarize_accuracy(prepare_accuracy_data(frame))

        self.assertEqual(0.0, summary.loc[0, "nrmse_rms"])

    def test_unscored_series_has_blank_nrmse_rms(self):
        frame = combined_frame().iloc[[0]].copy()

        summary = summarize_accuracy(prepare_accuracy_data(frame))

        self.assertTrue(pd.isna(summary.loc[0, "nrmse_rms"]))

    def test_nonzero_error_with_zero_actual_rms_has_blank_nrmse_rms(self):
        frame = combined_frame().iloc[[5]].copy()

        summary = summarize_accuracy(prepare_accuracy_data(frame))

        self.assertTrue(pd.isna(summary.loc[0, "nrmse_rms"]))

    def test_nrmse_rms_histogram_keeps_positive_values_and_reports_zeros(self):
        summary = pd.DataFrame({"nrmse_rms": [0.0, 42.0, 0.0, np.nan]})

        values, zero_scores, unscored = nrmse_rms_histogram_values(summary)

        self.assertEqual([42.0], values.tolist())
        self.assertEqual(2, zero_scores)
        self.assertEqual(1, unscored)

    def test_writes_nrmse_rms_histogram(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "nrmse_rms.png"

            write_nrmse_rms_histogram(
                pd.DataFrame({"nrmse_rms": [0.0, 0.1, 1.0]}), path
            )

            self.assertGreater(path.stat().st_size, 0)

    def test_inconsistent_horizon_is_rejected(self):
        frame = combined_frame()
        frame.loc[2, "horizon_days"] = 2

        with self.assertRaisesRegex(ValueError, "horizon_days must equal"):
            prepare_accuracy_data(frame)

    def test_base_denom_groups_use_inclusive_bounds(self):
        bases = [1, 5, 6, 14, 15]
        frame = pd.concat(
            [
                combined_frame().assign(unique_id=f"s{base}", baseDenomId=base)
                for base in bases
            ],
            ignore_index=True,
        )
        with TemporaryDirectory() as temp:
            source = Path(temp) / "combined.csv"
            frame.to_csv(source, index=False)

            group_1_5 = evaluate_paths([source], "1-5")
            group_6_14 = evaluate_paths([source], "6-14")

        self.assertEqual({"s1", "s5"}, set(group_1_5["unique_id"]))
        self.assertEqual({1, 5}, set(group_1_5["baseDenomId"]))
        self.assertEqual({"1-5"}, set(group_1_5["base_denom_group"]))
        self.assertEqual({"s6", "s14"}, set(group_6_14["unique_id"]))
        self.assertEqual({6, 14}, set(group_6_14["baseDenomId"]))

    def test_cli_writes_per_series_summary_from_compressed_input(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "combined.csv.gz"
            combined_frame().to_csv(source, index=False, compression="gzip")
            output = folder / "accuracy"
            args = [
                "evaluate_forecast_accuracy.py",
                "--file",
                str(source),
                "--out",
                str(output),
            ]
            with patch("sys.argv", args):
                main()

            summary = pd.read_csv(output / "forecast_accuracy_by_series.csv")
            nrmse_rms_histogram = output / "nrmse_rms_histogram.png"
            nrmse_rms_histogram_exists = nrmse_rms_histogram.is_file()
            nrmse_rms_histogram_size = (
                nrmse_rms_histogram.stat().st_size if nrmse_rms_histogram_exists else 0
            )

        self.assertEqual(1, len(summary))
        self.assertIn("nrmse_rms", summary.columns)
        self.assertEqual(["combined.csv.gz"], summary["combined_file"].unique().tolist())
        self.assertTrue(nrmse_rms_histogram_exists)
        self.assertGreater(nrmse_rms_histogram_size, 0)

    def test_multiple_inputs_keep_per_file_provenance(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            first = folder / "first.csv"
            second = folder / "second.csv"
            combined_frame().to_csv(first, index=False)
            combined_frame().assign(unique_id="s2").to_csv(second, index=False)

            summary = evaluate_paths([first, second])

        self.assertEqual(2, len(summary))
        self.assertEqual(2, summary["combined_file"].nunique())
        self.assertEqual({"s1", "s2"}, set(summary["unique_id"]))


class ValueScaleTest(unittest.TestCase):
    def test_normalized_scale_matches_raw_nrmse_for_constant_denom(self):
        frame = combined_frame()
        frame["best_forecast_normalized"] = frame["best_forecast"] / 10
        frame["actualDemand_normalized"] = frame["actualDemand"] / 10
        with TemporaryDirectory() as temp:
            path = Path(temp) / "combined.csv"
            frame.to_csv(path, index=False)
            raw = evaluate_paths([path], value_scale="raw")
            normalized = evaluate_paths([path], value_scale="normalized")

        self.assertEqual(["raw"], raw["value_scale"].unique().tolist())
        self.assertEqual(["normalized"], normalized["value_scale"].unique().tolist())
        self.assertAlmostEqual(
            raw["nrmse_rms"].iloc[0], normalized["nrmse_rms"].iloc[0], places=12
        )

    def test_normalized_scale_requires_normalized_columns(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "combined.csv"
            combined_frame().to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "best_forecast_normalized"):
                evaluate_paths([path], value_scale="normalized")


class PickleInputTest(unittest.TestCase):
    def new_export_frame(self):
        """Mirror preprocessing/join_forecast_demand.py output, which carries the derived columns."""
        frame = combined_frame()
        actual_filled = np.array([False, False, False, False, True, False, False, False])
        return frame.assign(
            ds=pd.to_datetime(frame["ds"]),
            actualDemand=frame["actualDemand"].where(~actual_filled, 0.0),
            actual_filled=actual_filled,
            denom_value=10.0,
            best_forecast_normalized=frame["best_forecast"] / 10.0,
            actualDemand_normalized=frame["actualDemand"].where(~actual_filled, 0.0) / 10.0,
        )

    def test_pickle_export_is_scored_with_trust_flag(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "forecast_demand_scored.pkl"
            self.new_export_frame().to_pickle(path)

            with self.assertRaisesRegex(ValueError, "binary pickle"):
                evaluate_paths([path])
            summary = evaluate_paths([path], trust_pickle=True)

        self.assertEqual(4, summary.loc[0, "scored_periods"])
        self.assertEqual(-1, summary.loc[0, "forecast_horizon_min_days"])
        self.assertEqual(6, summary.loc[0, "forecast_horizon_max_days"])
        self.assertEqual(1, summary.loc[0, "no_actual_rows"])
        self.assertEqual(1, summary.loc[0, "invalid_forecast_rows"])
        self.assertEqual(1, summary.loc[0, "invalid_actual_rows"])
        self.assertEqual(1, summary.loc[0, "pre_run_rows"])
        self.assertAlmostEqual(np.sqrt(1.5), summary.loc[0, "nrmse_rms"])

    def test_normalized_scale_reads_normalized_columns(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "forecast_demand_scored.pkl"
            self.new_export_frame().to_pickle(path)
            raw = evaluate_paths([path], trust_pickle=True, value_scale="raw")
            normalized = evaluate_paths([path], trust_pickle=True, value_scale="normalized")

        self.assertEqual(["normalized"], normalized["value_scale"].unique().tolist())
        self.assertAlmostEqual(
            raw["nrmse_rms"].iloc[0], normalized["nrmse_rms"].iloc[0], places=12
        )

    def test_cli_accepts_pickle_with_trust_flag(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "forecast_demand_scored.pkl"
            self.new_export_frame().to_pickle(source)
            output = folder / "accuracy"
            args = [
                "evaluate_forecast_accuracy.py",
                "--file",
                str(source),
                "--trust-pickle",
                "--out",
                str(output),
            ]
            with patch("sys.argv", args):
                main()

            summary = pd.read_csv(output / "forecast_accuracy_by_series.csv")

        self.assertEqual(1, len(summary))
        self.assertEqual(["forecast_demand_scored.pkl"], summary["combined_file"].tolist())


if __name__ == "__main__":
    unittest.main()
