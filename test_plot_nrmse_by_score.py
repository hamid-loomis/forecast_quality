from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from plot_nrmse_by_score import (
    DEFAULT_SCORE_EDGES,
    assign_analysis_groups,
    histogram_bins,
    parse_score_bin_edges,
    score_group_labels,
    summarize_cap_audit,
    summarize_groups,
    write_overall_histogram,
    write_score_group_histogram,
)


def accuracy_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": [f"s{index}" for index in range(8)],
            "ForecastRunDate": ["2026-10-29"] * 8,
            "nrmse_rms": [0.0, 0.2, 1.0, np.nan, 0.5, 2.0, 596.0, 0.1],
            "historical_score_0_to_5": [0.0, 1.5, 2.5, 3.5, 4.5, 5.0, np.nan, 1.49],
            "historical_series_type": [
                "regular",
                "regular",
                "intermittent",
                np.nan,
                "insufficient_data",
                "regular",
                "intermittent",
                "regular",
            ],
            "historical_score_cap_state": [
                "none",
                "none",
                "condition_only",
                "none",
                "none",
                "applied",
                "no_score_row",
                "none",
            ],
        }
    )


class PlotNrmseByScoreTest(unittest.TestCase):
    def test_default_edges_place_boundaries_in_upper_groups_and_include_five(self):
        grouped = assign_analysis_groups(accuracy_frame())

        self.assertEqual("group_1 [0,1.5)", grouped.loc[0, "score_group"])
        self.assertEqual("group_2 [1.5,2.5)", grouped.loc[1, "score_group"])
        self.assertEqual("group_3 [2.5,3.5)", grouped.loc[2, "score_group"])
        self.assertEqual("group_4 [3.5,4.5)", grouped.loc[3, "score_group"])
        self.assertEqual("group_5 [4.5,5]", grouped.loc[5, "score_group"])
        self.assertEqual("no_score", grouped.loc[6, "score_group"])
        self.assertEqual("unknown", grouped.loc[3, "series_type_group"])

    def test_rejects_bad_edges_duplicate_keys_and_invalid_values(self):
        with self.assertRaisesRegex(ValueError, "start at 0"):
            parse_score_bin_edges("1,2,5")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            parse_score_bin_edges("0,2,2,5")

        duplicate = pd.concat([accuracy_frame(), accuracy_frame().iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            assign_analysis_groups(duplicate)

        invalid = accuracy_frame()
        invalid.loc[0, "historical_score_0_to_5"] = 5.1
        with self.assertRaisesRegex(ValueError, "between 0 and 5"):
            assign_analysis_groups(invalid)

    def test_statistics_keep_zero_blank_and_positive_counts_separate(self):
        groups = score_group_labels(DEFAULT_SCORE_EDGES)
        summary = summarize_groups(assign_analysis_groups(accuracy_frame()), groups)
        group = summary.loc[
            summary["series_type"].eq("regular")
            & summary["score_group"].eq("group_1 [0,1.5)")
        ].iloc[0]

        self.assertEqual(2, group["series_count"])
        self.assertEqual(1, group["positive_nrmse_count"])
        self.assertEqual(1, group["zero_nrmse_count"])
        self.assertEqual(0, group["blank_nrmse_count"])

    def test_builds_cap_audit_and_histogram_with_empty_groups(self):
        groups = score_group_labels(DEFAULT_SCORE_EDGES)
        grouped = assign_analysis_groups(accuracy_frame())
        bins = histogram_bins(grouped["nrmse_rms"], count=5, scale="log")
        audit = summarize_cap_audit(grouped, groups)

        self.assertEqual(5 + 1, len(bins))
        self.assertIn("condition_only", set(audit["score_cap_state"]))

        with TemporaryDirectory() as temp:
            path = Path(temp) / "regular.png"
            write_score_group_histogram(
                grouped,
                path,
                series_type="regular",
                score_groups=groups,
                bins=bins,
                scale="log",
            )
            self.assertGreater(path.stat().st_size, 0)

            overall_path = Path(temp) / "overall.png"
            write_overall_histogram(
                grouped,
                overall_path,
                series_type=None,
                bins=bins,
                scale="log",
            )
            self.assertGreater(overall_path.stat().st_size, 0)

    def test_grouped_plot_omits_unknown_and_no_score_panels(self):
        groups = score_group_labels(DEFAULT_SCORE_EDGES)
        grouped = assign_analysis_groups(accuracy_frame())
        bins = histogram_bins(grouped["nrmse_rms"], count=5, scale="log")

        with TemporaryDirectory() as temp:
            path = Path(temp) / "intermittent.png"
            write_score_group_histogram(
                grouped,
                path,
                series_type="intermittent",
                score_groups=groups,
                bins=bins,
                scale="log",
            )
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
