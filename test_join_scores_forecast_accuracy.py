from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from join_scores_forecast_accuracy import join_scores_to_accuracy, write_output


def score_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "clientId": [45, 45],
            "c3BranchId": [26178, 26179],
            "clientDenomId": [616, 616],
            "baseDenomId": [3, 3],
            "as_of_date": ["2026-10-28", "2026-10-28"],
            "score_0_to_5": [4.5, 2.0],
            "scoring_method": ["regular", "intermittent"],
            "score_status": ["scored", "scored"],
            "status": [np.nan, "intermittent"],
            "is_intermittent": [np.nan, True],
            "score_cap": [2.5, 2.5],
            "score_cap_applied": [True, False],
            "recent_inactive_run_cap_triggered": [True, False],
            "reason": ["Inactive demand gap", "Intermittent demand"],
            "evidence": ["Recent inactive run", "Recurring gaps"],
        }
    )


def accuracy_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": [
                "000045-026178-000616",
                "000045-026179-000616",
                "000045-026180-000616",
            ],
            "ForecastRunDate": ["2026-10-29"] * 3,
            "baseDenomId": [3, 3, 3],
            "nrmse_rms": [0.4, np.nan, 1.2],
        }
    )


class JoinScoresForecastAccuracyTest(unittest.TestCase):
    def test_left_joins_scores_at_series_granularity(self):
        joined = join_scores_to_accuracy(score_frame(), accuracy_frame())

        self.assertEqual(3, len(joined))
        np.testing.assert_equal(
            np.array([4.5, 2.0, np.nan]),
            joined["historical_score_0_to_5"].to_numpy(),
        )
        self.assertEqual(
            ["matched", "matched", "no_score_row"],
            joined["score_match_status"].tolist(),
        )
        self.assertEqual("000045-026178-000616", joined.loc[0, "unique_id"])
        self.assertEqual("2026-10-28", joined.loc[0, "historical_as_of_date"].date().isoformat())
        self.assertEqual(
            ["regular", "intermittent", np.nan],
            joined["historical_series_type"].tolist(),
        )
        self.assertEqual(
            ["applied", "none", "no_score_row"],
            joined["historical_score_cap_state"].tolist(),
        )
        self.assertEqual(2.5, joined.loc[0, "historical_score_cap"])
        self.assertTrue(joined.loc[0, "historical_score_cap_applied"])
        self.assertTrue(
            joined.loc[0, "historical_recent_inactive_run_cap_triggered"]
        )

    def test_rejects_score_and_forecast_date_mismatch(self):
        scores = score_frame()
        scores["as_of_date"] = "2026-11-28"

        with self.assertRaisesRegex(ValueError, "do not align"):
            join_scores_to_accuracy(scores, accuracy_frame())

    def test_can_configure_number_of_lead_days(self):
        scores = score_frame()
        scores["as_of_date"] = "2026-10-27"

        joined = join_scores_to_accuracy(
            scores, accuracy_frame(), score_lead_days=2
        )

        self.assertEqual(2, joined["score_match_status"].eq("matched").sum())

    def test_rejects_scores_without_grouping_fields(self):
        scores = score_frame().drop(columns="scoring_method")

        with self.assertRaisesRegex(ValueError, "scoring_method"):
            join_scores_to_accuracy(scores, accuracy_frame())

    def test_rejects_duplicate_score_series(self):
        scores = pd.concat([score_frame(), score_frame().iloc[[0]]], ignore_index=True)

        with self.assertRaisesRegex(ValueError, "duplicate"):
            join_scores_to_accuracy(scores, accuracy_frame())

    def test_rejects_duplicate_accuracy_series(self):
        accuracy = pd.concat(
            [accuracy_frame(), accuracy_frame().iloc[[0]]], ignore_index=True
        )

        with self.assertRaisesRegex(ValueError, "duplicate series"):
            join_scores_to_accuracy(score_frame(), accuracy)

    def test_rejoins_and_replaces_existing_score_metadata(self):
        accuracy = accuracy_frame().assign(
            historical_score_0_to_5=1.0,
            historical_scoring_method="stale",
            historical_score_cap_applied=False,
            historical_recent_inactive_run_cap_triggered=False,
            score_match_status="no_score_row",
            scores_file="old-scores.csv",
        )

        joined = join_scores_to_accuracy(score_frame(), accuracy)

        self.assertFalse(joined.columns.str.endswith("_x").any())
        self.assertFalse(joined.columns.str.endswith("_y").any())
        np.testing.assert_equal(
            np.array([4.5, 2.0, np.nan]),
            joined["historical_score_0_to_5"].to_numpy(),
        )
        self.assertNotIn("scores_file", joined.columns)
        self.assertEqual(["regular", "intermittent", np.nan], joined["historical_series_type"].tolist())

    def test_normalizes_boolean_cap_flags(self):
        scores = score_frame()
        scores["score_cap_applied"] = pd.Series(["False", "0"], dtype="string")
        scores["recent_inactive_run_cap_triggered"] = pd.Series(
            ["0", "True"], dtype="string"
        )

        joined = join_scores_to_accuracy(scores, accuracy_frame())

        self.assertEqual(
            ["none", "condition_only", "no_score_row"],
            joined["historical_score_cap_state"].tolist(),
        )
        self.assertFalse(joined.loc[0, "historical_score_cap_applied"])
        self.assertTrue(
            joined.loc[1, "historical_recent_inactive_run_cap_triggered"]
        )

    def test_rejects_invalid_boolean_cap_flags(self):
        scores = score_frame()
        scores["score_cap_applied"] = pd.Series(
            ["sometimes", "false"], dtype="string"
        )

        with self.assertRaisesRegex(ValueError, "score_cap_applied.*true/false"):
            join_scores_to_accuracy(scores, accuracy_frame())

    def test_writes_joined_output(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "nested" / "joined.csv"
            write_output(join_scores_to_accuracy(score_frame(), accuracy_frame()), path)

            result = pd.read_csv(path)

        self.assertEqual(3, len(result))
        self.assertIn("historical_score_0_to_5", result.columns)
        self.assertIn("score_match_status", result.columns)


if __name__ == "__main__":
    unittest.main()
