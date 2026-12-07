import unittest

import numpy as np
import pandas as pd

from preprocessing.join_forecast_demand import join


def forecast_frame(denom_value=4.0):
    return pd.DataFrame(
        {
            "clientId": [1, 1],
            "c3BranchId": [2, 2],
            "clientDenomId": [3, 3],
            "activityDate": pd.to_datetime(["2026-10-29", "2026-10-30"]),
            "ds": pd.to_datetime(["2026-10-29", "2026-10-30"]),
            "ForecastRunDate": ["2026-10-29", "2026-10-29"],
            "best_forecast": [10.0, -6.0],
            "denom_value": [denom_value, denom_value],
        }
    )


def demand_frame():
    return pd.DataFrame(
        {
            "clientId": [1],
            "c3BranchId": [2],
            "clientDenomId": [3],
            "activityDate": pd.to_datetime(["2026-10-29"]),
            "actualDemand": [8.0],
        }
    )


class JoinDerivedColumnsTest(unittest.TestCase):
    def test_join_adds_match_status_horizon_and_normalized_values(self):
        joined = join(forecast_frame(), demand_frame()).sort_values("activityDate")

        self.assertEqual(["matched", "no_actual_row"], joined["actual_match_status"].tolist())
        self.assertEqual([False, True], joined["actual_filled"].tolist())
        self.assertEqual([0, 1], joined["horizon_days"].tolist())
        self.assertEqual([8.0, 0.0], joined["actualDemand"].tolist())
        self.assertEqual([2.5, -1.5], joined["best_forecast_normalized"].tolist())
        self.assertEqual([2.0, 0.0], joined["actualDemand_normalized"].tolist())

    def test_join_rejects_non_positive_denom_value(self):
        with self.assertRaisesRegex(ValueError, "denom_value must be positive"):
            join(forecast_frame(denom_value=0.0), demand_frame())


if __name__ == "__main__":
    unittest.main()
