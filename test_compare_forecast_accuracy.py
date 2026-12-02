from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from compare_forecast_accuracy import (
    load_run_data,
    run_statistical_tests,
    write_comparison_histogram,
)


def write_run(root: Path, run_date: str, group: str, scores: list[float]) -> Path:
    output = root / run_date / "accuracy" / f"base-denom-{group}"
    output.mkdir(parents=True)
    path = output / "forecast_accuracy_by_series.csv"
    pd.DataFrame(
        {
            "unique_id": [f"s{index}" for index in range(len(scores))],
            "ForecastRunDate": [run_date] * len(scores),
            "base_denom_group": [group] * len(scores),
            "nrmse_rms": scores,
        }
    ).to_csv(path, index=False)
    return path


class CompareForecastAccuracyTest(unittest.TestCase):
    def test_loads_runs_in_date_order_and_excludes_zero_and_unscored(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, "2026-10-02", "1-5", [0.0, 20.0, 40.0, np.nan])
            write_run(root, "2026-10-01", "1-5", [80.0, 100.0, 0.0])
            write_run(root, "2026-10-01", "6-14", [150.0])

            summary, distributions, score_matrix = load_run_data(root, "1-5")

        self.assertEqual(["2026-10-01", "2026-10-02"], summary["ForecastRunDate"].tolist())
        self.assertEqual(["2026-10-01", "2026-10-02"], [run_date for run_date, _ in distributions])
        self.assertEqual([80.0, 100.0], distributions[0][1].tolist())
        self.assertEqual([20.0, 40.0], distributions[1][1].tolist())
        self.assertEqual([1, 1], summary["zero_score_series"].tolist())
        self.assertEqual([0, 1], summary["unscored_series"].tolist())
        self.assertEqual(2, score_matrix.loc["s1"].notna().sum())

    def test_writes_comparison_histogram(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "comparison.png"
            write_comparison_histogram(
                [("2026-10-01", np.array([10.0, 50.0])), ("2026-10-02", np.array([100.0]))],
                "1-5",
                path,
            )
            size = path.stat().st_size

        self.assertGreater(size, 0)

    def test_rejects_infinite_nrmse_rms(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, "2026-10-01", "1-5", [np.inf])

            with self.assertRaisesRegex(ValueError, "must be finite"):
                load_run_data(root, "1-5")

    def test_runs_paired_global_and_holm_adjusted_tests(self):
        scores = pd.DataFrame(
            {
                "2026-10-01": [10.0, 20.0, 30.0, 0.0],
                "2026-10-02": [20.0, 10.0, 40.0, 0.0],
                "2026-10-03": [30.0, 40.0, 10.0, 0.0],
            },
            index=["s1", "s2", "s3", "zero"],
        )

        global_test, pairwise = run_statistical_tests(scores)

        self.assertEqual(3, global_test.loc[0, "paired_series"])
        self.assertEqual(3, global_test.loc[0, "run_count"])
        self.assertEqual(3, len(pairwise))
        self.assertTrue((pairwise["p_value_holm"] >= pairwise["p_value"]).all())


if __name__ == "__main__":
    unittest.main()
