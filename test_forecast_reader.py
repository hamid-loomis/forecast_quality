from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from forecast_reader import load_latest_forecast


class ForecastReaderTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def export(self, identifier, day, prefix="all-models-with-selection-constrained", ext="csv"):
        uuid = f"{identifier * 8}-0000-0000-0000-000000000000"
        return self.folder / f"{prefix}-{uuid}-{day}.{ext}"

    def test_selects_by_date_and_reads_from_configured_folder(self):
        latest = self.export("a", "2026-10-27")
        latest.write_text("forecast\n42\n")
        self.export("z", "2026-10-01").write_text("forecast\n0\n")
        (self.folder / "unrelated-2026-11-30.csv").touch()
        with patch.dict("os.environ", FORECAST_DATA_DIR=str(self.folder)):
            path, data = load_latest_forecast()
        self.assertEqual(latest, path)
        self.assertEqual([42], data["forecast"].tolist())

    def test_zipped_pickle_requires_explicit_trust(self):
        path = self.export("a", "2026-10-27")
        expected = pd.DataFrame({"forecast": [3, 5]})
        expected.to_pickle(path, compression={"method": "zip", "archive_name": path.name})
        with patch("forecast_reader.pd.read_pickle") as read_pickle:
            with self.assertRaisesRegex(ValueError, "--trust-pickle"):
                load_latest_forecast(self.folder)
            read_pickle.assert_not_called()
        _, data = load_latest_forecast(self.folder, trust_pickle=True)
        pd.testing.assert_frame_equal(data, expected)

    def test_zipped_csv_without_pickle_trust(self):
        path = self.export("a", "2026-10-27")
        with ZipFile(path, "w") as archive:
            archive.writestr(path.name, "forecast\n55\n")
        _, data = load_latest_forecast(self.folder)
        self.assertEqual([55], data["forecast"].tolist())

    def test_does_not_substitute_older_export(self):
        self.export("b", "2026-10-01").write_text("forecast\n42\n")
        self.export("a", "2026-10-27").write_bytes(b"PK\x03\x04incomplete")
        with self.assertRaisesRegex(ValueError, "2026-10-27"):
            load_latest_forecast(self.folder)

    def test_prefix_selects_dataset_and_reads_pkl(self):
        self.export("a", "2026-11-29", prefix="all-demand", ext="pkl").write_text("x\n1\n")
        self.export("b", "2026-11-03", prefix="demand", ext="pkl").write_text("x\n2\n")
        self.export("c", "2026-11-30", prefix="dims").write_text("x\n3\n")
        path, data = load_latest_forecast(self.folder, prefix="demand")
        self.assertTrue(path.name.startswith("demand-"))
        self.assertEqual([2], data["x"].tolist())

    def test_empty_missing_and_ambiguous_sources(self):
        for folder in (self.folder, self.folder / "missing"):
            with self.subTest(folder=folder), self.assertRaises(FileNotFoundError):
                load_latest_forecast(folder)
        for identifier in ("a", "b"):
            self.export(identifier, "2026-10-27").touch()
        with self.assertRaisesRegex(ValueError, "Multiple exports"):
            load_latest_forecast(self.folder)


if __name__ == "__main__":
    unittest.main()
