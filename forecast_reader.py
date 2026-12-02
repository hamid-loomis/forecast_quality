"""Read the newest dated export (forecasts, PROD-data, ...) from a folder."""

import argparse
from datetime import date
import os
from pathlib import Path
import re
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

import pandas as pd


DEFAULT_PREFIX = "all-models-with-selection-constrained"
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def latest_forecast(folder: Path, prefix: str = DEFAULT_PREFIX) -> Path:
    """Newest `<prefix>-<uuid>-YYYY-MM-DD.csv|pkl` file in folder."""
    name = re.compile(
        rf"{re.escape(prefix)}-{UUID}-(\d{{4}}-\d{{2}}-\d{{2}})\.(?:csv|pkl)",
        re.IGNORECASE,
    )
    candidates = []
    for path in folder.iterdir():
        match = name.fullmatch(path.name)
        if match and path.is_file():
            candidates.append((date.fromisoformat(match[1]), path))
    if not candidates:
        raise FileNotFoundError(f"No dated '{prefix}' exports in {folder}")
    newest = max(day for day, _ in candidates)
    paths = [path for day, path in candidates if day == newest]
    if len(paths) != 1:
        raise ValueError(f"Multiple exports for {newest} in {folder}; cannot select one.")
    return paths[0]


def _read_payload(stream: BinaryIO, trust_pickle: bool) -> pd.DataFrame:
    prefix = stream.read(1)
    stream.seek(0)
    if prefix != b"\x80":
        return pd.read_csv(stream, compression=None)
    if not trust_pickle:
        raise ValueError(
            "This export is a binary pickle. Only enable --trust-pickle if you "
            "trust the producer and everyone who can write to the folder."
        )
    data = pd.read_pickle(stream, compression=None)
    if not isinstance(data, pd.DataFrame):
        raise ValueError("The export does not contain a pandas DataFrame.")
    return data


def read_export(path: str | Path, *, trust_pickle: bool = False) -> pd.DataFrame:
    """Read one export: a plain CSV, a pandas pickle, or a ZIP holding exactly one of them."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            is_zip = stream.read(4) == b"PK\x03\x04"
            stream.seek(0)
            if not is_zip:
                return _read_payload(stream, trust_pickle)
            with ZipFile(stream) as archive:
                members = [entry for entry in archive.infolist() if not entry.is_dir()]
                if len(members) != 1:
                    raise ValueError("Expected one file inside the ZIP.")
                with archive.open(members[0]) as payload:
                    return _read_payload(payload, trust_pickle)
    except (ValueError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def load_latest_forecast(
    folder: str | Path | None = None,
    *,
    prefix: str = DEFAULT_PREFIX,
    trust_pickle: bool = False,
) -> tuple[Path, pd.DataFrame]:
    """Return the selected file and its data; never fall back to a cached file."""
    source = folder if folder is not None else os.environ.get("FORECAST_DATA_DIR")
    if not source:
        raise ValueError("Set FORECAST_DATA_DIR to the forecast folder or pass --folder.")
    path = latest_forecast(Path(source), prefix)
    return path, read_export(path, trust_pickle=trust_pickle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="Override FORECAST_DATA_DIR for this run.")
    parser.add_argument(
        "--prefix",
        default=DEFAULT_PREFIX,
        help="File name prefix, e.g. demand, all-demand, dims (default: forecasts).",
    )
    parser.add_argument("--trust-pickle", action="store_true", help="Allow trusted pandas pickles.")
    args = parser.parse_args()
    try:
        path, frame = load_latest_forecast(
            args.folder, prefix=args.prefix, trust_pickle=args.trust_pickle
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Read failed: {exc}\n")
    print(f"Loaded {path}: {len(frame):,} rows, {len(frame.columns):,} columns")


if __name__ == "__main__":
    main()
