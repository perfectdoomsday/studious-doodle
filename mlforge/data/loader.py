from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet", ".json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataframe(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(file_path, low_memory=False)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(file_path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(file_path)
    elif suffix == ".json":
        try:
            frame = pd.read_json(file_path, lines=True)
        except ValueError:
            frame = pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    if frame.empty:
        raise ValueError("The uploaded dataset contains no rows.")
    if frame.shape[1] < 1:
        raise ValueError("The uploaded dataset contains no columns.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError("Column names must be unique after trimming whitespace.")
    return frame


def save_upload(upload: BinaryIO, destination: Path, max_bytes: int) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with destination.open("wb") as out:
        while chunk := upload.read(1024 * 1024):
            total += len(chunk)
            if total > max_bytes:
                out.close()
                destination.unlink(missing_ok=True)
                raise ValueError(f"File exceeds the configured {max_bytes // (1024 * 1024)} MB upload limit.")
            out.write(chunk)
    if total == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("The uploaded file is empty.")
    return total
