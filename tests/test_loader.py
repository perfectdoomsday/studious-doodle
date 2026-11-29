from pathlib import Path

import pandas as pd
import pytest

from mlforge.data.loader import load_dataframe


def test_load_csv(tmp_path: Path):
    source = tmp_path / "input.csv"
    pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}).to_csv(source, index=False)

    result = load_dataframe(source)

    assert result.shape == (2, 2)
    assert result.columns.tolist() == ["x", "y"]


def test_reject_unsupported_extension(tmp_path: Path):
    source = tmp_path / "input.exe"
    source.write_text("bad", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_dataframe(source)
