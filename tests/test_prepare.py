from pathlib import Path

import numpy as np

import prepare


def test_source_csv_detects_metadata_header_and_na(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(prepare, "EXPECTED_FEATURES", 2)
    source = tmp_path / "sample.csv"
    source.write_text(
        "license text\nmore metadata\nclass,aa_000,ab_000\nneg,1,na\npos,2,3\n",
        encoding="utf-8",
    )
    features, target = prepare._load_source_csv(source)
    assert list(features.columns) == ["aa_000", "ab_000"]
    assert features.dtypes.tolist() == [np.dtype("float32"), np.dtype("float32")]
    assert np.isnan(features.iloc[0, 1])
    assert target.tolist() == [0, 1]

