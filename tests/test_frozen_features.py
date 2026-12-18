"""E1 feature cache: every view is saved on its own, and an interrupted extraction resumes."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.data.paths import resolve_image_root
from src.utils.frozen_features import FEATURE_DIR, extract_features

DATA = Path(__file__).resolve().parents[1] / "data" / "DeepDRiD"
pytestmark = pytest.mark.skipif(not (DATA / "CFP_manifest.csv").exists(), reason="DeepDRiD manifest not available")


@pytest.fixture
def tiny_data(tmp_path):
    """A manifest with 4 train and 2 test images (absolute paths), in its own data folder."""
    df = pd.read_csv(DATA / "CFP_manifest.csv")
    root = resolve_image_root(str(DATA / "CFP_manifest.csv"), None)
    df = pd.concat([df[df.split == "train"].head(4), df[df.split == "test"].head(2)])
    df["path"] = [str(Path(root) / p) if root is not None and not Path(p).is_absolute() else p for p in df["path"]]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df.to_csv(data_dir / "CFP_manifest.csv", index=False)
    return data_dir


def test_views_are_saved_and_extraction_resumes(tmp_path, tiny_data, capsys):
    out = tmp_path / "results"
    first = extract_features(out, n_views=2, data_dir=tiny_data, batch_size=2, log_every=1)
    views = sorted(p.name for p in (out / FEATURE_DIR / "views").glob("*.pt"))
    assert views == ["test_v00.pt", "train_v00.pt", "train_v01.pt", "train_v02.pt"]
    assert first["train"]["feats"].shape == (4, 3, 1024) and first["test"]["feats"].shape == (2, 1, 1024)
    assert "train view 1/3: 2/4 images" in capsys.readouterr().out        # live progress per batch

    # an interruption before the last training view and before the final files
    (out / FEATURE_DIR / "views" / "train_v02.pt").unlink()
    (out / FEATURE_DIR / "train.pt").unlink()
    (out / FEATURE_DIR / "test.pt").unlink()
    again = extract_features(out, n_views=2, data_dir=tiny_data, batch_size=2, log_every=1)
    log = capsys.readouterr().out
    assert "train view 1/3: already saved, skipped" in log and "train view 3/3: 2/4 images" in log
    assert torch.allclose(first["train"]["feats"], again["train"]["feats"], atol=1e-5)   # same seeded views
    assert first["train"]["paths"] == again["train"]["paths"]
