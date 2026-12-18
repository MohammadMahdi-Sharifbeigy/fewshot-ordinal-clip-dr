"""E1 supports: the same images as the main models for seeds 1-5, same sampler beyond."""
from pathlib import Path

import pandas as pd
import pytest

from src.utils.frozen_features import support_paths

DATA = Path(__file__).resolve().parents[1] / "data" / "DeepDRiD"
pytestmark = pytest.mark.skipif(not (DATA / "CFP_manifest.csv").exists(), reason="DeepDRiD manifest not available")


def train_df():
    df = pd.read_csv(DATA / "CFP_manifest.csv")
    return df[df["split"] == "train"]


@pytest.mark.parametrize("k", [1, 4, 32])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_supports_match_the_split_files(k, seed):
    files = (DATA / "splits" / f"cfp_{k}shot_s{seed}_support.txt").read_text().split()
    assert sorted(support_paths(train_df(), k, seed)) == sorted(files)


def test_new_seeds_give_nested_supports():
    df = train_df()
    assert set(support_paths(df, 4, 17)) <= set(support_paths(df, 8, 17))
    assert len(support_paths(df, 4, 17)) == 20


def test_full_data_is_the_patient_holdout_train_part():
    df = train_df()
    paths = support_paths(df, -1, 1)
    assert len(paths) == 960 and len(set(paths)) == 960
