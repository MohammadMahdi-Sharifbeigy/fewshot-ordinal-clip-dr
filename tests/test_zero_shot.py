"""Zero-shot CLIP RN50 reference: deterministic, cached, readable as shared rows."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = next((b / "data" / "DeepDRiD" for b in [ROOT, *ROOT.parents]
             if (b / "data" / "DeepDRiD" / "CFP_manifest.csv").exists()), None)
pytestmark = pytest.mark.skipif(DATA is None, reason="DeepDRiD data not found")


def test_zero_shot_is_deterministic(tmp_path):
    from src.utils.zero_shot import run_zero_shot
    first = run_zero_shot("icdr_clinical", tmp_path, DATA, force=True, return_predictions=True)
    second = run_zero_shot("icdr_clinical", tmp_path, DATA, force=True, return_predictions=True)
    assert (first["preds"] == second["preds"]).all()
    assert json.dumps(first["metrics"], sort_keys=True) == json.dumps(second["metrics"], sort_keys=True)
    assert len(first["preds"]) == 400


def test_zero_shot_writes_and_caches(tmp_path):
    from src.utils.zero_shot import run_zero_shot
    metrics = run_zero_shot("clip_template", tmp_path, DATA)
    stats = tmp_path / "zero_shot" / "clip_template" / "test_stats.json"
    info = json.load(open(tmp_path / "zero_shot" / "clip_template" / "info.json"))
    assert info["clip_model"] == "RN50" and info["prompt_set"] == "clip_template" and info["test_images"] == 400
    before = stats.stat().st_mtime_ns
    assert run_zero_shot("clip_template", tmp_path, DATA) == metrics
    assert stats.stat().st_mtime_ns == before


def test_load_zero_shot_rows(tmp_path):
    from src.utils.zero_shot import load_zero_shot, run_zero_shot
    for prompt_set in ("clip_template", "icdr_clinical", "icdr_ensemble"):
        run_zero_shot(prompt_set, tmp_path, DATA)
    df = load_zero_shot(tmp_path)
    assert sorted(df["Model"]) == ["Zero-shot CLIP RN50 (clip_template)", "Zero-shot CLIP RN50 (icdr_clinical)",
                                   "Zero-shot CLIP RN50 (icdr_ensemble)"]
    assert set(df["protocol"]) == {"ZS"} and set(df["k"]) == {0}
