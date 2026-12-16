"""The zero-shot prompt texts must be the exact texts the direction prompt learners use."""
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

from src.utils.grade_prompts import GRADE_NAMES, ICDR_CLINICAL, ICDR_ENSEMBLE, ZERO_SHOT_PROMPT_SETS

ROOT = Path(__file__).resolve().parents[1]


def _direction_prompt_modules():
    """(ordinal_geometry, text_lora_prototypes) from this checkout or the direction3 worktree."""
    try:
        return (importlib.import_module("src.models.prompt_learner.ordinal_geometry"),
                importlib.import_module("src.models.prompt_learner.text_lora_prototypes"))
    except ImportError:
        pass
    other = ROOT / ".claude" / "worktrees" / "direction3"
    if not (other / "src/models/prompt_learner/text_lora_prototypes.py").exists():
        pytest.skip("no direction prompt learners in this checkout or the direction3 worktree")
    # Load the worktree's package under its own name so its relative imports resolve
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        sys.modules.pop(name)
    sys.path.insert(0, str(other))
    try:
        return (importlib.import_module("src.models.prompt_learner.ordinal_geometry"),
                importlib.import_module("src.models.prompt_learner.text_lora_prototypes"))
    finally:
        sys.path.remove(str(other))
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            sys.modules.pop(name)


def test_prompt_sets_shape():
    assert set(ZERO_SHOT_PROMPT_SETS) == {"clip_template", "icdr_clinical", "icdr_ensemble"}
    for groups in ZERO_SHOT_PROMPT_SETS.values():
        assert len(groups) == 5
    assert all(len(g) == 5 for g in ZERO_SHOT_PROMPT_SETS["icdr_ensemble"])
    assert all(len(g) == 1 for g in ZERO_SHOT_PROMPT_SETS["icdr_clinical"])
    assert ZERO_SHOT_PROMPT_SETS["clip_template"][2] == [
        "a photo of a moderate non-proliferative diabetic retinopathy."]


def test_texts_match_direction_prompt_learners():
    geometry, prototypes = _direction_prompt_modules()
    assert GRADE_NAMES == prototypes.GRADE_NAMES
    assert ICDR_ENSEMBLE == prototypes.ICDR_ENSEMBLE
    assert ICDR_CLINICAL == geometry.GRADE_PROMPTS["icdr_clinical"]
