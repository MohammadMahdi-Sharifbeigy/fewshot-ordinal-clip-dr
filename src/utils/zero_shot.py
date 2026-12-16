"""Zero-shot reference: frozen CLIP RN50 with fixed grade texts, no training, no seed.

Results live in `<results_root>/zero_shot/<prompt_set>/` (test_stats.json, info.json), one
folder per prompt set of `src.utils.grade_prompts.ZERO_SHOT_PROMPT_SETS`. They form one
shared row per prompt set in every table ("Zero-shot CLIP RN50 (<prompt_set>)"), as in
CoOp, CLAP, LP++ and the ordinal-CLIP papers; learnable-prompt models get no k = 0 entry.
"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ZERO_SHOT_DIR = "zero_shot"
ZERO_SHOT_VERSION = 1
_REPO = Path(__file__).resolve().parents[2]


def zero_shot_label(prompt_set: str) -> str:
    """Model label of a zero-shot reference row."""
    return f"Zero-shot CLIP RN50 ({prompt_set})"


def load_zero_shot(results_root) -> pd.DataFrame:
    """One row per saved prompt set: Model, k = 0, Seed = NaN, protocol "ZS", metrics."""
    rows = []
    for stats in sorted((Path(results_root) / ZERO_SHOT_DIR).glob("*/test_stats.json")):
        rows.append({"Model": zero_shot_label(stats.parent.name), "k": 0, "Seed": float("nan"),
                     "protocol": "ZS", "config_key": float("nan"), **json.load(open(stats))})
    return pd.DataFrame(rows)


def _find_data_dir() -> Path:
    """data/DeepDRiD of this checkout or of the first parent folder that has it (worktrees)."""
    for base in [_REPO, *_REPO.parents]:
        if (base / "data" / "DeepDRiD" / "CFP_manifest.csv").exists():
            return base / "data" / "DeepDRiD"
    raise FileNotFoundError(f"No data/DeepDRiD/CFP_manifest.csv at or above {_REPO}")


def run_zero_shot(prompt_set: str, results_root, data_dir=None, force: bool = False,
                  return_predictions: bool = False) -> dict:
    """Zero-shot CLIP RN50 on the official test split with one prompt set; no training, no seed.

    Per grade: the normalised mean of the normalised embeddings of its sentences; image
    features normalised; logits = min(exp(logit_scale), 100) * cosine; prediction = argmax.
    Same test images, preprocessing and metric code as the trained runs. fp32, no autocast,
    deterministic cuDNN. Saved to <results_root>/zero_shot/<prompt_set>/ and reused unless
    `force`. With return_predictions=True returns {"metrics", "preds", "targets", "probs"}
    (predictions are not saved).
    """
    import clip
    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.datamodule import FewShotDataModule
    from src.models.clip_backbone import load_clip_model
    from src.utils.experiment import json_safe, load_run_config
    from src.utils.grade_prompts import ZERO_SHOT_PROMPT_SETS
    from src.utils.ordinal_metrics import compute_metrics

    if prompt_set not in ZERO_SHOT_PROMPT_SETS:
        raise ValueError(f"Unknown prompt set {prompt_set!r}; one of {sorted(ZERO_SHOT_PROMPT_SETS)}")
    out_dir = Path(results_root) / ZERO_SHOT_DIR / prompt_set
    stats_file = out_dir / "test_stats.json"
    if stats_file.exists() and not force and not return_predictions:
        return json.load(open(stats_file))

    data_dir = Path(data_dir) if data_dir is not None else _find_data_dir()
    cfg = load_run_config(str(_REPO / "configs" / "deepdrid_cfp.yaml"), 0, 1, [], data_dir)
    datamodule = FewShotDataModule(cfg)
    datamodule.setup("test")
    groups = ZERO_SHOT_PROMPT_SETS[prompt_set]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        model = load_clip_model("RN50", device=device).eval()
        with torch.no_grad():
            text = torch.stack([
                F.normalize(F.normalize(model.encode_text(clip.tokenize(g, truncate=False).to(device)).float(),
                                        dim=-1).mean(0), dim=-1)
                for g in groups])
            scale = model.logit_scale.exp().clamp(max=100.0).float()
            probs, targets = [], []
            for image, target, _, _ in datamodule.test_dataloader():
                img = F.normalize(model.encode_image(image.to(device)).float(), dim=-1)
                probs.append(torch.softmax(scale * img @ text.T, dim=-1).cpu())
                targets.append(torch.as_tensor(target).long().cpu())
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
    probs = torch.cat(probs).numpy().astype(np.float64)
    targets = torch.cat(targets).numpy()
    preds = probs.argmax(1)
    metrics = json_safe(compute_metrics(targets, preds, probs, len(groups)))

    if force or not stats_file.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(stats_file, "w") as f:
            json.dump(metrics, f, indent=4)
        info = {"clip_model": "RN50", "prompt_set": prompt_set, "prompts": groups,
                "prototype": "normalised mean of normalised sentence embeddings",
                "test_images": int(len(targets)), "image_size": cfg.data.image_size,
                "augment_style": cfg.data.get("augment", "clip"), "precision": "fp32",
                "zero_shot_version": ZERO_SHOT_VERSION, "torch": torch.__version__,
                "created_at": datetime.now().isoformat(timespec="seconds")}
        with open(out_dir / "info.json", "w") as f:
            json.dump(info, f, indent=2)
    if return_predictions:
        return {"metrics": metrics, "preds": preds, "targets": targets, "probs": probs}
    return metrics
