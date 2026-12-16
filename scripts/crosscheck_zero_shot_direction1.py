"""Cross-check of the zero-shot evaluator against Direction 1 at k = 0 (no training).

Direction 1 starts its grade embeddings from the same ICDR sentences (icdr_clinical) through
the frozen CLIP text encoder, and its image LoRA starts at zero, so at k = 0 it should make
the same predictions as `run_zero_shot("icdr_clinical")`. Run from the direction1 worktree:

    ../../../env/Scripts/python.exe scripts/crosscheck_zero_shot_direction1.py

Nothing is written to any results folder (the zero-shot result goes to a temporary folder).
Prints the per-image agreement for the runner in bf16 (as the trained runs test) and fp32.
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datamodule import FewShotDataModule  # noqa: E402
from src.models.runner import FewShotOrdinalRunner  # noqa: E402
from src.utils.experiment import load_run_config  # noqa: E402
from src.utils.zero_shot import _find_data_dir, run_zero_shot  # noqa: E402


def runner_predictions(cfg, precision: str):
    """Direction 1's untrained model on the test split: (preds, targets)."""
    with contextlib.redirect_stdout(io.StringIO()):
        pl.seed_everything(1, verbose=False)
        datamodule, model = FewShotDataModule(cfg), FewShotOrdinalRunner(cfg)
    captured = {}
    original = model._shared_eval_epoch_end

    def keep_predictions(prefix):
        captured["preds"] = torch.cat(model.val_preds).numpy()
        captured["targets"] = torch.cat(model.val_targets).numpy()
        original(prefix)

    model._shared_eval_epoch_end = keep_predictions
    trainer = pl.Trainer(accelerator="auto", devices=1, precision=precision, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.test(model, datamodule=datamodule, verbose=False)
    return captured["preds"], captured["targets"]


def main():
    data_dir = _find_data_dir()
    cfg = load_run_config("configs/direction1/d1_full.yaml", 0, 1, ["train.epochs=50"], data_dir)
    with tempfile.TemporaryDirectory() as tmp:
        zs = run_zero_shot("icdr_clinical", tmp, data_dir, force=True, return_predictions=True)
    bf16 = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true"
    print(f"zero-shot evaluator (fp32): QWK {zs['metrics']['qwk']:.4f}")
    for precision in dict.fromkeys([bf16, "32-true"]):
        preds, targets = runner_predictions(cfg, precision)
        same_targets = np.array_equal(targets, zs["targets"])
        agree = float((preds == zs["preds"]).mean())
        differ = np.flatnonzero(preds != zs["preds"])
        print(f"Direction 1 runner ({precision}): QWK {cohen_kappa_score(targets, preds, weights='quadratic'):.4f}"
              f" | targets identical: {same_targets} | prediction agreement {agree:.4f}"
              f" | differing images {differ.tolist()[:20]}{' ...' if len(differ) > 20 else ''}")


if __name__ == "__main__":
    main()
