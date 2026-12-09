"""Bring finished runs of the shared cache in line with the current checkpoint policy.

For every finished run (test_stats.json present) that still has last.ckpt, write
run_info.json with what last.ckpt and best.ckpt hold beyond the test metrics, then
delete last.ckpt. Runs without test_stats.json keep last.ckpt so they can resume.

These runs were trained before run_info.json existed, so it is marked
"backfilled": it has no per-epoch history and no measured wall-clock times, only
the files' timestamps (a run copied from another machine shows the copy time).

Usage:
    python scripts/compact_runs.py [results_root ...]           # dry run: list what would change
    python scripts/compact_runs.py --apply [results_root ...]   # write run_info.json, delete last.ckpt
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.experiment import _plain  # noqa: E402


def _stamp(path: Path, created: bool = False):
    if not path.exists():
        return None
    st = path.stat()
    return datetime.fromtimestamp(st.st_ctime if created else st.st_mtime).isoformat(timespec="seconds")


def _early_stopping(ckpt: dict):
    for key, state in ckpt.get("callbacks", {}).items():
        if key.startswith("EarlyStopping"):
            return state
    return None


def backfill_info(run: Path) -> dict:
    last = torch.load(run / "last.ckpt", map_location="cpu", weights_only=False)
    best = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False) if (run / "best.ckpt").exists() else {}
    cfg_file = run.parent / "config.yaml"
    max_epochs = OmegaConf.load(cfg_file).train.epochs if cfg_file.exists() else None
    es = _early_stopping(last) or {}
    ckpt_cb = next((s for k, s in last.get("callbacks", {}).items() if k.startswith("ModelCheckpoint")), {})
    scheds = last.get("lr_schedulers") or []
    # Runs trained before the separate last-epoch checkpoint: last.ckpt was refreshed only when the best
    # score improved, so when it matches best.ckpt it does not describe the final epoch.
    same_as_best = last.get("epoch") == best.get("epoch")
    last_state = {"last_epoch": last.get("epoch"), "last_global_step": last.get("global_step"),
                  "stopped_early": bool(es.get("stopped_epoch", 0)),
                  "early_stopping": {k: es.get(k) for k in ("patience", "wait_count", "stopped_epoch", "best_score")}
                  if es else None,
                  "last_lr": scheds[0].get("_last_lr") if scheds else None}
    return _plain({
        "source": "backfilled from last.ckpt and best.ckpt; no per-epoch history or measured times",
        "file_times": {"run_folder_created": _stamp(run, created=True), "best_ckpt_saved": _stamp(run / "best.ckpt"),
                       "last_ckpt_saved": _stamp(run / "last.ckpt"), "test_stats_saved": _stamp(run / "test_stats.json")},
        "max_epochs": max_epochs,
        **({k: None for k in last_state} if same_as_best else last_state),
        **({"state_at_best_epoch": last_state,
            "note": "last.ckpt held the best epoch (Lightning save_last), so the final epoch was never saved."}
           if same_as_best else {}),
        "best_epoch": best.get("epoch"),
        "best_global_step": best.get("global_step"),
        "best_score": ckpt_cb.get("best_model_score"),
        "pytorch_lightning": last.get("pytorch-lightning_version"),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", default=["results_shared"])
    ap.add_argument("--apply", action="store_true", help="write run_info.json and delete last.ckpt")
    args = ap.parse_args()

    done, kept, freed = 0, [], 0
    for root in args.roots:
        for last in sorted(Path(root).glob("*/*/last.ckpt")):
            run = last.parent
            if not (run / "test_stats.json").exists():
                kept.append(run)
                continue
            size = last.stat().st_size
            if args.apply:
                info_file = run / "run_info.json"
                if not info_file.exists():
                    info = backfill_info(run)
                    tmp = info_file.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
                    tmp.replace(info_file)
                last.unlink()
            done += 1
            freed += size
            print(f"{'compacted' if args.apply else 'would compact'}: {run}  ({size / 1e9:.2f} GB)", flush=True)
    for run in kept:
        print(f"kept (unfinished, needed to resume): {run}")
    print(f"{done} runs, {freed / 1e9:.1f} GB {'freed' if args.apply else 'would be freed'}; {len(kept)} unfinished kept")


if __name__ == "__main__":
    main()
