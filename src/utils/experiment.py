"""Run one experiment, with a result cache shared by every notebook and branch.

Runs are stored under one folder (`<project>/results_shared_v2/`, next to `data/`),
keyed by a hash of the run's fully resolved config, not by its name:

    results_shared_v2/<key>/config.yaml            resolved config (once per key)
    results_shared_v2/<key>/names.txt              every name this config was run under
    results_shared_v2/<key>/CFP_<k>shot_s<seed>/   best.ckpt, last_weights.ckpt, test_stats.json, test_stats_oracle.json,
                                                   run_info.json, geometry.json

Two notebooks that train the same configuration (e.g. "Ours (Full)" in the main
notebook and "Ours (master)" in a direction notebook) therefore share one run.
The key ignores only settings that do not change the result: where the data
lives, the number of loader workers, and k / seed (which name the sub-folder).

The key does not see the code. After changing model or training code in a way
that changes results, raise CACHE_VERSION so old runs are not reused.

Evaluation protocols. Every run trains for the full `train.epochs` budget with no
early stopping, then tests two checkpoints on the official held-out test split:

    Protocol A (main)    the last epoch -> test_stats.json. Training sees only the
                         k-shot support set; the validation set is never used.
    Protocol C (oracle)  the epoch with the best val_qwk on the large validation set
                         -> test_stats_oracle.json. A reference only: it selects with
                         far more labels than k ("oracle selection").

The validation set is the `*_query.txt` split file (every training image of the
patients that have no support image) or, with full data, the 20% patient holdout.
The file name is historical: in CLIP few-shot terms the query is the test set,
and this set is a validation set used only by Protocol C.

Runs of the earlier protocol (best checkpoint with early stopping on that
validation set, CACHE_VERSION 1) stay in `results_shared/` and are not mixed in.

`last.ckpt` is only needed to resume an interrupted run, so it is deleted once a
run has finished and both protocols are tested (pass keep_last_ckpt=True to keep
it). Its weights stay as `last_weights.ckpt` (Protocol A's model, no optimizer
state). Before that, run_info.json records what best.ckpt does not hold: wall-clock
times, the per-epoch history (losses, validation metrics, learning rate,
seconds), the final epoch and step and the final learning rate.
"""
import contextlib
import hashlib
import io
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from tqdm.auto import tqdm

# 2: full epoch budget without early stopping, test of the last and the best-val checkpoint
CACHE_VERSION = 2
SHARED_DIR = "results_shared_v2"        # runs of CACHE_VERSION 2
LEGACY_SHARED_DIR = "results_shared"    # runs of CACHE_VERSION 1 (best checkpoint, early stopping)

# Test metrics of each protocol, one file per run
STATS_FILES = {"A": "test_stats.json",          # last epoch, no validation (main)
               "C": "test_stats_oracle.json"}   # best val_qwk on the large validation set (oracle)
# Weights of Protocol A's model (last epoch); Protocol C's model is best.ckpt
LAST_WEIGHTS_FILE = "last_weights.ckpt"

# k <= 4 gets five seeds: the variance between seeds is largest there
LOW_K_SEEDS = [1, 2, 3, 4, 5]

# Settings that never change a run's result (k and seed name the sub-folder)
_IGNORED_KEYS = {"manifest", "splits_dir", "num_workers", "k_shot", "seed"}


def seeds_for(k_shot: int, seeds=(1, 2, 3)) -> list[int]:
    """Seeds of one k: LOW_K_SEEDS for 1 <= k <= 4, otherwise `seeds`."""
    return list(LOW_K_SEEDS) if 1 <= k_shot <= 4 else list(seeds)


def find_shared_results(start: Path, dataset: str = "DeepDRiD", legacy: bool = False) -> Path:
    """`<project>/results_shared_v2` of the first folder at or above `start` that holds data/<dataset>.

    legacy=True returns `<project>/results_shared`, the runs of the earlier protocol.
    """
    start = Path(start).resolve()
    for base in [start, *start.parents]:
        if (base / "data" / dataset / "CFP_manifest.csv").exists():
            return base / (LEGACY_SHARED_DIR if legacy else SHARED_DIR)
    raise FileNotFoundError(f"No data/{dataset}/CFP_manifest.csv at or above {start}")


def load_run_config(config_path: str, k_shot: int, seed: int, overrides=(), data_dir=None):
    """Resolved config of one run. `data_dir` (absolute data/<dataset> folder) is for worktrees without data/."""
    from scripts.train import load_config

    base = [f"data.k_shot={k_shot}", f"data.seed={seed}"]
    if data_dir is not None:
        data_dir = Path(data_dir)
        base += [f"data.manifest={(data_dir / 'CFP_manifest.csv').as_posix()}",
                 f"data.splits_dir={(data_dir / 'splits').as_posix()}"]
    return load_config(config_path, base + list(overrides))


def config_key(cfg) -> str:
    """Hash of everything in the resolved config that can change the result."""
    data = OmegaConf.to_container(cfg, resolve=True)
    data["data"] = {k: v for k, v in data.get("data", {}).items() if k not in _IGNORED_KEYS}
    text = f"cache-v{CACHE_VERSION}\n" + json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def run_dir(results_root, cfg) -> Path:
    return Path(results_root) / config_key(cfg) / f"{cfg.data.modality}_{cfg.data.k_shot}shot_s{cfg.data.seed}"


def json_safe(value):
    """Metric values for JSON: numbers become floats, lists (e.g. confusion matrix) are kept."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, int)):
        return value
    return float(value)


def _register(results_root, cfg, name: str) -> None:
    key_dir = Path(results_root) / config_key(cfg)
    key_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = key_dir / "config.yaml"
    if not cfg_file.exists():
        OmegaConf.save(cfg, cfg_file)
    names_file = key_dir / "names.txt"
    names = names_file.read_text(encoding="utf-8").splitlines() if names_file.exists() else []
    if name not in names:
        with open(names_file, "a", encoding="utf-8") as f:
            f.write(name + "\n")


class EpochBar(pl.Callback):
    """Plain tqdm bars for one run: one tick per epoch (loss / val QWK / best val QWK),
    and below it one tick per batch of the current epoch (training, then validation)."""

    def __init__(self, desc: str, total: int):
        self.desc, self.total, self.bar, self.best, self.batch_bar = desc, total, None, None, None

    def on_train_start(self, trainer, pl_module):
        # A resumed run starts from the checkpoint's epoch and best score
        score = trainer.checkpoint_callback.best_model_score if trainer.checkpoint_callback else None
        self.best = float(score) if score is not None else None
        self.bar = tqdm(total=self.total, initial=trainer.current_epoch, desc=self.desc,
                        leave=False, unit="epoch", dynamic_ncols=True)

    def on_train_epoch_start(self, trainer, pl_module):
        n_val = sum(trainer.num_val_batches) if trainer.num_val_batches else 0
        self.batch_bar = tqdm(total=trainer.num_training_batches + n_val, desc=f"  epoch {trainer.current_epoch + 1}",
                              leave=False, unit="batch", dynamic_ncols=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.batch_bar is not None:
            self.batch_bar.set_postfix_str("train", refresh=False)
            self.batch_bar.update(1)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # Skip Lightning's sanity check, which runs before the first epoch
        if self.batch_bar is not None and not trainer.sanity_checking:
            self.batch_bar.set_postfix_str("val", refresh=False)
            self.batch_bar.update(1)

    def on_train_epoch_end(self, trainer, pl_module):
        # Lightning runs ModelCheckpoint after other callbacks, so track the best here
        m = trainer.callback_metrics
        post = {key: f"{float(m[src]):.3f}" for key, src in (("loss", "train_loss"), ("val_qwk", "val_qwk")) if src in m}
        if "val_qwk" in m:
            self.best = max(self.best if self.best is not None else -1.0, float(m["val_qwk"]))
        if self.best is not None:
            post["best"] = f"{self.best:.3f}"
        self.bar.set_postfix(post, refresh=False)
        self.bar.update(1)
        if self.batch_bar is not None:
            self.batch_bar.close()
            self.batch_bar = None

    def on_train_end(self, trainer, pl_module):
        for bar in (self.batch_bar, self.bar):
            if bar is not None:
                bar.close()


def _plain(value):
    """Tensors, numpy numbers and containers as plain JSON values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            return value.tolist()
    return str(value)


class RunRecorder(pl.Callback):
    """Wall-clock times and per-epoch history of one run (written to run_info.json).

    `seconds` of an epoch covers its training and its validation.
    """

    def __init__(self):
        self.history, self.fit_seconds, self._fit_start, self._epoch_start = [], 0.0, None, None

    def on_fit_start(self, trainer, pl_module):
        self._fit_start = time.time()

    def on_fit_end(self, trainer, pl_module):
        if self._fit_start is not None:
            self.fit_seconds = time.time() - self._fit_start

    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_start = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        row = {"epoch": trainer.current_epoch, "seconds": round(time.time() - self._epoch_start, 3)}
        for key, value in trainer.callback_metrics.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
        if trainer.optimizers:
            row["lr"] = float(trainer.optimizers[0].param_groups[0]["lr"])
        self.history.append(row)


def _run_info(trainer, model, datamodule, recorder, checkpoint, best_state, resumed_from, started,
              test_seconds) -> dict:
    """What a finished run knows beyond best.ckpt: times, history and the state at its last epoch."""
    fitted = trainer.max_epochs > 0
    last_epoch = trainer.current_epoch - 1 if fitted else None
    best_epoch = best_state.get("epoch") if best_state else None
    size = lambda name: len(getattr(datamodule, name)) if getattr(datamodule, name, None) is not None else 0
    return _plain({
        "cache_version": CACHE_VERSION,
        "protocols": {
            "A": {"file": STATS_FILES["A"], "checkpoint": "last epoch", "epoch": last_epoch,
                  "uses_validation": False},
            "C": {"file": STATS_FILES["C"], "checkpoint": f"best {checkpoint.monitor} on the validation set",
                  "epoch": best_epoch if fitted else None, "uses_validation": True},
        },
        # support = training images; validation = the *_query.txt file (or the full-data
        # holdout), used only by Protocol C; test = the official held-out test split
        "images": {"support": size("support_dataset"), "validation": size("query_dataset"),
                   "test": size("test_dataset")},
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "fit_seconds": round(recorder.fit_seconds, 1),
        "test_seconds": round(test_seconds, 1),
        "mean_epoch_seconds": (round(sum(r["seconds"] for r in recorder.history) / len(recorder.history), 2)
                               if recorder.history else None),
        "resumed_from_epoch": resumed_from,
        "max_epochs": trainer.max_epochs,
        "last_epoch": last_epoch,
        "last_global_step": trainer.global_step,
        "best_epoch": best_epoch,
        "best_global_step": best_state.get("global_step") if best_state else None,
        "best_score": checkpoint.best_model_score if fitted else None,
        "last_lr": [g["lr"] for g in trainer.optimizers[0].param_groups] if fitted and trainer.optimizers else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "precision": str(trainer.precision),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pytorch_lightning": pl.__version__},
        "history": recorder.history,
    })


def cached_metrics(config_path, k_shot, seed, results_root, overrides=(), data_dir=None, protocol: str = "A"):
    """Metrics of a finished run under `protocol` ("A" last epoch, "C" oracle), or None (never trains)."""
    cfg = load_run_config(config_path, k_shot, seed, overrides, data_dir)
    stats = run_dir(results_root, cfg) / STATS_FILES[protocol]
    return json.load(open(stats)) if stats.exists() else None


def run_experiment(name: str, config_path: str, k_shot: int, seed: int, results_root,
                   overrides=(), data_dir=None, force_retrain: bool = False, keep_last_ckpt: bool = False,
                   protocol: str = "A") -> dict:
    """Train (or load from the shared cache) one run and return its test metrics under `protocol`.

    Trains the full `train.epochs` budget (no early stopping) and tests both the last epoch
    (Protocol A, test_stats.json) and the best val_qwk checkpoint (Protocol C, oracle,
    test_stats_oracle.json). After that, run_info.json is written and last.ckpt deleted
    (unless keep_last_ckpt).
    """
    from src.data.datamodule import FewShotDataModule
    from src.models.runner import FewShotOrdinalRunner

    cfg = load_run_config(config_path, k_shot, seed, overrides, data_dir)
    out_dir = run_dir(results_root, cfg)
    _register(results_root, cfg, name)
    stats_paths = {p: out_dir / f for p, f in STATS_FILES.items()}
    if all(p.exists() for p in stats_paths.values()) and not force_retrain:
        return json.load(open(stats_paths[protocol]))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-run prints (seed, parameter count, anchor weights) would break the progress bars
    with contextlib.redirect_stdout(io.StringIO()):
        pl.seed_everything(seed, workers=True, verbose=False)
        datamodule = FewShotDataModule(cfg)
        model = FewShotOrdinalRunner(cfg)

    # Protocol C's checkpoint: best val_qwk on the validation set. The validation set only
    # picks this checkpoint; it never changes training (no early stopping, so every run
    # trains the full budget and Protocol A's last epoch does not depend on it).
    # train.early_stopping_patience in the configs is no longer read.
    monitor = cfg.train.get("early_stopping_monitor", "val_qwk")
    mode = cfg.train.get("early_stopping_mode", "max")
    checkpoint = ModelCheckpoint(dirpath=str(out_dir), filename="best", monitor=monitor, mode=mode,
                                 save_top_k=1, enable_version_counter=False)
    # save_last=True only refreshes last.ckpt when the best improves, so a resumed run restarted
    # from its best epoch. This callback writes the true last epoch after every epoch.
    last_checkpoint = ModelCheckpoint(dirpath=str(out_dir), filename="last", monitor=None, save_top_k=1,
                                      every_n_epochs=1, enable_version_counter=False)
    recorder = RunRecorder()
    callbacks = [checkpoint, last_checkpoint, EpochBar(f"{name} | k={k_shot} seed={seed}", cfg.train.epochs),
                 recorder]
    precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true"
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs if k_shot != 0 else 0,
        accelerator="auto", devices=1, precision=precision, gradient_clip_val=1.0,
        callbacks=callbacks, log_every_n_steps=1, enable_checkpointing=True, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
    )

    geometry = []
    started = datetime.now()
    last_ckpt = out_dir / "last.ckpt"
    resumed_from, best_state = None, None
    with contextlib.redirect_stdout(io.StringIO()):
        if k_shot != 0:
            if last_ckpt.exists():
                resumed_from = torch.load(last_ckpt, map_location="cpu", weights_only=False).get("epoch")
            trainer.fit(model, datamodule=datamodule,
                        ckpt_path=str(last_ckpt) if last_ckpt.exists() else None, weights_only=False)
            geometry = list(getattr(model, "geometry_history", []))
        t_test = time.time()
        # Protocol A: the model as training left it, i.e. the last epoch (k = 0: untrained)
        trainer.test(model, datamodule=datamodule, verbose=False)
        metrics = {"A": json_safe(model.latest_metrics)}
        # Protocol C (oracle): the checkpoint with the best val_qwk on the validation set
        if k_shot != 0 and checkpoint.best_model_path:
            best_state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_state["state_dict"])
            trainer.test(model, datamodule=datamodule, verbose=False)
            metrics["C"] = json_safe(model.latest_metrics)
        else:
            metrics["C"] = metrics["A"]   # zero-shot: nothing to select
        test_seconds = time.time() - t_test

    for p, path in stats_paths.items():
        with open(path, "w") as f:
            json.dump(metrics[p], f, indent=4)
    if geometry:
        with open(out_dir / "geometry.json", "w") as f:
            json.dump(json_safe(geometry), f, indent=2)
    # Everything last.ckpt holds beyond best.ckpt (except its weights and optimizer state, which
    # only serve to resume) goes into run_info.json; then last.ckpt is no longer needed.
    info = _run_info(trainer, model, datamodule, recorder, checkpoint, best_state, resumed_from, started,
                     test_seconds)
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=2)
    if last_ckpt.exists():
        # Protocol A's model: the last epoch's weights, without the optimizer state that only
        # serves to resume (same layout as best.ckpt: state_dict, epoch, global_step)
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        torch.save({k: state[k] for k in ("state_dict", "epoch", "global_step") if k in state},
                   out_dir / LAST_WEIGHTS_FILE)
        del state
        if not keep_last_ckpt:
            last_ckpt.unlink()
    return metrics[protocol]


def find_runs(results_root, names, modality: str = "CFP", protocol: str = "A") -> pd.DataFrame:
    """Finished runs recorded under any of `names` (one row per k and seed), without training.

    protocol "A" reads test_stats.json (last epoch), "C" test_stats_oracle.json (best val
    checkpoint). In the legacy results_shared/ only test_stats.json exists, and it holds
    the earlier protocol (best checkpoint with early stopping).

    Reads names.txt of every cached config, so it also finds runs made from
    configs that do not exist on the current branch. If one name was used for
    several configs, only the most recently registered config is kept.
    """
    names = [names] if isinstance(names, str) else list(names)
    rows = []
    for name in names:
        keys = [p.parent for p in Path(results_root).glob("*/names.txt")
                if name in p.read_text(encoding="utf-8").splitlines()]
        if not keys:
            continue
        if len(keys) > 1:
            print(f"'{name}' was run with {len(keys)} different configs; using the most recent one")
        key_dir = max(keys, key=lambda p: (p / "names.txt").stat().st_mtime)
        for stats in sorted(key_dir.glob(f"{modality}_*shot_s*/{STATS_FILES[protocol]}")):
            k, seed = stats.parent.name.split("_")[1].replace("shot", ""), stats.parent.name.split("_s")[-1]
            rows.append({"Variant": name, "k": int(k), "Seed": int(seed), "config_key": key_dir.name,
                         **json.load(open(stats))})
    return pd.DataFrame(rows)
