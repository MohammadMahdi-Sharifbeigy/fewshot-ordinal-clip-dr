"""Run one experiment, with a result cache shared by every notebook and branch.

Runs are stored under one folder (`<project>/results_shared_v2/`, next to `data/`),
keyed by a hash of the run's fully resolved config, not by its name:

    results_shared_v2/<key>/config.yaml            resolved config (once per key)
    results_shared_v2/<key>/names.txt              every name this config was run under
    results_shared_v2/<key>/CFP_<k>shot_s<seed>/   last_weights.ckpt, test_stats.json, run_info.json,
                                                   geometry.json; with validation also best.ckpt
                                                   and test_stats_oracle.json

Two notebooks that train the same configuration (e.g. "Ours (Full)" in the main
notebook and "Ours (master)" in a direction notebook) therefore share one run.
The key ignores only settings that do not change the result: where the data
lives, the number of loader workers, and k / seed (which name the sub-folder).

The key does not see the code. After changing model or training code in a way
that changes results, raise CACHE_VERSION so old runs are not reused.

Evaluation protocols. Every run trains for the full `train.epochs` budget with no
early stopping, then tests on the official held-out test split:

    Protocol A (main)    the last epoch -> test_stats.json. Training sees only the
                         k-shot support set.
    Protocol C (oracle)  only with `train.validate: true`: the epoch with the best
                         val_qwk on the large validation set -> test_stats_oracle.json.
                         A reference only: it selects with far more labels than k
                         ("oracle selection").

`train.validate` is false by default (configs/default.yaml): then no validation
runs at all (no validation loop, no sanity check, no best.ckpt), so the run does
not even read the validation set. With it true, validation runs every epoch only to
pick Protocol C's checkpoint; training and Protocol A are the same apart from the
random-number stream the validation loader draws from.

The validation set is the `*_query.txt` split file (every training image of the
patients that have no support image) or, with full data, the 20% patient holdout.
The file name is historical: in CLIP few-shot terms the query is the test set,
and this set is a validation set used only by Protocol C.

Runs of the earlier protocol (best checkpoint with early stopping on that
validation set, CACHE_VERSION 1) stay in `results_shared/` and are not mixed in.

`last.ckpt` is only needed to resume an interrupted run, so it is deleted once a
run has finished and been tested (pass keep_last_ckpt=True to keep it). Its weights
stay as `last_weights.ckpt` (Protocol A's model, no optimizer state). Before that,
run_info.json records what the checkpoints do not hold: wall-clock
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
from omegaconf import OmegaConf, open_dict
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
    """Seeds of one k: [1] for k = 0 (no training, nothing random), LOW_K_SEEDS for
    1 <= k <= 4, otherwise `seeds`."""
    if k_shot == 0:
        return [1]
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
    cfg = load_config(config_path, base + list(overrides))
    # train.validate "auto" (default): validate only at full data. Resolved here, before
    # anything reads or hashes the config, so the cache key sees the actual bool.
    if str(cfg.train.get("validate", "auto")).lower() == "auto":
        with open_dict(cfg):
            cfg.train.validate = k_shot == -1
    return cfg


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
              test_seconds, validate) -> dict:
    """What a finished run knows beyond its checkpoints: times, history and the state at its last epoch."""
    fitted = trainer.max_epochs > 0
    last_epoch = trainer.current_epoch - 1 if fitted else None
    best_epoch = best_state.get("epoch") if best_state else None
    size = lambda name: len(getattr(datamodule, name)) if getattr(datamodule, name, None) is not None else 0
    protocols = {"A": {"file": STATS_FILES["A"], "checkpoint": "last epoch", "epoch": last_epoch,
                       "uses_validation": False}}
    if validate:
        protocols["C"] = {"file": STATS_FILES["C"], "checkpoint": f"best {checkpoint.monitor} on the validation set",
                          "epoch": best_epoch if fitted else None, "uses_validation": True}
    return _plain({
        "cache_version": CACHE_VERSION,
        "validation_run": validate,
        "protocols": protocols,
        # support = training images; validation = the *_query.txt file (or the full-data
        # holdout), read only when validation runs (Protocol C); test = the official test split
        "images": {"support": size("support_dataset"), "validation": size("query_dataset") if validate else 0,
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
        "best_score": checkpoint.best_model_score if fitted and checkpoint is not None else None,
        "last_lr": [g["lr"] for g in trainer.optimizers[0].param_groups] if fitted and trainer.optimizers else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "precision": str(trainer.precision),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pytorch_lightning": pl.__version__},
        "history": recorder.history,
    })


def _main_protocol(saved_cfg, k_shot: int):
    """Which protocol a cached run reports under "main", or None if it does not count.

    Configs without train.validate (made before 2026-12-11, validation every epoch) never
    count. Full data counts only if it validated (Protocol C). Other k: Protocol A if the
    run did not validate; a config that validates at every k (a recipe variant or baseline
    retrained that way) reports C; k = 0 never validates, so it is A.
    """
    train = saved_cfg.get("train") or {}
    if "validate" not in train:
        return None
    validate = str(train.get("validate")).lower() == "true"
    if k_shot == -1:
        return "C" if validate else None
    return "C" if validate and k_shot != 0 else "A"


def cached_metrics(config_path, k_shot, seed, results_root, overrides=(), data_dir=None, protocol: str = "main"):
    """Metrics of a finished run, or None (never trains).

    protocol "main" (default): Protocol C at k = -1, A otherwise (see _main_protocol);
    "A": last epoch (test_stats.json); "C": best val_qwk checkpoint (test_stats_oracle.json).
    """
    cfg = load_run_config(config_path, k_shot, seed, overrides, data_dir)
    if protocol == "main":
        protocol = _main_protocol(cfg, k_shot)
        if protocol is None:
            return None
    stats = run_dir(results_root, cfg) / STATS_FILES[protocol]
    return json.load(open(stats)) if stats.exists() else None


def run_experiment(name: str, config_path: str, k_shot: int, seed: int, results_root,
                   overrides=(), data_dir=None, force_retrain: bool = False, keep_last_ckpt: bool = False,
                   protocol: str = "main") -> dict:
    """Train (or load from the shared cache) one run and return its test metrics under `protocol`.

    Trains the full `train.epochs` budget (no early stopping) and tests the last epoch
    (Protocol A, test_stats.json). With `train.validate: true` it also validates every
    epoch and tests the best val_qwk checkpoint (Protocol C, oracle, test_stats_oracle.json).
    After that, run_info.json is written and last.ckpt deleted (unless keep_last_ckpt).
    """
    from src.data.datamodule import FewShotDataModule
    from src.models.runner import FewShotOrdinalRunner

    cfg = load_run_config(config_path, k_shot, seed, overrides, data_dir)
    validate = bool(cfg.train.get("validate", False)) and k_shot != 0
    protocols = ["A", "C"] if validate else ["A"]
    if protocol == "main":
        protocol = "C" if validate else "A"
    if protocol not in protocols and k_shot != 0:
        raise ValueError(f"Protocol {protocol} needs train.validate=true; this run has no validation")
    out_dir = run_dir(results_root, cfg)
    _register(results_root, cfg, name)
    stats_paths = {p: out_dir / STATS_FILES[p] for p in protocols}
    if all(p.exists() for p in stats_paths.values()) and not force_retrain:
        return json.load(open(stats_paths.get(protocol, stats_paths["A"])))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-run prints (seed, parameter count, anchor weights) would break the progress bars
    with contextlib.redirect_stdout(io.StringIO()):
        pl.seed_everything(seed, workers=True, verbose=False)
        datamodule = FewShotDataModule(cfg)
        model = FewShotOrdinalRunner(cfg)

    # Protocol C's checkpoint (only with validation): best val_qwk on the validation set. It
    # never changes training: no early stopping, every run trains the full budget.
    # train.early_stopping_patience in the configs is no longer read.
    checkpoint = None
    if validate:
        checkpoint = ModelCheckpoint(dirpath=str(out_dir), filename="best",
                                     monitor=cfg.train.get("early_stopping_monitor", "val_qwk"),
                                     mode=cfg.train.get("early_stopping_mode", "max"),
                                     save_top_k=1, enable_version_counter=False)
    # save_last=True only refreshes last.ckpt when the best improves, so a resumed run restarted
    # from its best epoch. This callback writes the true last epoch after every epoch.
    last_checkpoint = ModelCheckpoint(dirpath=str(out_dir), filename="last", monitor=None, save_top_k=1,
                                      every_n_epochs=1, enable_version_counter=False)
    recorder = RunRecorder()
    callbacks = [c for c in (checkpoint, last_checkpoint) if c is not None] + [
        EpochBar(f"{name} | k={k_shot} seed={seed}", cfg.train.epochs), recorder]
    precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true"
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs if k_shot != 0 else 0,
        accelerator="auto", devices=1, precision=precision, gradient_clip_val=1.0,
        callbacks=callbacks, log_every_n_steps=1, enable_checkpointing=True, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        # Without validation the loop and Lightning's sanity check never run
        limit_val_batches=1.0 if validate else 0, num_sanity_val_steps=2 if validate else 0,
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
        # Protocol C (oracle, only with validation): the best val_qwk checkpoint
        if validate and checkpoint.best_model_path:
            best_state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_state["state_dict"])
            trainer.test(model, datamodule=datamodule, verbose=False)
            metrics["C"] = json_safe(model.latest_metrics)
        test_seconds = time.time() - t_test

    for p, path in stats_paths.items():
        with open(path, "w") as f:
            json.dump(metrics[p], f, indent=4)
    if geometry:
        with open(out_dir / "geometry.json", "w") as f:
            json.dump(json_safe(geometry), f, indent=2)
    # Everything last.ckpt holds beyond the saved weights (the optimizer state only serves
    # to resume) goes into run_info.json; then last.ckpt is no longer needed.
    info = _run_info(trainer, model, datamodule, recorder, checkpoint, best_state, resumed_from, started,
                     test_seconds, validate)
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
    return metrics.get(protocol, metrics["A"])


def find_runs(results_root, names, modality: str = "CFP", protocol: str = "main") -> pd.DataFrame:
    """Finished runs recorded under any of `names` (one row per k and seed), without training.

    protocol "main" (default): Protocol C at k = -1, A otherwise; runs whose config breaks
    that rule (or predates train.validate) are skipped (see _main_protocol). "A" reads
    test_stats.json (last epoch), "C" test_stats_oracle.json (best val checkpoint), wherever
    they exist. In the legacy results_shared/ only test_stats.json exists, and it holds the
    earlier protocol (best checkpoint with early stopping): read it with protocol "A", or
    with load_results(..., source="legacy").

    Reads names.txt of every cached config, so it also finds runs made from configs that
    do not exist on the current branch. A model's full-data and few-shot configs differ only
    in train.validate and are merged; if one name was used for genuinely different configs,
    only the most recently registered one (with its validate twin) is kept.
    """
    names = [names] if isinstance(names, str) else list(names)
    rows = []
    for name in names:
        keys = [p.parent for p in Path(results_root).glob("*/names.txt")
                if name in p.read_text(encoding="utf-8").splitlines()]
        if not keys:
            continue
        mtime = lambda d: (d / "names.txt").stat().st_mtime
        groups = {d: _group_id(d) for d in keys}
        newest = groups[max(keys, key=mtime)]
        if len(set(groups.values())) > 1:
            print(f"'{name}' was run with {len(set(groups.values()))} different configs; using the most recent one")
        group = {d: OmegaConf.load(d / "config.yaml") for d in keys if groups[d] == newest}
        if any("validate" in c.get("train", {}) for c in group.values()):   # skip pre-validate twins
            group = {d: c for d, c in group.items() if "validate" in c.get("train", {})}
        found = {}
        for key_dir in sorted(group, key=mtime):   # newest last wins
            saved = group[key_dir]
            for run in sorted(key_dir.glob(f"{modality}_*shot_s*")):
                k, seed = int(run.name.split("_")[1].replace("shot", "")), int(run.name.split("_s")[-1])
                used = _main_protocol(saved, k) if protocol == "main" else protocol
                stats = run / STATS_FILES[used] if used else None
                if stats is not None and stats.exists():
                    found[(k, seed)] = {"Variant": name, "k": k, "Seed": seed, "config_key": key_dir.name,
                                        "protocol": used, **json.load(open(stats))}
        rows += [found[ks] for ks in sorted(found)]
    return pd.DataFrame(rows)


def _group_id(key_dir) -> str:
    """Config identity without train.validate: a model's full-data (validated) and few-shot
    configs differ only there, so they belong to one group."""
    conf = OmegaConf.load(Path(key_dir) / "config.yaml")
    if "train" in conf and "validate" in conf.train:
        with open_dict(conf):
            conf.train.pop("validate")
    return config_key(conf)


_RESULT_COLUMNS = ["Model", "k", "Seed", "protocol", "config_key"]


def load_results(results_root, models: dict, protocol: str = "main", source: str = "v2",
                 zero_shot: bool = True, own_zero_shot=(), modality: str = "CFP") -> pd.DataFrame:
    """Tidy results (Model, k, Seed, protocol, config_key, metrics) of several models.

    models: display label -> names the runs may be recorded under.
    source "v2" (default): results_shared_v2/ with `protocol` ("main": C at k = -1, A
    otherwise); appends the shared zero-shot rows (protocol "ZS") when zero_shot is True.
    source "legacy": results_shared/ runs of the earlier protocol (best val_qwk checkpoint
    with early stopping), labelled "C-legacy"; their k = 0 (untrained model) is dropped.
    k = 0 rows of a model are kept only if its label is in `own_zero_shot` (models whose grade
    embeddings come from fixed text, i.e. the directions), seed 1 only: k = 0 has no training,
    so every seed gives the same model. Every other k = 0 is an untrained random prompt.
    """
    if source not in ("v2", "legacy"):
        raise ValueError(f"source must be 'v2' or 'legacy', got {source!r}")
    frames = []
    for label, names in models.items():
        if source == "legacy":
            df = find_runs(results_root, names, modality, protocol="A")
            if not df.empty:
                df = df[df["k"] != 0].assign(protocol="C-legacy")
        else:
            df = find_runs(results_root, names, modality, protocol=protocol)
            if not df.empty:
                keep_k0 = label in own_zero_shot
                df = df[(df["k"] != 0) | (keep_k0 & (df["Seed"] == 1))]
        if not df.empty:
            frames.append(df.drop(columns="Variant").assign(Model=label))
    if source == "v2" and zero_shot:
        from src.utils.zero_shot import load_zero_shot
        zs = load_zero_shot(results_root)
        if not zs.empty:
            frames.append(zs)
    if not frames:
        return pd.DataFrame(columns=_RESULT_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    return df[_RESULT_COLUMNS + [c for c in df.columns if c not in _RESULT_COLUMNS]]


def summary_table(df: pd.DataFrame, metric: str, std: bool = True) -> pd.DataFrame:
    """Model x k table of "mean ± std (n)" ("mean" for one run or a zero-shot row, "—" if none).

    Refuses rows of different protocols at the same k >= 1 (e.g. Protocol A next to
    C-legacy): those belong in separate tables.
    """
    shots = df[df["k"] >= 1]
    mixed = shots.groupby("k")["protocol"].nunique()
    if (mixed > 1).any():
        raise ValueError(f"Protocol A and C/C-legacy rows at the same k {sorted(mixed[mixed > 1].index)}: "
                         "show them in separate tables")
    cells = {}
    for (model, k), g in df.groupby(["Model", "k"]):
        v = g[metric].dropna()
        if v.empty:
            continue
        single = not std or len(v) == 1 or (g["protocol"] == "ZS").all()
        cells[(model, k)] = f"{v.mean():.3f}" if single else f"{v.mean():.3f} ± {v.std():.3f} ({len(v)})"
    table = pd.Series(cells, dtype=object).unstack()
    table = table.reindex(index=list(dict.fromkeys(df["Model"])), columns=sorted(table.columns))
    return table.fillna("—").rename_axis(index="Model", columns="k")


def refresh_index(results_root) -> pd.DataFrame:
    """Write <results_root>/index.csv: one row per cached config. Reads only; deletes nothing.

    status "current": the config has train.validate and belongs to the newest config group
    of one of its names; otherwise "superseded".
    """
    root = Path(results_root)
    keys = [p.parent for p in root.glob("*/names.txt")]
    mtime = lambda d: (d / "names.txt").stat().st_mtime
    groups = {d: _group_id(d) for d in keys}
    by_name = {}
    for d in keys:
        for n in (d / "names.txt").read_text(encoding="utf-8").splitlines():
            if n:
                by_name.setdefault(n, []).append(d)
    current = {groups[max(ds, key=mtime)] for ds in by_name.values()}
    rows = []
    for d in sorted(keys, key=mtime):
        conf = OmegaConf.load(d / "config.yaml")
        has_validate = OmegaConf.select(conf, "train.validate") is not None
        runs, oracle = {}, {}
        for r in d.glob("*_*shot_s*"):
            k = int(r.name.split("_")[1].replace("shot", ""))
            runs[k] = runs.get(k, 0) + (r / STATS_FILES["A"]).exists()
            oracle[k] = oracle.get(k, 0) + (r / STATS_FILES["C"]).exists()
        rows.append({
            "config_key": d.name,
            "names": "; ".join(n for n in (d / "names.txt").read_text(encoding="utf-8").splitlines() if n),
            "validate": OmegaConf.select(conf, "train.validate") if has_validate else "absent",
            "optimizer": OmegaConf.select(conf, "train.optimizer"),
            "weight_decay": OmegaConf.select(conf, "train.weight_decay"),
            "full_finetune": OmegaConf.select(conf, "model.image_encoder.full_finetune"),
            "epochs": OmegaConf.select(conf, "train.epochs"),
            "runs_by_k": json.dumps({k: n for k, n in sorted(runs.items()) if n}),
            "oracle_by_k": json.dumps({k: n for k, n in sorted(oracle.items()) if n}),
            "status": "current" if has_validate and groups[d] in current else "superseded",
            "last_modified": datetime.fromtimestamp(mtime(d)).isoformat(timespec="seconds"),
        })
    index = pd.DataFrame(rows)
    index.to_csv(root / "index.csv", index=False)
    return index
