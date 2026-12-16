# Zero-shot Reference and Full-Data Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shared deterministic "Zero-shot CLIP RN50" rows, validation only at full data (k = −1), one results loader with the right protocol per k, a results index, and all five notebooks reporting by these rules (recipe and baselines from legacy Protocol C runs, in their own tables).

**Architecture:** New `src/utils/grade_prompts.py` (texts) and `src/utils/zero_shot.py` (frozen-CLIP evaluator and `load_zero_shot`); `compute_metrics` moves into `src/utils/ordinal_metrics.py`; `src/utils/experiment.py` gains `train.validate: auto` resolution, the "main" protocol, grouped `find_runs`, `load_results`, `summary_table`, `refresh_index`. The same `src/utils/` files and the `default.yaml` change are copied to the three direction worktrees. Notebooks are edited by scripted JSON edits that keep cell ids and outputs.

**Tech Stack:** Python 3.13 (`env/Scripts/python.exe`), PyTorch 2.8, PyTorch Lightning 2.6, OpenAI `clip`, OmegaConf, pandas, pytest 9.1.

**Spec:** `plans/specs/2026-12-16-zero-shot-and-full-data-protocol-design.md` (approved 2026-12-16).

## Global Constraints

- Checkouts: master `Workspace/`; worktrees `.claude/worktrees/direction{1,2,3}` (Python: `../../../env/Scripts/python.exe` from a worktree root).
- Cache key = `config_key(cfg)`, `CACHE_VERSION = 2`, root `results_shared_v2/`. k ≥ 1 keys must not change.
- `results_shared/` is legacy and read-only (files have the read-only attribute). Never write or delete there.
- Nothing under `results_shared_v2/` is deleted or rewritten, except new files in `results_shared_v2/zero_shot/` and `results_shared_v2/index.csv`.
- No training is launched by the implementer. Allowed: CPU/GPU evaluation with no training (zero-shot evaluator, the Direction 1 k = 0 cross-check, in memory only).
- Zero-shot prompt sets, exactly: `clip_template`, `icdr_clinical`, `icdr_ensemble`. Shared figure line: `icdr_ensemble`.
- Zero-shot model label format: `Zero-shot CLIP RN50 (<prompt_set>)`.
- Protocol labels in loaded rows: `"A"`, `"C"`, `"C-legacy"`, `"ZS"`.
- `seeds_for(k)`: k = 0 → `[1]`; 1 ≤ k ≤ 4 → `[1, 2, 3, 4, 5]`; otherwise `[1, 2, 3]`.
- Notebooks: check that VS Code is closed (no `Code` process) before writing a notebook; keep cell ids; keep outputs of cells you do not change.
- Git: commit only when the user says so; never push without asking; no Claude attribution in messages. Git in the worktrees needs `safe.directory` (user's global config): ask before running `git config`.
- Do not touch `docs/`, training code (`src/models/`, `src/data/`, `scripts/train.py`) or splits.

## Review Focus

1. A model with runs only in a pre-`validate` v2 config (e.g. Ours (Full) key `6d8e33902f16`) or only k = −1 without validation (`729c9321cd2f` at k = −1): it must be absent at that k, not shown under the wrong protocol. → tests in Task 4.
2. A notebook table that contains baselines (legacy) and Ours (v2) at k ≥ 1: `summary_table` must raise, not print a mixed table. → test in Task 5.
3. A name registered under two configs that differ in something other than `train.validate` (a real config change): only the newest group is used, never a merge of both. → test in Task 4.
4. Zero-shot evaluated twice in a row (fresh model each time): identical predictions and metrics (fp32, no autocast, deterministic cuDNN). → test in Task 6.
5. An explicit `train.validate: false` at k = −1 (or `true` at k ≥ 1) passed by a notebook must be kept, not overwritten by `auto`. → test in Task 3.

---

### Task 1: Grade prompt texts in one module

**Files:**
- Create: `src/utils/grade_prompts.py`
- Test: `tests/test_grade_prompts.py`

**Interfaces:**
- Produces: `GRADE_NAMES: list[str]` (5), `ICDR_CLINICAL: list[str]` (5), `ICDR_ENSEMBLE: list[list[str]]` (5×5), `ZERO_SHOT_PROMPT_SETS: dict[str, list[list[str]]]` with keys `clip_template` (`[[f"a photo of a {n}."] for n in GRADE_NAMES]`), `icdr_clinical` (`[[s] for s in ICDR_CLINICAL]`), `icdr_ensemble` (`ICDR_ENSEMBLE`).

- [ ] **Step 1: Write the failing test** `tests/test_grade_prompts.py`:
  - `test_prompt_sets_shape`: keys are exactly the three sets; each has 5 grades; `icdr_ensemble` has 5 sentences per grade; `clip_template[2] == ["a photo of a moderate non-proliferative diabetic retinopathy."]`.
  - `test_texts_match_direction_prompt_learners`: load the branch modules `src/models/prompt_learner/ordinal_geometry.py` and `text_lora_prototypes.py` — import them if `src.models.prompt_learner.text_lora_prototypes` is importable (inside a worktree), else read them from `.claude/worktrees/direction3/src/models/prompt_learner/` via `importlib.util.spec_from_file_location` with the package path on `sys.path`; skip if neither exists. Assert `GRADE_NAMES`, `ICDR_ENSEMBLE` equal, and `ICDR_CLINICAL == GRADE_PROMPTS["icdr_clinical"]`.
- [ ] **Step 2: Run** `env/Scripts/python.exe -m pytest tests/test_grade_prompts.py -v` → FAIL (module missing).
- [ ] **Step 3: Create `src/utils/grade_prompts.py`** with the texts copied verbatim from `.claude/worktrees/direction3/src/models/prompt_learner/text_lora_prototypes.py` (`GRADE_NAMES`, `ICDR_ENSEMBLE`) and `ordinal_geometry.py` (`GRADE_PROMPTS["icdr_clinical"]` → `ICDR_CLINICAL`). Module docstring: source files and that the branch prompt learners keep their own copies (tested equal).
- [ ] **Step 4: Run** the test → PASS.

### Task 2: One metric function

**Files:**
- Modify: `src/utils/ordinal_metrics.py` (add function at end)
- Test: `tests/test_ordinal_metrics.py` (add tests)

**Interfaces:**
- Produces: `compute_metrics(targets: np.ndarray, preds: np.ndarray, probs: np.ndarray, num_ranks: int) -> dict` returning exactly the keys of the runner's `latest_metrics`: `qwk, mae, f1, auc, acc, los, nll, brier` plus every key of `ordinal_shape_metrics(...)` (incl. `confusion_matrix`).

- [ ] **Step 1: Write the failing test** `test_compute_metrics_matches_runner`: with `rng = np.random.default_rng(0)`, 200 samples, K = 5, random `probs` (softmax of normal logits), `preds = probs.argmax(1)`, random targets. Reference = `FewShotOrdinalRunner._shared_eval_epoch_end(fake, "test")` called unbound with `fake = SimpleNamespace(val_preds=[torch.tensor(preds)], val_targets=[torch.tensor(targets)], val_probs=[torch.tensor(probs)], num_ranks=5, log=lambda *a, **k: None)`, then read `fake.latest_metrics`. Assert same keys and `np.allclose` for every scalar, equal `confusion_matrix`.
- [ ] **Step 2: Run** `env/Scripts/python.exe -m pytest tests/test_ordinal_metrics.py -v` → new test FAILs.
- [ ] **Step 3: Implement `compute_metrics`** by moving the runner's computation verbatim (qwk, mae, macro f1, acc, auc with the same `ValueError → 0.0` fallback and binary branch, LOS, `ordinal_shape_metrics`, nll with `np.clip(p_true, 1e-12, None)`, brier). Runners stay unchanged.
- [ ] **Step 4: Run** → PASS.

### Task 3: `train.validate: auto` and seeds at k = 0

**Files:**
- Modify: `configs/default.yaml` (`validate: false` → `validate: auto`, comment updated)
- Modify: `src/utils/experiment.py` (`load_run_config`, `seeds_for`, module docstring)
- Test: `tests/test_experiment_cache.py` (add tests)

**Interfaces:**
- Produces: `load_run_config(config_path, k_shot, seed, overrides=(), data_dir=None)` returns a config whose `train.validate` is a bool: `auto` (or missing) → `k_shot == -1`; explicit `true`/`false` kept. `seeds_for(0) == [1]`.

- [ ] **Step 1: Write failing tests:**
  - `test_validate_auto_resolves_by_k`: `configs/deepdrid_cfp.yaml` → `train.validate is True` at k = −1, `False` at k = 0, 1, 32.
  - `test_explicit_validate_wins`: override `train.validate=false` at k = −1 → False; `train.validate=true` at k = 4 → True.
  - `test_auto_keeps_k_shot_keys`: for k in (1, 4, 32): key with default == key with override `train.validate=false`; at k = −1 key with default == key with `train.validate=true`.
  - `test_seeds_for_zero_shot`: `seeds_for(0) == [1]`, `seeds_for(4) == [1,2,3,4,5]`, `seeds_for(-1) == [1,2,3]`.
- [ ] **Step 2: Run** `env/Scripts/python.exe -m pytest tests/test_experiment_cache.py -v` → new tests FAIL.
- [ ] **Step 3: Implement** in `load_run_config`: after `load_config`, if `cfg.train.get("validate", "auto")` is the string `"auto"`, set it to `k_shot == -1` (OmegaConf `open_dict` if struct). `seeds_for`: `[1]` when `k_shot == 0`. Update docstrings (validation default per k).
- [ ] **Step 4: Run** → PASS; also run the whole file (existing key tests must still pass).
- [ ] **Step 5: Verify keys on real configs** (script, no training): for `configs/deepdrid_cfp.yaml` with `train.epochs=50` the k ≥ 1 key is `729c9321cd2f`; for the Direction 3 worktree config `configs/direction3/d3_full.yaml` (run from that worktree after Task 8) the k = −1 key equals `8dd35dd0054e` (its `+V` key) and k ≥ 1 keys equal `97851d893b89`.

### Task 4: "main" protocol and grouped `find_runs`

**Files:**
- Modify: `src/utils/experiment.py` (`STATS_FILES` use, `find_runs`, `cached_metrics`, `run_experiment`)
- Test: `tests/test_results_loading.py` (new)

**Interfaces:**
- Consumes: Task 3 resolution.
- Produces:
  - `find_runs(results_root, names, modality="CFP", protocol="main") -> pd.DataFrame` with columns `Variant, k, Seed, config_key, protocol` + metrics. `protocol` ∈ `"A"`, `"C"`, `"main"`.
  - `cached_metrics(..., protocol="main")`, `run_experiment(..., protocol="main")`: return the file the rule below names for that run.
  - Helper `_main_protocol(saved_cfg: DictConfig, k: int) -> str | None` (returns `"A"`, `"C"` or `None` = excluded).

Rule under "main" for one cached run (its saved `config.yaml` and k):
- config has no `train.validate` → `None` (excluded);
- k = −1: `"C"` if `train.validate` is true (reads `test_stats_oracle.json`), else `None`;
- k ≥ 0: `"A"` if `train.validate` is false (reads `test_stats.json`); `"C"` if it is true (a config retrained with validation at every k, e.g. a recipe variant or baseline later; reads `test_stats_oracle.json`; at k = 0 such a config has no oracle file → `"A"` from `test_stats.json`).
Explicit `"A"` / `"C"` keep today's meaning (read that file wherever it exists).

Grouping in `find_runs`: for each name, collect keys whose `names.txt` lists it; group keys by `config_key` of their saved config with `train.validate` removed (`OmegaConf.load`, drop the field, hash with the same function); pick the group containing the most recently modified `names.txt`; within it apply the rule; if two keys give the same (k, Seed) keep the newer key.

- [ ] **Step 1: Write failing tests** in `tests/test_results_loading.py` with a fixture `make_run(root, cfg_dict, names, k, seed, a=None, c=None)` that writes `config.yaml`, appends `names.txt`, and writes `test_stats.json` (`{"qwk": a}`) / `test_stats_oracle.json` (`{"qwk": c}`) under `CFP_{k}shot_s{seed}`; set `names.txt` mtimes with `os.utime` for ordering.
  - `test_main_uses_C_at_full_data_and_A_at_k_shot`: config X with validate false (k = 1: a = 0.5) and config X with validate true (k = −1: a = 0.7, c = 0.8), same name → rows k = 1 qwk 0.5 protocol "A", k = −1 qwk 0.8 protocol "C".
  - `test_pre_validate_configs_are_excluded`: config without `train.validate` (k = −1, k = 1) → no rows.
  - `test_full_data_without_validation_is_excluded_under_main`: validate false at k = −1 → no k = −1 row under "main"; present under `protocol="A"`.
  - `test_newest_config_group_wins`: name with group G1 (optimizer adamw, k = 1) older and G2 (optimizer radam, k = 1) newer → only G2's row.
  - `test_cached_metrics_main`: returns the oracle dict at k = −1 for a validated run.
  - `test_validated_everywhere_config_is_C_at_k_shot`: validate true at k = 4 (a = 0.4, c = 0.6) → row qwk 0.6, protocol "C".
- [ ] **Step 2: Run** `env/Scripts/python.exe -m pytest tests/test_results_loading.py -v` → FAIL.
- [ ] **Step 3: Implement** the rule, grouping, and the `"main"` default in `find_runs`, `cached_metrics`, `run_experiment` (when cached, return the file the rule names; at k = −1 with validate true and protocol "main" return C).
- [ ] **Step 4: Run** the new tests and `tests/test_experiment_cache.py` → PASS (update `test_find_runs_by_name` only if it relied on the old default; keep its intent).

### Task 5: `load_results`, legacy source, `summary_table`, `refresh_index`

**Files:**
- Modify: `src/utils/experiment.py`
- Create: `src/utils/zero_shot.py` (reader part only)
- Test: `tests/test_results_loading.py` (add tests)

**Interfaces:**
- Consumes: Task 4 `find_runs`.
- Produces:
  - In new `src/utils/zero_shot.py` (Task 6 adds the evaluator to the same file): `ZERO_SHOT_DIR = "zero_shot"`, `zero_shot_label(prompt_set) -> str` (`"Zero-shot CLIP RN50 (<set>)"`), and `load_zero_shot(results_root) -> pd.DataFrame` — one row per `results_root/zero_shot/<set>/test_stats.json`: `Model = zero_shot_label(set)`, `k = 0`, `Seed = NaN`, `protocol = "ZS"`, `config_key = NaN`, metrics. `experiment.py` imports it inside `load_results` (no import cycle).
  - `load_results(results_root, models: dict[str, list[str]], protocol="main", source="v2", zero_shot=True, modality="CFP") -> pd.DataFrame` — tidy rows `Model, k, Seed, protocol, config_key, <metrics>`. `source="legacy"`: `results_root` is `results_shared/`, old rule (newest config per name, `test_stats.json`), every row `protocol="C-legacy"`, k = 0 rows dropped, `zero_shot` ignored. `source="v2"`: Task 4 rule; k = 0 rows kept (directions' own); appends `load_zero_shot(results_root)` rows when `zero_shot=True`.
  - `summary_table(df, metric, std=True) -> pd.DataFrame` — index Model (in first-appearance order), columns k ascending, cells `"mean ± std (n)"`, or `"mean"` when n = 1 or protocol "ZS"; raises `ValueError("Protocol A and C/C-legacy rows at the same k ...")` if any k ≥ 1 has rows of more than one protocol.
  - `refresh_index(results_root) -> pd.DataFrame` — writes `results_root/index.csv` with columns `config_key, names, validate, optimizer, weight_decay, full_finetune, epochs, runs_by_k, oracle_by_k, status, last_modified`; `status` = `"superseded"` if no `train.validate` field or not in the newest group of any of its names, else `"current"`. Read-only over runs.
- [ ] **Step 1: Write failing tests:**
  - `test_load_results_labels_and_zero_shot`: fixture runs + a fake `zero_shot/icdr_ensemble/test_stats.json` → rows with Model labels from the dict; zero-shot row `Model == "Zero-shot CLIP RN50 (icdr_ensemble)"`, `k == 0`, `Seed` NaN, `protocol == "ZS"`.
  - `test_load_results_legacy`: legacy-style root (no `validate` field, only `test_stats.json`, k ∈ {0, 1, −1}) with `source="legacy"` → protocols all `"C-legacy"`, no k = 0 row.
  - `test_summary_table_refuses_mixed_protocols`: concat of a v2 "A" row at k = 4 and a legacy row at k = 4 → `pytest.raises(ValueError)`.
  - `test_summary_table_format`: 3 seeds at k = 4 → `"0.500 ± 0.100 (3)"` style; single ZS row → `"0.006"`.
  - `test_refresh_index_marks_superseded`: pre-validate config → `"superseded"`; current group → `"current"`; no run files changed (compare a hash of all files before/after except `index.csv`).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the three functions.
- [ ] **Step 4: Run** all of `tests/test_results_loading.py` → PASS.
- [ ] **Step 5: Check on the real cache** (no training): `load_results(Path("results_shared_v2"), {...Ours (Full) and variants, Direction 3 and variants...})` shows Ours (Full) k ≥ 1 from `729c9321cd2f` (n = 5/3), no k = −1 row for Ours (Full) yet (its k = −1 runs did not validate), Direction 3 k = −1 from its `+V`-equal config once registered, and none of the 5 runs of `6d8e33902f16`. `refresh_index` writes `results_shared_v2/index.csv` with 11+ keys and `6d8e33902f16` superseded.

### Task 6: Zero-shot evaluator

**Files:**
- Modify: `src/utils/zero_shot.py` (created in Task 5)
- Test: `tests/test_zero_shot.py`

**Interfaces:**
- Consumes: `ZERO_SHOT_PROMPT_SETS` (Task 1), `compute_metrics` (Task 2), `load_run_config` (experiment.py), `ZERO_SHOT_DIR`, `zero_shot_label`, `load_zero_shot` (Task 5), `FewShotDataModule`, `load_clip_model`.
- Produces:
  - `ZERO_SHOT_VERSION = 1`.
  - `run_zero_shot(prompt_set: str, results_root: Path, data_dir: Path | None = None, force: bool = False, return_predictions: bool = False) -> dict` — returns metrics (and, if asked, `{"metrics", "preds", "targets", "probs"}`); writes `results_root/zero_shot/<prompt_set>/test_stats.json` and `info.json` (`clip_model: "RN50"`, `prompts`, `prompt_set`, `test_images: 400`, `image_size`, `augment_style`, `zero_shot_version`, `torch`, `created_at`). Cached: returns the saved metrics unless `force`. No seed argument.
- Method (fixed by the spec): test images and transform from `FewShotDataModule(load_run_config("configs/deepdrid_cfp.yaml", 0, 1, [], data_dir))` after `setup()`; CLIP RN50 fp32 `eval()`, `torch.no_grad()`, no autocast; per grade: encode sentences with `clip.tokenize(..., truncate=False)` and `model.encode_text`, L2-normalise, mean, L2-normalise; image features L2-normalised; `logits = model.logit_scale.exp().clamp(max=100) * img @ txt.T`; `probs = softmax`; `preds = argmax`; metrics = `compute_metrics(targets, preds, probs, 5)`. Set `torch.backends.cudnn.deterministic = True`, `benchmark = False` for the call.
- [ ] **Step 1: Write failing tests** (skip all if `data/DeepDRiD/CFP_manifest.csv` is not found above the repo):
  - `test_zero_shot_is_deterministic(tmp_path)`: `run_zero_shot("icdr_clinical", tmp_path, force=True, return_predictions=True)` twice → identical `preds` and identical metrics dict.
  - `test_zero_shot_writes_and_caches(tmp_path)`: files exist; a second call without `force` returns equal metrics and does not change the file mtime.
  - `test_load_zero_shot_rows(tmp_path)`: after running all three sets → 3 rows with the labels and `protocol == "ZS"`.
- [ ] **Step 2: Run** `env/Scripts/python.exe -m pytest tests/test_zero_shot.py -v` → FAIL.
- [ ] **Step 3: Implement** `src/utils/zero_shot.py`.
- [ ] **Step 4: Run** → PASS (expect ~1–2 min on GPU).
- [ ] **Step 5: Produce the real results:** run the three prompt sets into `results_shared_v2/zero_shot/`; print QWK, MAE, ODC per set. Expected near chance (template ≈ 0.004, icdr_clinical ≈ 0.014, icdr_ensemble ≈ 0.006 from the earlier runner numbers; small differences from the runner's bf16 are acceptable).

### Task 7: Direction 1 cross-check (no training, nothing saved)

**Files:**
- Create: `scripts/crosscheck_zero_shot_direction1.py`

**Interfaces:**
- Consumes: `run_zero_shot(..., return_predictions=True)` (Task 6); Direction 1's runner from the direction1 worktree.

- [ ] **Step 1: Write the script** (run from `.claude/worktrees/direction1`): build `cfg = load_run_config("configs/direction1/d1_full.yaml", 0, 1, ["train.epochs=50"], <main data dir>)`, `FewShotDataModule`, `FewShotOrdinalRunner`; wrap the instance's `_shared_eval_epoch_end` to copy `val_preds/val_targets` before they are cleared; `pl.Trainer(precision=<same rule as run_experiment>, logger=False, enable_checkpointing=False).test(...)`; call `run_zero_shot("icdr_clinical", <tmp dir>, force=True, return_predictions=True)`; print agreement rate of predictions, both QWKs, and the indices that differ. Writes nothing to any results folder (use a temp dir for the zero-shot cache).
- [ ] **Step 2: Run it** from the direction1 worktree. Pass = targets identical and prediction agreement ≥ 99% (differences only from bf16). If lower, stop and report: it means the evaluator and the runner do not compute the same zero-shot.

### Task 8: Copy to the direction worktrees

**Files:**
- Copy to `.claude/worktrees/direction{1,2,3}/`: `src/utils/experiment.py`, `src/utils/grade_prompts.py`, `src/utils/zero_shot.py`, `src/utils/ordinal_metrics.py`, `tests/test_grade_prompts.py`, `tests/test_results_loading.py`, `tests/test_zero_shot.py`, the new tests in `tests/test_experiment_cache.py` and `tests/test_ordinal_metrics.py`.
- Modify: `configs/default.yaml` in each worktree (same `validate: auto` edit).

- [ ] **Step 1: Copy** the files (byte-identical; `cmp` each).
- [ ] **Step 2: Run** in each worktree: `../../../env/Scripts/python.exe -m pytest tests/test_grade_prompts.py tests/test_ordinal_metrics.py tests/test_experiment_cache.py tests/test_results_loading.py -v` → PASS (the prompt test imports the branch prompt learners directly here).
- [ ] **Step 3: Run** Task 3 Step 5's Direction 3 key check from the direction3 worktree.

### Task 9: Main notebook

**Files:**
- Modify: `notebooks/DeepDRiD_FewShot_DR_fixed.ipynb` (scripted JSON edit; back up first to the session scratchpad)

**Interfaces:**
- Consumes: `seeds_for`, `load_results`, `summary_table`, `run_zero_shot`, `load_zero_shot`, `refresh_index`, `find_shared_results(…, legacy=True)`.

Edits (by cell id):
- `a000003` (setup): import the new functions; define `LEGACY_RESULTS = find_shared_results(ROOT, legacy=True)`.
- `a000011` (grid): `K_SHOTS = [-1, 1, 2, 4, 8, 16, 32]` (no 0; comment: zero-shot is the shared reference in 5a); `ABLATION_K_SHOTS` in `a000061` the same; split `ABLATIONS` into `ABLATIONS` (Ours (Full), w/o SMS, w/o RankingLoss, w/o LoRA, just LoRA) and `BASELINES` (OrdinalCLIP/CLIP-DR official and matched, commented L2RCLIP lines) — baselines are not trained in Phase 2 any more; the Phase 2 loop trains `ABLATIONS` only.
- `a000051`, `ours_fw_run`: drop the zero-shot branches (`seen_zeroshot`, `k == 0`).
- New cell after `a000051` with a markdown header "5a · Zero-shot reference (frozen CLIP RN50, no training, no seed)": runs `run_zero_shot` for the three sets into `SHARED_RESULTS` and displays `load_zero_shot(SHARED_RESULTS)`.
- `19f3ddba` (5b-2): build `df_mains = load_results(SHARED_RESULTS, MAIN_MODELS)`; display `summary_table` for qwk, mae, odc_full, ece, nll; note under the table: "k = −1: Protocol C (best val_qwk on the 20% holdout); k ≥ 1: Protocol A (last epoch); k = 0: shared zero-shot rows".
- New cell after `a000061` with markdown "5d · Baselines (Protocol C, legacy runs)": `df_baselines = load_results(LEGACY_RESULTS, {name: [name] for name in BASELINES}, source="legacy")`; display `summary_table` per metric.
- `a000071`, `a000081`, `a000091`, `132d8a7a`/`a000111`/`8f63deb4`, `a000121`, `aa6c5316`, `1e0badc3`: data from `load_results(SHARED_RESULTS, …)` for Ours and its ablations/variants (v2); no k = 0 points or "0 (ZS)" ticks; one shared dotted grey horizontal line = `Zero-shot CLIP RN50 (icdr_ensemble)` labelled in the legend; full-data dashed lines = Protocol C rows; any figure or table that also shows baselines draws them from `df_baselines` in a separate panel titled "Protocol C (legacy)", never on the same axes as Protocol A curves. The confusion-matrix loop uses `seeds_for(k, SEEDS)` and `cached_metrics(..., protocol="main")`.
- Last code cell of section 6: `refresh_index(SHARED_RESULTS)`.

- [ ] **Step 1: Check VS Code is closed**; back up the notebook.
- [ ] **Step 2: Apply the edits** with a Python script that asserts each cell id exists and each old snippet occurs exactly once; `ast.parse` every changed code cell.
- [ ] **Step 3: Dry-run** headless (exec the setup, grid, helper, 5a, 5b-2, 5d and section 6/7 cells with every `RUN_*` switch and the Phase 1 grid replaced by `load_results` reads; matplotlib `Agg`): no exception; 5b-2 shows Ours (Full) k ≥ 1 with n = 5/3 and the three zero-shot rows; 5d shows the legacy baselines with protocol C-legacy; no table raises; figures save.

### Task 10: Recipe notebook

**Files:**
- Modify: `notebooks/DeepDRiD_RecipeAblation.ipynb`

Edits:
- `a000003`: same imports; `LEGACY_RESULTS = find_shared_results(ROOT, legacy=True)`.
- New markdown + code cell right before `a000071` (section 6): "Results are read from the legacy runs (Protocol C: best val_qwk checkpoint with early stopping). The recipe is not retrained under the new protocol." The cell sets `df_results = load_results(LEGACY_RESULTS, {"Ours (Full)": ["Ours (Full)", "Ours (master)"]}, source="legacy")` and `df_ablation = load_results(LEGACY_RESULTS, {v: [v] for v in ABLATIONS}, source="legacy")`, renaming `Model` → `Variant` and adding `Modality = "CFP"` so the existing cells keep working.
- `15b2966f`, `a000071`, `1e0badc3`, `a000121`, `varfig_kshot`, `varfig_cm`, `variant_index`: read from those frames / `LEGACY_RESULTS`; no k = 0 entries; `varfig_kshot` replaces the per-variant dotted zero-shot line with the shared `Zero-shot CLIP RN50 (icdr_ensemble)` line (read from `SHARED_RESULTS` via `load_zero_shot`); titles say "Protocol C (legacy)".
- `a000051`, `564f67ad`: drop the zero-shot branches; `K_SHOTS` in `d217ff9d` without 0. Training switches unchanged.
- `fdiag_*`, `radam_*`: unchanged except they read `LEGACY_RESULTS` instead of `SHARED_RESULTS` for `find_runs`/`cached_metrics` (their runs exist only there), with `protocol` left at the legacy rule.

- [ ] **Step 1–3:** as Task 9 (check closed, scripted edit with assertions, headless dry run with training cells skipped): section 6/7/10 tables and figures fill from legacy runs; varfig_kshot draws one shared zero-shot line.

### Task 11: Direction notebooks (1, 2, 3)

**Files:**
- Modify: `.claude/worktrees/direction{1,2,3}/notebooks/DeepDRiD_Direction{1,2,3}.ipynb`

Edits (same ids in all three, `dN` = d1/d2/d3):
- `dN0002`: import the new functions; `LEGACY_RESULTS = find_shared_results(DATA_DIR, legacy=True)`.
- `dN0004`: `K_SHOTS = [-1, 0, 1, 2, 4, 8, 16, 32]` stays for the main model only; `METHOD_K_SHOTS = [-1, 1, 2, 4, 8, 16, 32]` for every other method; `ABLATION_K_SHOTS` without 0; split `METHODS` into `METHODS` (the direction and `Ours (master)`) and `BASELINES` (every baseline); counts updated.
- `dN0008` `run_grid`: unchanged signature; seeds via `seeds_for` (k = 0 → [1] now automatic).
- `dN0014` (Phase 2): trains `METHODS` on `METHOD_K_SHOTS` and ablations; baselines no longer trained here.
- New cell after `dN0012` (markdown "5a · Zero-shot reference"): as in Task 9, plus the direction's own k = 0 row next to the shared rows.
- `dN0012` (5b): `load_results(SHARED_RESULTS, MAIN_MODELS)` + `summary_table`.
- New cell after `dN0014` (markdown "6b · Baselines (Protocol C, legacy runs)"): `df_baselines` from `LEGACY_RESULTS`; Directions 1–2 also listed there while they have no v2 runs.
- `dN0016`, `dN0020`, `dN0022`, `dN0024` (+ `f6abc573`, `211e1c55`, `28e7f46d`), `dN0026`: v2 data via the frames from the grids (now "main" by default) or `load_results`; the direction's k = 0 as a single marker without error bar; shared zero-shot line; baselines only in separate "Protocol C (legacy)" panels/tables.
- Direction 3 `8c5fb964`: keep `dir3_spec` (explicit validate equals `auto`); use `load_results` for its table.

- [ ] **Step 1–3:** as Task 9, once per notebook, from its worktree, with its own Python path. Direction 3's 5b shows Direction 3 k = −1 from the validated config, Direction 3 +F k = −1 C rows, and the k = 0 row with n = 1.

### Task 12: Final verification and hand-back

- [ ] **Step 1:** Run the full test suite in master and each worktree → all PASS (`tests/test_zero_shot.py` once in master is enough).
- [ ] **Step 2:** Confirm nothing under `results_shared/` changed (file count 1405, all read-only) and that `results_shared_v2/` changed only by `zero_shot/` and `index.csv` (compare a file list + mtimes snapshot taken before Task 1).
- [ ] **Step 3:** Report to the user: zero-shot numbers per prompt set, the cross-check agreement, which full-data runs now need training (Ours (Full), +F, +W, +F+W at k = −1; Direction 1–2 everything), and the uncommitted files per checkout. Ask whether to commit (and, for the worktrees, whether to add the `safe.directory` exceptions).
