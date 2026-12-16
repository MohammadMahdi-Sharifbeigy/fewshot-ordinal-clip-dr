# Zero-shot reference and full-data validation: design

Date: 2026-12-16. Repository: `Workspace/` (master) and the three direction worktrees
`.claude/worktrees/direction{1,2,3}` (branches `direction1-ordinal-geometry`,
`direction2-ordinal-text-lora`, `direction3-probabilistic-ordinal`).

## Intent

Few-shot ordinal DR grading with CLIP RN50 on DeepDRiD (5 ICDR grades, QWK primary metric).
Every model is reported at k = 1, 2, 4, 8, 16, 32 shots per grade, at full data (k = −1)
and at zero-shot (k = 0). Two parts of that are wrong or unreliable today:

1. **Zero-shot (k = 0) is not a zero-shot for most models.** Learnable-prompt models
   (Ours (Full) and its variants, OrdinalCLIP, CLIP-DR, L2RCLIP, the recipe variants) start
   with random context and rank tokens (`normal_(std=0.02)`), so their "k = 0" is a random
   untrained model: seed-dependent (e.g. CLIP-DR matched 0.305 / 0.205 / 0.003) and often
   one predicted grade. The literature (CoOp, Tip-Adapter, CLAP, LP++, OrdinalCLIP,
   L2RCLIP, NumCLIP, FLAIR, Shakeri et al. MICCAI'24) never gives a learnable-prompt method a
   k = 0 entry; zero-shot is one shared, deterministic "Zero-shot CLIP" row: frozen encoders,
   fixed text, no learned parameters, no seeds.
2. **Full data (k = −1) should be a normally trained reference** (validation on the 20%
   patient holdout, best checkpoint = Protocol C), because it is the fully supervised model
   the few-shot results are compared against. Few-shot (k ≥ 1) stays Protocol A (last epoch,
   no validation at all), as decided on 2026-12-10/11.

Also: results in `results_shared_v2/` must be easy to load the right way, and every
notebook must report with the same rules.

## Goals

- G1. Shared zero-shot reference rows "Zero-shot CLIP RN50", computed once, deterministically,
  for three fixed prompt sets: `clip_template` ("a photo of a {grade name}."),
  `icdr_clinical` (one ICDR sentence per grade), `icdr_ensemble` (5 ICDR descriptions per
  grade, prototype = normalised mean of normalised embeddings, as in Direction 2).
- G2. No k = 0 runs or entries for learnable-prompt models (shown as "—").
- G3. Each direction keeps its own k = 0 ("the direction at initialisation"; its grade
  embeddings come from fixed text), run once with one seed, reported without ± std.
- G4. k = −1 validates by default (Protocol C reported); k ≥ 1 never validates (Protocol A).
- G5. One loader that returns the right numbers per k by default ("main" protocol: C at
  k = −1, A at k ≥ 1), plus the zero-shot rows, so notebooks cannot mix protocols.
- G6. An index of `results_shared_v2/` (what each config key is, its names, protocol mode,
  finished runs per k, superseded or current).
- G7. All five notebooks (main, recipe, Direction 1–3) use G5 for tables and figures:
  full-data line = Protocol C, one shared zero-shot line, no per-model zero-shot.
- G8. Recipe variants and baselines (OrdinalCLIP, CLIP-DR, L2RCLIP, CLAP, CLIP-LoRA, the
  matched baselines) are not retrained now (user, 2026-12-16). They stay on Protocol C at
  every k, read from their existing runs in the legacy `results_shared/` (best val_qwk
  checkpoint with early stopping), labelled "Protocol C (legacy)", in their own tables and
  figures, never in the same table or plot axes as Protocol A results at k ≥ 1. Their k = 0
  entries are dropped ("—"), as for every learnable-prompt model.

## Non-goals

- FLAIR or any other retina-specific zero-shot model (left out for now; needs external code
  and weights).
- Changing training, models, losses or splits.
- The proposal/presentation in `docs/` (they read the legacy `results_shared/`).
- Re-running anything automatically. The user launches all training.

## Anti-goals (would be a failure even if it runs)

- Any table or figure that mixes Protocol A and C (or C-legacy) at the same k, or mixes
  pre-2026-12-11 v2 runs (configs without `train.validate`) or legacy `results_shared/`
  runs with current v2 runs. Legacy runs appear only in their own, labelled tables.
- A zero-shot number that depends on a seed, on GPU precision noise, or on a prompt set
  chosen by looking at test results.
- Losing or deleting runs: nothing in `results_shared/` (read-only) or `results_shared_v2/`
  is deleted; stale runs are only marked.
- Silently retraining runs that are already cached because a cache key changed.

## Constraints

- Cache key = SHA1 of the fully resolved config (`config_key`, `CACHE_VERSION = 2`).
  Existing k ≥ 1 runs have `train.validate: false` in their saved config; they must keep
  their keys.
- `src/utils/experiment.py` is identical in master and the three worktrees; the master
  `src/` has no direction prompt learners (they exist only in the branches).
- The ICDR prompt texts live in the branches (`prompt_learner/ordinal_geometry.py`
  `GRADE_PROMPTS`, `prompt_learner/text_lora_prototypes.py` `GRADE_NAMES`, `ICDR_ENSEMBLE`).
- Metrics are computed inline in each runner's `_shared_eval_epoch_end`
  (qwk, mae, f1, auc, acc, los, nll, brier + `ordinal_shape_metrics`: odc_full, odc_offdiag,
  ece, confusion_matrix ...).
- Test images and preprocessing: `FewShotDataModule(cfg).test_dataset` (400 images, test
  transform). CLIP: `src/models/clip_backbone.load_clip_model("RN50")` (fp32).
- Git in the worktrees currently fails with "dubious ownership" (Windows SID changed); the
  user must allow `safe.directory` before branch commits. Commit only when asked; never
  push without asking; no Claude attribution in commit messages.
- Notebooks may be open in VS Code; edit them only when the user has closed them.

## Approaches (chosen in the conversation)

Zero-shot:
- **Z1 (chosen): standalone evaluator `src/utils/zero_shot.py`** — frozen CLIP RN50, same
  test images, preprocessing and metric code as the runs, three prompt sets, one result
  file per set, deterministic. Lives in master, so every notebook can read it.
- Z2 (rejected): reuse the directions' prompt learners at k = 0 — they exist only in the
  branches, so master could not compute it.

Full data:
- **F1 (chosen): `train.validate: auto`** — resolved to `true` at k = −1 and `false`
  otherwise inside `load_run_config`, before the cache key, so every k ≥ 1 run keeps its
  key. Readers default to "main" (C at k = −1, A at k ≥ 1). `find_runs` merges a model's
  k = −1 and k ≥ 1 configs.
- F2 (rejected): pass `train.validate` per k in every notebook cell — every grid must be
  edited and one forgotten cell silently mixes protocols.

## Decided parts of the how

1. **Prompts in one place.** New `src/utils/grade_prompts.py` (master and branches, same
   file) with `GRADE_NAMES`, `ICDR_CLINICAL` (5 sentences), `ICDR_ENSEMBLE` (5×5), and
   `ZERO_SHOT_PROMPT_SETS = {'clip_template', 'icdr_clinical', 'icdr_ensemble'}`, copied
   verbatim from the branch files. The branch prompt learners are not changed in this work
   (they keep their own copies); a test asserts the texts are identical.
2. **Zero-shot evaluator** `src/utils/zero_shot.py`:
   - `run_zero_shot(prompt_set, results_root, data_dir=None, force=False) -> dict`:
     loads CLIP RN50 fp32 in eval mode, no autocast, `torch.use_deterministic_algorithms`
     where available; encodes each grade's sentences, prototype = normalised mean of
     normalised embeddings (a single sentence gives that sentence); image features
     normalised; logits = `logit_scale.exp().clamp(max=100)` · cosine; probs = softmax;
     preds = argmax; metrics from a shared function (see 3).
   - Writes `results_shared_v2/zero_shot/<prompt_set>/test_stats.json` and `info.json`
     (CLIP model, prompts, preprocessing, test images, torch/clip versions, date,
     `ZERO_SHOT_VERSION = 1`). Cached like runs: returns the file if it exists unless
     `force=True`.
   - No seed argument at all.
3. **One metric function.** `compute_metrics(targets, preds, probs, num_ranks) -> dict` in
   `src/utils/ordinal_metrics.py`, a verbatim move of the runner's metric block, returning
   the same keys as `latest_metrics`. The evaluator uses it. Runners are not changed in this
   work; a test checks the function against a runner's output on the same predictions.
4. **Validation by k.** `configs/default.yaml`: `train.validate: auto` (master and
   branches). `load_run_config` resolves `auto` → `k_shot == -1` (bool) before anything
   reads or hashes the config. An explicit `true`/`false` override still wins (keeps the
   Direction 3 variants cell and any C-everywhere run possible). Consequence: k ≥ 1 keys
   unchanged; k = −1 keys become the validated ones (Direction 3 reuses its `+V` runs;
   Ours (Full), +F, +W, +F+W need new k = −1 runs, ~3 seeds × ~80 min each).
5. **Reading results** (in `experiment.py`, all four checkouts):
   - Protocol argument values: `"A"`, `"C"`, and new default `"main"` = C at k = −1,
     A at k ≥ 1 and at k = 0.
   - Under `"main"`, a run counts only if its saved config matches the rule: k = −1 needs
     `train.validate: true` (reads `test_stats_oracle.json`), k ≥ 1 needs
     `train.validate: false` (reads `test_stats.json`). Runs from configs without a
     `train.validate` field (made before 2026-12-11) are never used.
   - `find_runs(root, names, protocol="main")`: for a name, group its config keys by the
     resolved config **without** `train.validate`; use the group registered most recently
     (keeps the old "a renamed config replaces the old one" behaviour); inside the group
     take every (k, seed) that satisfies the rule; if two keys give the same (k, seed),
     the most recently registered key wins. Output columns as today plus `protocol`
     ('A'/'C') and `config_key`.
   - `cached_metrics(..., protocol="main")` and `run_experiment(..., protocol="main")`
     follow the same rule (`run_experiment` already trains the right protocol through
     `auto`).
   - New `load_results(root, models: dict[label, list[name]], protocol="main",
     zero_shot=True) -> DataFrame` (tidy: Model, k, Seed, protocol, config_key, metrics),
     appending rows `Zero-shot CLIP RN50 (<prompt set>)` at k = 0 with Seed = NaN.
   - New `summary_table(df, metric, std=True) -> DataFrame` (Model × k, "mean ± std (n)";
     zero-shot rows and single-run cells without "±").
6. **Index.** New `refresh_index(root)` writes `results_shared_v2/index.csv`: key, names,
   validate mode, optimizer, weight_decay, full_finetune, epochs, finished runs per k,
   has-oracle per k, current/superseded (superseded = no `train.validate` field, or a group
   replaced by a newer one), last modified. Read-only over runs; never deletes.
7. **k = 0 per model.**
   - Learnable-prompt models: k = 0 removed from their grids (main notebook Phase 1, its
     ablations and 5b-3 variants, recipe grids, baselines in the direction notebooks).
     Tables show "—" in that column.
   - Directions: k = 0 runs only for the direction's main model, with seed 1 only
     (`seeds_for(0)` → `[1]`), reported without ± std.
   - `seeds_for(k)`: k = 0 → [1]; 1 ≤ k ≤ 4 → 1–5; otherwise 1–3.
8. **Figures.** Full-data dashed line per model = Protocol C mean. One shared dotted grey
   line = `Zero-shot CLIP RN50 (icdr_ensemble)`, fixed in advance (not chosen by test
   score), labelled in the legend. No per-model k = 0 point on the curves, except each
   direction's own k = 0 in its notebook, drawn as a single marker without error bar.
9. **Notebooks** (main, recipe, Direction 1–3): result tables and figures read through
   `load_results` / `summary_table`; the 5b comparison cells use `load_results`; a new
   short cell runs the three zero-shot evaluations (instant, no training) and shows them.
10. **Legacy Protocol C for recipe and baselines.** `load_results(..., source="legacy")`
    reads `results_shared/` (read-only) with the old rule (most recently registered config
    per name, `test_stats.json` = best val_qwk checkpoint with early stopping) and labels
    every row `protocol = "C-legacy"`; k = 0 rows are dropped. `source="v2"` (default)
    never returns legacy rows, and `summary_table` refuses to put `C-legacy` and `A` rows
    for k ≥ 1 in one table (raises with a clear message). Notebooks show:
    - main notebook: Ours (Full), its variants and its ablations from v2 ("main" rule); a
      separate "Baselines (Protocol C, legacy)" table and figure from `results_shared/`;
    - recipe notebook: all recipe tables and figures from `results_shared/` as
      "Protocol C (legacy)"; its training switches are left as the user set them;
    - direction notebooks: the direction and its variants from v2; baselines (and
      Directions 1–2 until retrained in v2) in a separate legacy table.
    When a recipe variant or baseline is later retrained in v2, it is run with an explicit
    `train.validate: true` at every k (C everywhere) and still reported in its own tables;
    the loader treats such a config as Protocol C at all k (`protocol = "C"`).

## Verification the builder must do

- Zero-shot determinism: running each prompt set twice gives byte-identical metrics.
- Cross-check (builder's call): `icdr_clinical` zero-shot vs Direction 1 at k = 0 (same
  sentences, frozen encoder, `lora_B` = 0). v2 has no Direction 1 run and runs keep no
  per-image predictions, so the builder builds Direction 1's model from the direction1
  worktree in memory, runs one test pass (no training, nothing written to any cache), and
  compares per-image predictions with the evaluator's, which therefore can also return its
  per-image predictions (`return_predictions=True`, not saved). Expect identical
  predictions except possibly a few images that differ only through the runner's bf16
  test precision; report the agreement rate.
- Prompt texts in `grade_prompts.py` identical to the branch files (test).
- `compute_metrics` equals the runner's metrics on the same arrays (test).
- Keys: for every existing current config, k ≥ 1 keys unchanged after `auto`; Direction 3
  k = −1 key equals its `+V` key.
- `load_results` on the real `results_shared_v2/` reproduces today's tables for k ≥ 1 and
  shows Protocol C at k = −1 where it exists; the old pre-`validate` Ours (Full) runs are
  absent.
- No file under `results_shared/` or `results_shared_v2/` is deleted or rewritten
  (except new `zero_shot/` files and `index.csv`).

## Left to the builder

- Function and argument names beyond those above, internal structure, test layout.
- Exact figure styling (keep the notebooks' current style).
- Whether the shared metric function lives in `ordinal_metrics.py` or a new module.
- Order of the work and how the notebook edits are applied (scripted JSON edits that keep
  cell ids and outputs, as done before).

## Decided by the user after the builder check

- Recipe variants and baselines keep Protocol C at every k, from their existing legacy runs,
  in their own tables (G8, item 10). Ours, its variants and ablations, and the directions
  follow "C at k = −1, A at k ≥ 1".
