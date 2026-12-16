"""The shared result cache: runs are keyed by what can change the result, nothing else."""
import json

from src.utils.experiment import _register, config_key, find_runs, load_run_config, run_dir


def test_key_ignores_data_location_k_and_seed():
    a = load_run_config("configs/deepdrid_cfp.yaml", 4, 1)
    b = load_run_config("configs/deepdrid_cfp.yaml", 8, 3, data_dir="/elsewhere/data/DeepDRiD",
                        overrides=["data.num_workers=4"])
    assert config_key(a) == config_key(b)
    assert run_dir("R", a).name == "CFP_4shot_s1" and run_dir("R", b).name == "CFP_8shot_s3"


def test_key_changes_with_anything_that_matters():
    base = load_run_config("configs/deepdrid_cfp.yaml", 4, 1)
    for ov in (["train.epochs=50"], ["model.sms.enabled=false"], ["loss.lambda_rank=0.0"], ["data.augment=ordinalclip"]):
        assert config_key(load_run_config("configs/deepdrid_cfp.yaml", 4, 1, overrides=ov)) != config_key(base), ov
    assert config_key(load_run_config("configs/baselines/clipdr_matched.yaml", 4, 1)) != config_key(base)


def test_same_config_through_overrides_or_file_shares_a_key():
    # The main notebook builds variants from overrides; direction notebooks use config files
    via_file = load_run_config("configs/ours_plus_l2rclip.yaml", 4, 1)
    # deepdrid_cfp.yaml sets RAdam for our model; ours_plus_l2rclip.yaml keeps default.yaml's AdamW
    via_overrides = load_run_config("configs/deepdrid_cfp.yaml", 4, 1, overrides=[
        "model.prompt_learner.name=rankformer_prompt_learner", "loss.mu_pairwise=1.0",
        "train.optimizer=adamw", "train.weight_decay=1e-4"])
    assert config_key(via_file) == config_key(via_overrides)


def test_ours_full_file_equals_full_finetune_override():
    # ours_full.yaml inherits deepdrid_cfp.yaml, which inherits default.yaml: the default model
    # (F + RAdam) must reuse the runs made as the "+F" override of deepdrid_cfp.yaml
    for k in (-1, 1):
        via_file = load_run_config("configs/ours_full.yaml", k, 1)
        via_override = load_run_config("configs/deepdrid_cfp.yaml", k, 1,
                                       overrides=["model.image_encoder.full_finetune=true"])
        assert config_key(via_file) == config_key(via_override)


def test_find_runs_by_name(tmp_path):
    cfg = load_run_config("configs/deepdrid_cfp.yaml", 8, 2)
    _register(tmp_path, cfg, "Ours (Full)")
    _register(tmp_path, cfg, "Ours (master)")
    d = run_dir(tmp_path, cfg)
    d.mkdir(parents=True)
    json.dump({"qwk": 0.5, "mae": 0.7}, open(d / "test_stats.json", "w"))
    for name in ("Ours (Full)", "Ours (master)"):
        df = find_runs(tmp_path, [name])
        assert len(df) == 1 and df.iloc[0]["k"] == 8 and df.iloc[0]["Seed"] == 2 and df.iloc[0]["qwk"] == 0.5
    assert find_runs(tmp_path, ["Direction 1"]).empty


def test_validate_auto_resolves_by_k():
    # Validation (Protocol C) only at full data; few-shot and zero-shot never validate
    assert load_run_config("configs/deepdrid_cfp.yaml", -1, 1).train.validate is True
    for k in (0, 1, 32):
        assert load_run_config("configs/deepdrid_cfp.yaml", k, 1).train.validate is False


def test_explicit_validate_wins():
    assert load_run_config("configs/deepdrid_cfp.yaml", -1, 1, ["train.validate=false"]).train.validate is False
    assert load_run_config("configs/deepdrid_cfp.yaml", 4, 1, ["train.validate=true"]).train.validate is True


def test_auto_keeps_k_shot_keys():
    for k in (1, 4, 32):
        assert config_key(load_run_config("configs/deepdrid_cfp.yaml", k, 1)) == \
            config_key(load_run_config("configs/deepdrid_cfp.yaml", k, 1, ["train.validate=false"]))
    assert config_key(load_run_config("configs/deepdrid_cfp.yaml", -1, 1)) == \
        config_key(load_run_config("configs/deepdrid_cfp.yaml", -1, 1, ["train.validate=true"]))


def test_seeds_for_zero_shot():
    from src.utils.experiment import seeds_for
    assert seeds_for(0) == [1]
    assert seeds_for(4) == [1, 2, 3, 4, 5]
    assert seeds_for(-1) == [1, 2, 3]
