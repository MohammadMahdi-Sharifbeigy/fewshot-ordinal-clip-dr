"""Reading cached runs: which run and which test file counts for each k ("main" protocol)."""
import json
import os
import time

import pytest
from omegaconf import OmegaConf

from src.utils.experiment import cached_metrics, config_key, find_runs


def make_run(root, cfg, names, k, seed, a=None, c=None, age=0):
    """One cached run under results root `root`. `cfg`: config dict; `a` / `c`: QWK written to
    test_stats.json / test_stats_oracle.json; larger `age` = registered longer ago."""
    conf = OmegaConf.create(cfg)
    key_dir = root / config_key(conf)
    key_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(conf, key_dir / "config.yaml")
    names_file = key_dir / "names.txt"
    old = names_file.read_text(encoding="utf-8").splitlines() if names_file.exists() else []
    names_file.write_text("\n".join(dict.fromkeys(old + list(names))) + "\n", encoding="utf-8")
    t = time.time() - age
    os.utime(names_file, (t, t))
    run = key_dir / f"CFP_{k}shot_s{seed}"
    run.mkdir(exist_ok=True)
    if a is not None:
        json.dump({"qwk": a}, open(run / "test_stats.json", "w"))
    if c is not None:
        json.dump({"qwk": c}, open(run / "test_stats_oracle.json", "w"))
    return key_dir


def cfg(validate=None, optimizer="radam"):
    train = {"optimizer": optimizer, "epochs": 50}
    if validate is not None:
        train["validate"] = validate
    return {"data": {"modality": "CFP"}, "train": train}


def test_main_uses_C_at_full_data_and_A_at_k_shot(tmp_path):
    make_run(tmp_path, cfg(False), ["M"], 1, 1, a=0.5, age=20)
    make_run(tmp_path, cfg(True), ["M"], -1, 1, a=0.7, c=0.8, age=10)
    df = find_runs(tmp_path, ["M"]).set_index("k")
    assert df.loc[1, "qwk"] == 0.5 and df.loc[1, "protocol"] == "A"
    assert df.loc[-1, "qwk"] == 0.8 and df.loc[-1, "protocol"] == "C"


def test_pre_validate_configs_are_excluded(tmp_path):
    make_run(tmp_path, cfg(None), ["M"], -1, 1, a=0.7, c=0.8)
    make_run(tmp_path, cfg(None), ["M"], 1, 1, a=0.5)
    assert find_runs(tmp_path, ["M"]).empty


def test_pre_validate_twin_is_skipped_under_explicit_protocols(tmp_path):
    make_run(tmp_path, cfg(None), ["M"], -1, 1, a=0.7, c=0.8, age=100)
    make_run(tmp_path, cfg(None), ["M"], 1, 1, a=0.2, c=0.25, age=100)
    make_run(tmp_path, cfg(False), ["M"], 1, 1, a=0.5, age=1)
    assert find_runs(tmp_path, ["M"], protocol="C").empty
    df = find_runs(tmp_path, ["M"], protocol="A")
    assert list(df["k"]) == [1] and df.iloc[0]["qwk"] == 0.5


def test_legacy_configs_without_validate_still_read_explicitly(tmp_path):
    make_run(tmp_path, cfg(None), ["M"], 1, 1, a=0.4)
    df = find_runs(tmp_path, ["M"], protocol="A")
    assert list(df["k"]) == [1] and df.iloc[0]["qwk"] == 0.4


def test_full_data_without_validation_is_excluded_under_main(tmp_path):
    make_run(tmp_path, cfg(False), ["M"], -1, 1, a=0.7)
    assert find_runs(tmp_path, ["M"]).empty
    df = find_runs(tmp_path, ["M"], protocol="A")
    assert list(df["k"]) == [-1] and df.iloc[0]["qwk"] == 0.7


def test_newest_config_group_wins(tmp_path):
    make_run(tmp_path, cfg(False, optimizer="adamw"), ["M"], 1, 1, a=0.3, age=100)
    make_run(tmp_path, cfg(False, optimizer="radam"), ["M"], 1, 1, a=0.6, age=1)
    df = find_runs(tmp_path, ["M"])
    assert len(df) == 1 and df.iloc[0]["qwk"] == 0.6


def test_cached_metrics_main(tmp_path):
    key_dir = make_run(tmp_path, cfg(True), ["M"], -1, 1, a=0.7, c=0.8)
    path = str(key_dir / "config.yaml")
    assert cached_metrics(path, -1, 1, tmp_path)["qwk"] == 0.8
    assert cached_metrics(path, -1, 1, tmp_path, protocol="A")["qwk"] == 0.7


def test_validated_everywhere_config_is_C_at_k_shot(tmp_path):
    make_run(tmp_path, cfg(True), ["M"], 4, 1, a=0.4, c=0.6)
    df = find_runs(tmp_path, ["M"])
    assert df.iloc[0]["qwk"] == 0.6 and df.iloc[0]["protocol"] == "C"


def _zero_shot_file(root, prompt_set, qwk):
    d = root / "zero_shot" / prompt_set
    d.mkdir(parents=True)
    json.dump({"qwk": qwk}, open(d / "test_stats.json", "w"))


def test_load_results_labels_and_zero_shot(tmp_path):
    from src.utils.experiment import load_results
    make_run(tmp_path, cfg(False), ["Ours (Full)"], 4, 1, a=0.5)
    _zero_shot_file(tmp_path, "icdr_ensemble", 0.006)
    df = load_results(tmp_path, {"Ours": ["Ours (Full)"]})
    ours = df[df["Model"] == "Ours"]
    assert list(ours["k"]) == [4] and ours.iloc[0]["protocol"] == "A"
    zs = df[df["Model"] == "Zero-shot CLIP RN50 (icdr_ensemble)"]
    assert len(zs) == 1 and zs.iloc[0]["k"] == 0 and zs.iloc[0]["protocol"] == "ZS"
    assert zs["Seed"].isna().all() and zs.iloc[0]["qwk"] == 0.006


def test_load_results_legacy(tmp_path):
    from src.utils.experiment import load_results
    for k in (0, 1, -1):
        make_run(tmp_path, cfg(None), ["OrdinalCLIP (official)"], k, 1, a=0.4)
    df = load_results(tmp_path, {"OrdinalCLIP": ["OrdinalCLIP (official)"]}, source="legacy")
    assert sorted(df["k"]) == [-1, 1]
    assert set(df["protocol"]) == {"C-legacy"}


def test_summary_table_refuses_mixed_protocols(tmp_path):
    import pandas as pd
    from src.utils.experiment import summary_table
    df = pd.DataFrame([{"Model": "Ours", "k": 4, "Seed": 1, "protocol": "A", "qwk": 0.5},
                       {"Model": "OrdinalCLIP", "k": 4, "Seed": 1, "protocol": "C-legacy", "qwk": 0.6}])
    with pytest.raises(ValueError):
        summary_table(df, "qwk")


def test_summary_table_format():
    import pandas as pd
    from src.utils.experiment import summary_table
    rows = [{"Model": "Ours", "k": 4, "Seed": s, "protocol": "A", "qwk": q} for s, q in ((1, 0.4), (2, 0.5), (3, 0.6))]
    rows.append({"Model": "Zero-shot CLIP RN50 (icdr_ensemble)", "k": 0, "Seed": float("nan"),
                 "protocol": "ZS", "qwk": 0.006})
    t = summary_table(pd.DataFrame(rows), "qwk")
    assert t.loc["Ours", 4] == "0.500 ± 0.100 (3)"
    assert t.loc["Zero-shot CLIP RN50 (icdr_ensemble)", 0] == "0.006"
    assert list(t.index) == ["Ours", "Zero-shot CLIP RN50 (icdr_ensemble)"]


def test_refresh_index_marks_superseded(tmp_path):
    import hashlib
    from src.utils.experiment import refresh_index
    old = make_run(tmp_path, cfg(None), ["Ours (Full)"], 1, 1, a=0.3, age=50)
    cur = make_run(tmp_path, cfg(False), ["Ours (Full)"], 1, 1, a=0.5, age=1)

    def digest():
        return {str(p): hashlib.sha1(p.read_bytes()).hexdigest()
                for p in sorted(tmp_path.rglob("*")) if p.is_file() and p.name != "index.csv"}
    before = digest()
    idx = refresh_index(tmp_path).set_index("config_key")
    assert idx.loc[old.name, "status"] == "superseded" and idx.loc[cur.name, "status"] == "current"
    assert (tmp_path / "index.csv").exists() and digest() == before


def test_k0_only_for_own_zero_shot_models_and_once(tmp_path):
    from src.utils.experiment import load_results
    make_run(tmp_path, cfg(False), ["Ours (Full)"], 0, 1, a=-0.03)                 # learnable prompt: untrained
    for seed in (1, 2, 3):
        make_run(tmp_path, cfg(False, optimizer="adamw"), ["Direction 3"], 0, seed, a=0.003)
    df = load_results(tmp_path, {"Ours": ["Ours (Full)"], "D3": ["Direction 3"]}, own_zero_shot=["D3"])
    assert df[(df["Model"] == "Ours") & (df["k"] == 0)].empty
    d3 = df[(df["Model"] == "D3") & (df["k"] == 0)]
    assert len(d3) == 1 and d3.iloc[0]["Seed"] == 1
