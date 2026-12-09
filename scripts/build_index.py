"""Write an index of every model in the shared run cache: results_shared/index.csv.

One row per cached config (folder). It is built from the cache alone (each folder's
names.txt and config.yaml), so it covers every notebook and branch: the master
model, the directions, the baselines and every ablation or recipe variant.

Columns: folder, group, the names the config was run under, how many runs are
finished (per k: number of seeds), unfinished runs, then every config setting whose
value differs between the cached models (settings shared by all are left out, and so
are the data paths and k / seed, which do not change a result).

Usage:  python scripts/build_index.py [results_root]
"""
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

IGNORED = {"data.manifest", "data.splits_dir", "data.num_workers", "data.k_shot", "data.seed"}
BASELINES = ("OrdinalCLIP", "CLIP-DR", "L2RCLIP", "CLIP-LoRA")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = ", ".join(map(str, v)) if isinstance(v, list) else v
    return out


def group_of(names):
    first = names[0] if names else ""
    if any(n.startswith("Direction") for n in names):
        return "direction"
    if first.startswith(BASELINES):
        return "baseline"
    if first.startswith("Fdiag"):
        return "F diagnosis"
    if first.startswith("Ours"):
        return "master / recipe variant"
    return "ablation"


def main(root: Path):
    rows = []
    for folder in sorted(p for p in root.iterdir() if (p / "config.yaml").exists()):
        names = (folder / "names.txt").read_text(encoding="utf-8").splitlines() if (folder / "names.txt").exists() else []
        names = [n for n in names if n.strip()]
        per_k = {}
        for stats in folder.glob("*_*shot_s*/test_stats.json"):
            k = int(stats.parent.name.split("_")[1].replace("shot", ""))
            per_k[k] = per_k.get(k, 0) + 1
        unfinished = [r.name for r in folder.glob("*_*shot_s*") if r.is_dir() and not (r / "test_stats.json").exists()]
        cfg = flatten(OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True))
        rows.append({"folder": f"{root.name}/{folder.name}", "group": group_of(names),
                     "name": names[0] if names else "", "also_named": "; ".join(names[1:]),
                     "finished_runs": sum(per_k.values()),
                     "seeds_per_k": " ".join(f"{k}:{n}" for k, n in sorted(per_k.items())),
                     "unfinished": " ".join(sorted(unfinished)),
                     **{f"cfg:{k}": v for k, v in cfg.items() if k not in IGNORED}})
    df = pd.DataFrame(rows)
    cfg_cols = [c for c in df.columns if c.startswith("cfg:")]
    varying = [c for c in cfg_cols if df[c].astype(str).nunique(dropna=False) > 1]
    df = df.drop(columns=[c for c in cfg_cols if c not in varying])
    df = df.rename(columns={c: c[4:] for c in varying})
    order = ["master / recipe variant", "direction", "baseline", "F diagnosis", "ablation"]
    df["_g"] = df["group"].map({g: i for i, g in enumerate(order)})
    df = df.sort_values(["_g", "name"]).drop(columns="_g")
    out = root / "index.csv"
    df.to_csv(out, index=False)
    print(f"{out}: {len(df)} models, {len(varying)} varying settings")
    print(df[["folder", "group", "name", "also_named", "finished_runs", "unfinished"]].to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_shared"))
