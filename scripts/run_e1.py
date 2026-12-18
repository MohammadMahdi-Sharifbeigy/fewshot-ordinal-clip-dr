"""E1: frozen CLIP RN50 features + a one-dimensional ordinal head, many supports per k.

Two variants per (k, seed):
    init     the head's closed-form initialisation (extremes axis, midpoint thresholds): no training
    trained  init + SORD cumulative-target training, fixed steps, last step (Protocol A)
The support of (k, seed) is the main models' support for seeds 1-5 (data/DeepDRiD/splits) and
the same sampler beyond; k = -1 trains on the 80% patient split of full data (no validation is
used: nothing is selected). Every model is tested on the 400 official test images.

Results: <results_root>/e1_frozen_ordinal/<variant>/k<k>_s<seed>.json (metrics) and
<results_root>/e1_frozen_ordinal/summary.csv. Finished runs are skipped unless --force.

Usage (project environment, repository root):
    env/Scripts/python.exe scripts/run_e1.py                     # 50 seeds, every k
    env/Scripts/python.exe scripts/run_e1.py --seeds 5 --ks 1 2 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.ordinal_head import OrdinalProjectionHead, fit_head, grade_probs, predict_grades  # noqa: E402
from src.utils.experiment import json_safe  # noqa: E402
from src.utils.frozen_features import extract_features, support_paths  # noqa: E402
from src.utils.ordinal_metrics import compute_metrics  # noqa: E402
from src.utils.zero_shot import _find_data_dir  # noqa: E402

K = 5
OUT = "e1_frozen_ordinal"


def evaluate(head, feats_test, grades_test) -> dict:
    with torch.no_grad():
        logits = head(feats_test)
    preds, probs = predict_grades(logits).numpy(), grade_probs(logits).numpy().astype(np.float64)
    return json_safe(compute_metrics(grades_test.numpy(), preds, probs, K))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(ROOT / "results_shared_v2"))
    ap.add_argument("--seeds", type=int, default=50, help="seeds 1..N")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, -1])
    ap.add_argument("--views", type=int, default=10, help="augmented views per training image (cached)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=1.0, help="SORD sharpness")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    root = Path(args.results_root)
    data = extract_features(root, n_views=args.views)
    train, test = data["train"], data["test"]
    index = {p: i for i, p in enumerate(train["paths"])}
    feats_test, grades_test = test["feats"][:, 0], test["grades"]
    df = pd.read_csv(_find_data_dir() / "CFP_manifest.csv")
    df_train = df[df["split"] == "train"]

    settings = {"steps": args.steps, "lr": args.lr, "weight_decay": args.weight_decay, "alpha": args.alpha,
                "views": int(train["feats"].shape[1]), "backbone": "CLIP RN50 (frozen)"}
    rows, t0 = [], time.time()
    print(f"fitting heads: {len(args.ks)} values of k x {args.seeds} seeds x 2 variants "
          f"(finished runs are reused)", flush=True)
    for k in args.ks:
        for seed in range(1, args.seeds + 1):
            idx = torch.tensor([index[p] for p in support_paths(df_train, k, seed)])
            z, y = train["feats"][idx], train["grades"][idx]
            for variant in ("init", "trained"):
                out = root / OUT / variant / f"k{k}_s{seed}.json"
                if out.exists() and not args.force:
                    m = json.load(open(out))
                else:
                    head = (OrdinalProjectionHead.from_support(z[:, 0], y, K) if variant == "init"
                            else fit_head(z, y, K, steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                                          alpha=args.alpha, seed=seed))
                    m = {**evaluate(head, feats_test, grades_test), "settings": settings,
                         "support_images": int(len(idx))}
                    out.parent.mkdir(parents=True, exist_ok=True)
                    json.dump(m, open(out, "w"), indent=2)
                rows.append({"variant": variant, "k": k, "seed": seed,
                             **{c: m[c] for c in ("qwk", "mae", "f1", "auc", "odc_full", "ece") if c in m}})
        print(f"k={k}: {args.seeds} seeds done ({time.time() - t0:.0f} s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(root / OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    for label, sub in (("all seeds", res), ("seeds 1-5 (the main models' supports)", res[res.seed <= 5])):
        g = sub.groupby(["variant", "k"])["qwk"]
        table = (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
                 + " (" + g.count().astype(str) + ")").unstack("k")
        print(f"\nQWK, {label} (mean ± std (n); full data = k -1, no validation used)\n{table}")


if __name__ == "__main__":
    main()
