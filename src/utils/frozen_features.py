"""E1: frozen CLIP RN50 image features, cached once, and the supports they are sampled with.

Cache: <results_root>/features/clip_rn50/{train,test}.pt, each a dict
    paths [N], grades [N], feats [N, V, 1024] (L2-normalised, fp32)
Train images get V = 1 + n_views views: the evaluation transform (centre crop) first, then
n_views random training augmentations (seeded); test images only the centre view.
Each view is first saved on its own in <results_root>/features/clip_rn50/views/, so an
interrupted extraction resumes where it stopped.
"""
from pathlib import Path

import pandas as pd

from src.data.splitting import few_shot_split, patient_holdout

FEATURE_DIR = "features/clip_rn50"


def support_paths(df_train: pd.DataFrame, k: int, seed: int, full_val_fraction: float = 0.2) -> list[str]:
    """Training images of one (k, seed): the k-shot support of the main models (identical to
    data/DeepDRiD/splits for seeds 1-5, same sampler for any other seed), or for k = -1 the
    train part of the patient holdout used by full-data runs."""
    if k == -1:
        return patient_holdout(df_train, full_val_fraction, seed)[0]
    return few_shot_split(df_train, k, seed)[0]


def extract_features(results_root, n_views: int = 10, data_dir=None, force: bool = False,
                     batch_size: int = 64, limit: int | None = None, log_every: int = 5) -> dict:
    """Extract (or load) the cached features of the train and test splits.

    Every view is saved as soon as it is finished (<FEATURE_DIR>/views/<split>_v<NN>.pt), so an
    interrupted extraction resumes at the first missing view; view v is always the same images
    with the same seeded augmentation (v = 0: centre crop; v >= 1: training augmentation, seed
    1000 + v). When all views exist they are stacked into train.pt / test.pt. Progress is printed
    every `log_every` batches (flushed, so it streams into a notebook).

    limit: only the first `limit` images per split, nothing cached (smoke tests)."""
    import time

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from src.data.datamodule import get_transform
    from src.data.mmrdr_dataset import MMRDRDataset
    from src.data.paths import resolve_image_root
    from src.models.clip_backbone import load_clip_model
    from src.utils.zero_shot import _find_data_dir

    out_dir = Path(results_root) / FEATURE_DIR
    view_dir = out_dir / "views"
    files = {s: out_dir / f"{s}.pt" for s in ("train", "test")}
    if limit is None and not force and all(f.exists() for f in files.values()):
        print(f"features: loaded from {out_dir}", flush=True)
        return {s: torch.load(f) for s, f in files.items()}

    data_dir = Path(data_dir) if data_dir is not None else _find_data_dir()
    manifest = str(data_dir / "CFP_manifest.csv")
    root = resolve_image_root(manifest, None)
    plan = {"train": 1 + n_views, "test": 1}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    print(f"features: train {plan['train']} views, test 1 view, saved per view in {view_dir}", flush=True)
    result = {}
    try:
        for split, n in plan.items():
            per_view, paths, grades = [], None, None
            for v in range(n):
                vfile = view_dir / f"{split}_v{v:02d}.pt"
                if limit is None and not force and vfile.exists():
                    saved = torch.load(vfile)
                    print(f"{split} view {v + 1}/{n}: already saved, skipped", flush=True)
                else:
                    if model is None:
                        model = load_clip_model("RN50", device=device).eval()
                    torch.manual_seed(1000 + v)                            # augmentation draws are seeded
                    ds = MMRDRDataset(manifest, split_type=split, transform=get_transform(224, is_train=v > 0),
                                      image_root=root)
                    if limit is not None:
                        ds.df = ds.df.iloc[:limit].reset_index(drop=True)
                    feats, p, g, t0 = [], [], [], time.time()
                    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
                    with torch.no_grad():
                        for b, (image, grade, _, path) in enumerate(loader, 1):
                            feats.append(F.normalize(model.encode_image(image.to(device)).float(), dim=-1).cpu())
                            p += list(path)
                            g.append(torch.as_tensor(grade))
                            if b % log_every == 0 or b == len(loader):
                                el = time.time() - t0
                                left = el / len(p) * (len(ds) - len(p))
                                print(f"{split} view {v + 1}/{n}: {len(p)}/{len(ds)} images, "
                                      f"{el:.0f} s, about {left:.0f} s left in this view", flush=True)
                    saved = {"paths": p, "grades": torch.cat(g).long(), "feats": torch.cat(feats)}
                    if limit is None:
                        view_dir.mkdir(parents=True, exist_ok=True)
                        torch.save(saved, vfile)
                per_view.append(saved["feats"])
                if paths is None:
                    paths, grades = saved["paths"], saved["grades"]
                assert saved["paths"] == paths, "image order differs between views"
            result[split] = {"paths": paths, "grades": grades, "feats": torch.stack(per_view, dim=1)}
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
    if limit is None:
        for s, f in files.items():
            torch.save(result[s], f)
        print(f"features: saved {', '.join(str(f) for f in files.values())}", flush=True)
    return result
