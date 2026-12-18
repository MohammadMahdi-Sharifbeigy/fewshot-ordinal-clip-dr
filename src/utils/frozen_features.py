"""E1: frozen CLIP RN50 image features, cached once, and the supports they are sampled with.

Cache: <results_root>/features/clip_rn50/{train,test}.pt, each a dict
    paths [N], grades [N], feats [N, V, 1024] (L2-normalised, fp32)
Train images get V = 1 + n_views views: the evaluation transform (centre crop) first, then
n_views random training augmentations (seeded); test images only the centre view.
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
                     batch_size: int = 64, limit: int | None = None) -> dict:
    """Extract (or load) the cached features of the train and test splits.

    limit: only the first `limit` images per split, not cached (smoke tests)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from src.data.datamodule import get_transform
    from src.data.mmrdr_dataset import MMRDRDataset
    from src.data.paths import resolve_image_root
    from src.models.clip_backbone import load_clip_model
    from src.utils.zero_shot import _find_data_dir

    out_dir = Path(results_root) / FEATURE_DIR
    files = {s: out_dir / f"{s}.pt" for s in ("train", "test")}
    if limit is None and not force and all(f.exists() for f in files.values()):
        return {s: torch.load(f) for s, f in files.items()}

    data_dir = Path(data_dir) if data_dir is not None else _find_data_dir()
    manifest = str(data_dir / "CFP_manifest.csv")
    root = resolve_image_root(manifest, None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = load_clip_model("RN50", device=device).eval()
    result = {}
    try:
        for split in ("train", "test"):
            views = [get_transform(224, is_train=False)] + ([get_transform(224, is_train=True)] * n_views if split == "train" else [])
            per_view, paths, grades = [], None, None
            for v, transform in enumerate(views):
                torch.manual_seed(1000 + v)                                # augmentation draws are seeded
                ds = MMRDRDataset(manifest, split_type=split, transform=transform, image_root=root)
                if limit is not None:
                    ds.df = ds.df.iloc[:limit].reset_index(drop=True)
                feats, p, g = [], [], []
                with torch.no_grad():
                    for image, grade, _, path in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
                        feats.append(F.normalize(model.encode_image(image.to(device)).float(), dim=-1).cpu())
                        p += list(path)
                        g.append(torch.as_tensor(grade))
                per_view.append(torch.cat(feats))
                if paths is None:
                    paths, grades = p, torch.cat(g).long()
                assert p == paths, "image order differs between views"
                print(f"{split}: view {v + 1}/{len(views)} done ({len(p)} images)")
            result[split] = {"paths": paths, "grades": grades, "feats": torch.stack(per_view, dim=1)}
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
    if limit is None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for s, f in files.items():
            torch.save(result[s], f)
    return result
