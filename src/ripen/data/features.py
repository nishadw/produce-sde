"""Image features from a frozen pretrained backbone, cached to disk once.

The JAX models never touch pixels: they read ``(D,)`` vectors per photo from
an ``.npz`` cache keyed by filename. Extraction needs the optional
``[features]`` extra (torch, torchvision, pillow); fine-tuning the backbone
is out of scope for the CPU path and is left as a documented option.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

BACKBONE_DIMS = {"resnet18": 512, "resnet50": 2048, "convnext_tiny": 768}


def load_feature_cache(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save_feature_cache(path: str | Path, feats: dict[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **feats)


class HashFeaturizer:
    """Deterministic stand-in for a backbone: features are a hash of the filename. For tests and smoke runs."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def __call__(self, paths: list[str]) -> dict[str, np.ndarray]:
        out = {}
        for p in paths:
            seed = int.from_bytes(hashlib.sha1(Path(p).name.encode()).digest()[:8], "little")
            out[Path(p).name] = np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)
        return out


def extract_features(
    paths: list[str],
    backbone: str = "resnet18",
    batch_size: int = 64,
    device: str = "cpu",
    image_size: int = 224,
    key_fn=None,
) -> dict[str, np.ndarray]:
    """Run a frozen ImageNet backbone over ``paths``; returns ``{key_fn(path): (D,) float32}``.

    ``key_fn`` defaults to the file name. Keys must be unique: a dataset that reuses file names across folders (the
    A2SL photos, ``day03/01_side.jpg``) must pass its own ``key_fn`` (``ripen.data.a2sl.photo_key``).
    Uses global-average-pooled features (the layer before the classifier).
    """
    key_fn = key_fn or (lambda p: Path(p).name)
    keys = [key_fn(p) for p in paths]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{len(keys) - len(set(keys))} duplicate feature keys; pass a key_fn that is unique per photo")
    import torch
    import torchvision
    from PIL import Image

    weights = {
        "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
        "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
        "convnext_tiny": torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    }[backbone]
    model = getattr(torchvision.models, backbone)(weights=weights)
    if backbone.startswith("resnet"):
        model.fc = torch.nn.Identity()
    else:
        model.classifier[-1] = torch.nn.Identity()
    model.eval().to(device)
    tf = weights.transforms()
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            chunk = paths[i : i + batch_size]
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in chunk]).to(device)
            f = model(x).float().cpu().numpy()
            for p, v in zip(chunk, f, strict=True):
                out[key_fn(p)] = v.astype(np.float32)
    return out


# ----- PCA whitening (generative photo emission, 2026-12-09) ------------------------------------------------------
def fit_feature_pca(items, k: int) -> dict[str, np.ndarray]:
    """Whitening PCA of the per-visit mean feature vectors of ``items`` (fit on training fruit only).

    A generative emission needs a fixed, low-dimensional photo space: with a learned projection the likelihood could
    grow without bound by shrinking the projection. Returns ``{"mean": (D,), "proj": (D, k)}``, ``z = (x - mean) @
    proj`` has zero mean and unit variance per component on ``items``.
    """
    xs = np.stack([v.feature_vector for it in items for v in it.visits if v.features is not None]).astype(np.float64)
    mean = xs.mean(0)
    _, s, vt = np.linalg.svd(xs - mean, full_matrices=False)
    sd = s[:k] / np.sqrt(len(xs))  # z.std(ddof=0) == 1 on the fitting set
    proj = vt[:k].T / np.maximum(sd, 1e-8)
    return {"mean": mean.astype(np.float32), "proj": proj.astype(np.float32)}


def apply_feature_pca(items, pca: dict[str, np.ndarray]):
    """``items`` with every visit's features replaced by its whitened PCA scores, shape ``(1, k)``."""
    from dataclasses import replace

    out = []
    for it in items:
        vs = [
            v if v.features is None else replace(v, features=((v.feature_vector - pca["mean"]) @ pca["proj"])[None])
            for v in it.visits
        ]
        out.append(replace(it, visits=vs))
    return out
