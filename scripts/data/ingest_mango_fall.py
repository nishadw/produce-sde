"""Ingest the Fall 2026 mango batch (``scripts/data/download_mango_fall.py``) into manifests and a feature cache.

* ``data/manifests/mango_fall_photos.csv``: fruit, photo day (0, 2, ..., 8), view (1-3), path
* ``data/manifests/mango_fall_fruit.csv``: fruit, cut day (photo-day units), and the means / sds over the 7 x 7 flesh
  grid of firmness, Brix, L*, a*, b* (blank cells are missing, not zero; firmness units are not recorded on the sheets)
* ``data/features/mango_fall_resnet18.npz``: ResNet-18 features of every photo, keyed by file name (with --features)

Sheet ``Sample k`` is fruit ``M<k>``; its ``Day`` counts the first session as day 1 while the photo files count it as
day 0, so cut day = sheet day - 1. The ingest checks that each fruit's last photo day equals its cut day.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PHOTO = re.compile(r"^M(\d{2})_D(\d+)_(\d)\.(?:JPG|jpg|jpeg|JPEG)$")
PROPS = {"firmness": "Firmness", "brix": "Sweetness", "L": "Color L*", "a": "Color a*", "b": "Color b*"}


def grid_values(df: pd.DataFrame, label: str) -> np.ndarray:
    """The A-G x 1-7 cells under the block titled ``label`` (any column), blanks dropped."""
    hits = [(r, c) for c in range(df.shape[1]) for r in range(df.shape[0]) if str(df.iat[r, c]).startswith(label)]
    for r0, c in hits:  # notes can start with the same word: take the first title with an A-G grid under it
        rows = [r for r in range(r0 + 1, min(r0 + 15, df.shape[0])) if str(df.iat[r, c]).strip() in list("ABCDEFG")]
        if len(rows) == 7:
            block = df.iloc[rows, c + 1 : c + 8].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            return block[np.isfinite(block)]
    return np.array([])


def fruit_table(xlsx: Path) -> pd.DataFrame:
    x = pd.ExcelFile(xlsx)
    out = []
    for sheet in x.sheet_names:
        k = int(re.findall(r"\d+", sheet)[0])
        df = x.parse(sheet, header=None)
        day_cells = [(r, c) for c in range(df.shape[1]) for r in range(3) if str(df.iat[r, c]).strip() == "Day"]
        r, c = day_cells[0]
        row = {"fruit": k, "cut_day": int(float(df.iat[r, c + 1])) - 1}
        for key, label in PROPS.items():
            v = grid_values(df, label)
            row[key], row[f"{key}_sd"], row[f"{key}_n"] = (
                (v.mean(), v.std(), len(v)) if len(v) else (np.nan,) * 2 + (0,)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values("fruit").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mango_fall")
    ap.add_argument("--features", action="store_true", help="also extract ResNet-18 features")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    root = Path(a.root)
    photos = []
    for p in sorted((root / "photos").glob("*/*")):
        m = PHOTO.match(p.name)
        if m:
            photos.append({"fruit": int(m[1]), "day": int(m[2]), "view": int(m[3]), "path": str(p)})
    ph = pd.DataFrame(photos)
    fr = fruit_table(root / "Mango_Raw_Data_ID1-24.xlsx")
    last = ph.groupby("fruit").day.max()
    fr["last_photo_day"] = fr.fruit.map(last)
    bad = fr[fr.last_photo_day != fr.cut_day]
    if len(bad):
        print("WARNING: last photo day != cut day for", bad[["fruit", "cut_day", "last_photo_day"]].to_dict("records"))
    man = Path("data/manifests")
    man.mkdir(parents=True, exist_ok=True)
    ph.to_csv(man / "mango_fall_photos.csv", index=False)
    fr.to_csv(man / "mango_fall_fruit.csv", index=False)
    print(
        f"{len(ph)} photos of {ph.fruit.nunique()} fruit; cut days {fr.cut_day.value_counts().sort_index().to_dict()}"
    )
    print(fr[["fruit", "cut_day", "firmness", "firmness_n", "brix", "L", "a", "b"]].round(2).to_string(index=False))
    if a.features:
        from ripen.data.features import extract_features, save_feature_cache

        feats = extract_features(list(ph.path), "resnet18", 32, a.device)
        save_feature_cache("data/features/mango_fall_resnet18.npz", feats)
        print(f"wrote data/features/mango_fall_resnet18.npz ({len(feats)} photos)")


if __name__ == "__main__":
    main()
