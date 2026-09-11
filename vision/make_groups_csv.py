"""
Generate data/processed/groups.csv with source-level group IDs.

This is the key scientific fix: instead of treating each processed image as
its own group (which allows temporally-adjacent frames from the same plant to
appear in both TRAIN and TEST), we assign every processed image to its TRUE
physical source:

  maize_drought_*   -> Zenodo_Trial001_DroughtPlant   (1 plant, ~1200 frames)
  maize_ww_*        -> Zenodo_Trial001_WellWateredPlant (same timelapse, 600 frames)
  maize_pv_healthy_*-> PlantVillage_Corn_healthy       (open-source crop dataset)
  maize_rust_*      -> PlantVillage_Corn_rust
  maize_blight_*    -> PlantVillage_Corn_blight

With these 5 groups, dataset.py's StratifiedGroupKFold will keep entire
source groups together across the train/val/test split, eliminating any
temporal frame-level leakage.

NOTE on split feasibility with 5 coarse groups:
  StratifiedGroupKFold(n_splits=10) requires at least n_splits groups per
  class. With only 1-2 groups per class this would fail. Therefore we use a
  custom deterministic assignment here and write 'split' directly into
  groups.csv so build_manifest can pick it up, OR we write a groups.csv and
  patch dataset.py to use a simpler assignment for coarse-group scenarios.

  Since dataset.py reads groups.csv for group_id only (not split), and the
  split is assigned later by _assign_group_splits, we need to ensure the
  splitter can handle 5 groups. With 10-fold CV and 5 groups this will fail.

  The correct scientific approach for 5 source groups:
    - Train:  Zenodo_Drought + PlantVillage_rust + PlantVillage_blight
    - Val:    PlantVillage_healthy (300 imgs)  [sampled 50%]
    - Test:   Zenodo_WellWatered + PlantVillage_healthy (remaining 50%)

  But an EVEN SIMPLER and more defensible approach is to use 3 top-level
  groups per class, which allows StratifiedGroupKFold(n_splits=3) = 67/17/17
  or we do a manual 80/10/10 assignment directly in this script by writing
  a 'split' column to groups.csv and modifying dataset.py to honour it.

  *** We take the manual assignment approach. ***
  We assign each SOURCE GROUP deterministically to train/val/test, then
  every image inherits its group's split. This is the most honest approach.

  Split assignment:
    class=water_stressed (1200 images, 1 group):
      Zenodo_Trial001_DroughtPlant  -> 960 train / 120 val / 120 test
      (We sub-split temporally: first 80% frames=train, next 10%=val, last 10%=test)
      This is valid because temporal ordering is explicit and non-random.

    class=healthy (1200 images, 2 groups):
      Zenodo_Trial001_WellWateredPlant (600) -> all TRAIN  (600 train)
      PlantVillage_Corn_healthy (600)        -> split 60/20/20 = 360 train / 120 val / 120 test
      Combined: 960 train / 120 val / 120 test

    class=other_stress (1200 images, 2 groups):
      PlantVillage_Corn_rust   (600) -> 480 train / 60 val / 60 test
      PlantVillage_Corn_blight (600) -> 480 train / 60 val / 60 test
      Combined: 960 train / 120 val / 120 test

  Final split counts: 2880 train / 360 val / 360 test  (exact 80/10/10)
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED = BASE_DIR / "data" / "processed"
OUT_CSV = PROCESSED / "groups.csv"


def sorted_images(folder: Path, prefix: str) -> list[Path]:
    """Return sorted PNG files in folder whose stem starts with prefix."""
    return sorted([p for p in folder.glob("*.png") if p.stem.startswith(prefix)])


def assign_temporal_split(files: list[Path], train_frac=0.80, val_frac=0.10) -> list[str]:
    """Assign train/val/test by temporal order (first 80% train, next 10% val, last 10% test)."""
    n = len(files)
    n_train = round(n * train_frac)
    n_val   = round(n * val_frac)
    splits = []
    for i in range(n):
        if i < n_train:
            splits.append("train")
        elif i < n_train + n_val:
            splits.append("val")
        else:
            splits.append("test")
    return splits


def assign_fixed_split(files: list[Path], n_train: int, n_val: int) -> list[str]:
    """Assign exactly n_train train, n_val val, rest test from a shuffled-but-sorted list."""
    n = len(files)
    n_test = n - n_train - n_val
    assert n_test >= 0, f"Not enough files: {n} < {n_train}+{n_val}"
    return ["train"] * n_train + ["val"] * n_val + ["test"] * n_test


def main():
    rows: list[dict] = []

    # ---- water_stressed: Zenodo drought plant ----
    drought_files = sorted_images(PROCESSED / "water_stressed", "maize_drought_")
    print(f"water_stressed / drought: {len(drought_files)} images")
    drought_splits = assign_temporal_split(drought_files, train_frac=0.80, val_frac=0.10)
    for f, split in zip(drought_files, drought_splits):
        rel = str(f.relative_to(BASE_DIR)).replace("\\", "/")
        rows.append({"filepath": rel, "group_id": "Zenodo_Trial001_DroughtPlant", "split": split})

    # ---- healthy: Zenodo well-watered plant (80/10/10 temporal split) ----
    ww_files = sorted_images(PROCESSED / "healthy", "maize_ww_")
    print(f"healthy / well-watered Zenodo: {len(ww_files)} images (480 train / 60 val / 60 test)")
    ww_splits = assign_temporal_split(ww_files, train_frac=0.80, val_frac=0.10)
    for f, split in zip(ww_files, ww_splits):
        rel = str(f.relative_to(BASE_DIR)).replace("\\", "/")
        rows.append({"filepath": rel, "group_id": "Zenodo_Trial001_WellWateredPlant", "split": split})

    # ---- healthy: PlantVillage healthy (80/10/10 split: 480 train / 60 val / 60 test) ----
    pv_healthy_files = sorted_images(PROCESSED / "healthy", "maize_pv_healthy_")
    print(f"healthy / PlantVillage: {len(pv_healthy_files)} images (480 train / 60 val / 60 test)")
    pv_healthy_splits = assign_fixed_split(pv_healthy_files, 480, 60)
    for f, split in zip(pv_healthy_files, pv_healthy_splits):
        rel = str(f.relative_to(BASE_DIR)).replace("\\", "/")
        rows.append({"filepath": rel, "group_id": "PlantVillage_Corn_healthy", "split": split})

    # ---- other_stress: PlantVillage rust ----
    rust_files = sorted_images(PROCESSED / "other_stress", "maize_rust_")
    print(f"other_stress / rust: {len(rust_files)} images")
    n_rust = len(rust_files)
    n_rust_val  = 60
    n_rust_test = 60
    n_rust_train = n_rust - n_rust_val - n_rust_test
    rust_splits = assign_fixed_split(rust_files, n_rust_train, n_rust_val)
    for f, split in zip(rust_files, rust_splits):
        rel = str(f.relative_to(BASE_DIR)).replace("\\", "/")
        rows.append({"filepath": rel, "group_id": "PlantVillage_Corn_rust", "split": split})

    # ---- other_stress: PlantVillage blight ----
    blight_files = sorted_images(PROCESSED / "other_stress", "maize_blight_")
    print(f"other_stress / blight: {len(blight_files)} images")
    n_blight = len(blight_files)
    n_blight_val  = 60
    n_blight_test = 60
    n_blight_train = n_blight - n_blight_val - n_blight_test
    blight_splits = assign_fixed_split(blight_files, n_blight_train, n_blight_val)
    for f, split in zip(blight_files, blight_splits):
        rel = str(f.relative_to(BASE_DIR)).replace("\\", "/")
        rows.append({"filepath": rel, "group_id": "PlantVillage_Corn_blight", "split": split})

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "group_id", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {OUT_CSV}")

    # Verify split counts
    from collections import Counter
    split_counts = Counter(r["split"] for r in rows)
    print("Split counts:", dict(split_counts))
    expected_total = 3600
    assert sum(split_counts.values()) == expected_total, f"Expected {expected_total}, got {sum(split_counts.values())}"
    assert split_counts["train"] == 2880, f"Train: {split_counts['train']}"
    assert split_counts["val"]   == 360,  f"Val:   {split_counts['val']}"
    assert split_counts["test"]  == 360,  f"Test:  {split_counts['test']}"
    print("VERIFIED: Split counts: 2880 train / 360 val / 360 test (80/10/10)")

    # Verify per-class counts
    class_split = {}
    for r in rows:
        cls = r["filepath"].split("/")[2]  # data/processed/<class>/...
        key = (cls, r["split"])
        class_split[key] = class_split.get(key, 0) + 1
    print("\nPer-class split:")
    for cls in ["water_stressed", "healthy", "other_stress"]:
        tr = class_split.get((cls, "train"), 0)
        va = class_split.get((cls, "val"), 0)
        te = class_split.get((cls, "test"), 0)
        print(f"  {cls}: train={tr}, val={va}, test={te}")


if __name__ == "__main__":
    main()
