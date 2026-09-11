"""Build a leakage-aware manifest from the user's real image folders.

No synthetic water-stress images are created. The expected three classes are:
healthy, water_stressed, other_stress.
"""
import argparse
import os
from pathlib import Path

from vision.dataset import build_manifest, make_leakage_safe_split, check_leakage, CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()
    manifest = build_manifest(base_dir, max_per_class=args.max_per_class, seed=args.seed)
    df = make_leakage_safe_split(manifest, base_dir=base_dir, seed=args.seed, save=True)
    diag = check_leakage(df)
    print(f"Manifest: {manifest}")
    print("Class counts:")
    print(df.groupby(["class", "split"]).size().unstack(fill_value=0))
    print("Leakage diagnostics:", diag)
    if diag["cross_split_group_leak"] or diag["cross_split_hash_leak"]:
        raise RuntimeError("Leakage detected across train/val/test splits. Fix group metadata before training.")
    print("Dataset source summary:")
    print(df.groupby(["dataset_source", "class"]).size())


if __name__ == "__main__":
    main()
