"""
Package the irrigation_sim project into two distribution ZIP archives:
1. irrigation_sim_project_complete.zip (< 60 MB):
   Contains all codebase, IEEE paper manuscript, evaluation outputs, models,
   and the processed 3,600 photographic maize dataset (groups.csv + manifest.csv).
   Excludes raw downloads (data/raw/).
2. irrigation_sim_without_dataset.zip (< 10 MB):
   Contains all codebase, IEEE paper manuscript, evaluation outputs, models,
   and dataset provenance documentation (DATASET_LINKS.md).
   Excludes image data to permit lightweight distribution.
"""
from pathlib import Path
import zipfile
import sys

BASE_DIR = Path(r"c:\ieee_paper\irrigation_sim").resolve()
PARENT_DIR = BASE_DIR.parent

EXCLUDE_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
}
EXCLUDE_EXTS = {".pyc", ".pyo", ".pyd"}

def should_skip(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDE_DIRS:
            return True
    if path.suffix.lower() in EXCLUDE_EXTS:
        return True
    return False

def create_complete_zip():
    out_zip = PARENT_DIR / "irrigation_sim_project_complete.zip"
    print(f"Creating {out_zip.name}...")
    file_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in BASE_DIR.rglob("*"):
            if not p.is_file():
                continue
            if should_skip(p):
                continue
            rel = p.relative_to(BASE_DIR)
            rel_str = str(rel).replace("\\", "/")
            # Exclude raw dataset and old backups
            if rel_str.startswith("data/raw/") or \
               rel_str.startswith("data/processed_synthetic_backup/") or \
               rel_str.startswith("test_drought_crops/"):
                continue
            arcname = f"irrigation_sim/{rel_str}"
            zf.write(p, arcname=arcname)
            file_count += 1
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Done: {out_zip.name} ({file_count} files, {size_mb:.2f} MB)")

def create_without_dataset_zip():
    out_zip = PARENT_DIR / "irrigation_sim_without_dataset.zip"
    print(f"Creating {out_zip.name}...")
    file_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in BASE_DIR.rglob("*"):
            if not p.is_file():
                continue
            if should_skip(p):
                continue
            rel = p.relative_to(BASE_DIR)
            rel_str = str(rel).replace("\\", "/")
            # Exclude raw data, backup, test crops, and processed images
            if rel_str.startswith("data/raw/") or \
               rel_str.startswith("data/processed_synthetic_backup/") or \
               rel_str.startswith("test_drought_crops/"):
                continue
            if rel_str.startswith("data/processed/healthy/") or \
               rel_str.startswith("data/processed/water_stressed/") or \
               rel_str.startswith("data/processed/other_stress/"):
                continue
            arcname = f"irrigation_sim/{rel_str}"
            zf.write(p, arcname=arcname)
            file_count += 1
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Done: {out_zip.name} ({file_count} files, {size_mb:.2f} MB)")

if __name__ == "__main__":
    create_complete_zip()
    create_without_dataset_zip()
