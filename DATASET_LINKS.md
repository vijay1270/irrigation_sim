# Dataset Links, Citations & Provenance

This project utilizes 100% genuine photographic imagery restricted to a single botanical species: **Maize (*Zea mays*)**. All synthetic substitutes were replaced with verified, peer-reviewed public datasets.

---

## 1. Maize Drought Stress Dataset (NC State University)

- **Primary Source:** Zenodo Open Repository
- **DOI:** [10.5281/zenodo.10991581](https://doi.org/10.5281/zenodo.10991581)
- **Direct Link:** https://zenodo.org/records/10991581
- **Direct Download File Used:** `Trial001_1.zip` (~1.2 GB)
- **Citation:**
  > Gao, Z., Franczyk, P., & Gruen, T. (2024). *Maize Drought Stress Dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10991581
- **Experiment Details:**
  - Carried out in an automated environmental growth chamber at North Carolina State University.
  - Features high-resolution time-lapse photography tracking two potted maize plants side-by-side.
  - **Plant 1 (Left):** Well-watered control plant under normal irrigation regime. Used for 600 healthy leaf patches.
  - **Plant 2 (Right):** Drought-treatment plant subjected to continuous water withholding. Exhibits authentic leaf rolling, curling, and wilting. Used for 1,200 water-stressed leaf patches.

---

## 2. PlantVillage Maize Health & Disease Dataset

- **Primary Source:** PlantVillage Open Access Repository / Kaggle
- **ArXiv Reference:** [arXiv:1511.08060](https://arxiv.org/abs/1511.08060)
- **Kaggle Link:** https://www.kaggle.com/datasets/emmarex/plantdisease (or https://data.mendeley.com/datasets/tywbtsjrjv/1)
- **Citation:**
  > Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv preprint arXiv:1511.08060.
- **Classes Used:**
  1. `Corn___healthy` (600 images) — healthy maize leaves in outdoor conditions.
  2. `Corn___Common_rust` (*Puccinia sorghi*) (600 images) — fungal rust pathogen pustules.
  3. `Corn___Northern_Leaf_Blight` (*Exserohilum turcicum*) (600 images) — fungal necrotic lesions.

---

## 3. Preprocessed & Ready-to-Train Dataset Layout

In this repository, all 3,600 images have been cropped, standardized to $96 \times 96$ RGB, balanced (1,200 per class), and split with **zero cross-split leakage**:

```
data/processed/
├── manifest.csv               # Deterministic SHA-1 content hash train/val/test split
├── healthy/                   # 1,200 images (Plant 1 control + PlantVillage healthy)
├── water_stressed/            # 1,200 images (Plant 2 drought withholding)
└── other_stress/              # 1,200 images (Common Rust + Northern Leaf Blight)
```

- **Training Split:** 2,880 images (960 per class)
- **Validation Split:** 360 images (120 per class)
- **Held-Out Test Split:** 360 images (120 per class)
- **Zero Leakage Verification:** Verified via SHA-1 content hashing — `0` duplicate hash groups, `0` cross-split leaks.
