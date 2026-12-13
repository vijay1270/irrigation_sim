# Study data and reproduction

## Maize images

- [S. Banerjee, Maize-Drought-Stress-Dataset-Raw](https://doi.org/10.5281/zenodo.10991581). Two regions of Trial001_1 provide 1,200 drought and 600 control patches. Labels follow treatment assignment. No individual plant identity or visible wilt is assumed.
- [PlantVillage](https://arxiv.org/abs/1511.08060). The maize subset contributes 600 healthy, 600 common rust and 600 northern leaf blight images.
- [S. Zhuang, A maize leaf image dataset with three water treatment levels](https://doi.org/10.17632/w77b87fvct.1). The external test set has 6,065 patches. Treatment IDs are retained. No equivalent disease class is available.

The processed split has 2,880 training, 360 validation and 360 test images. It uses temporal blocks within chamber sequences and shuffled partitions within PlantVillage groups. There are no exact duplicate hashes across partitions. All five source groups overlap. The split does not test independence by plant or source.

Run from the repository root with the supplied seed-0 checkpoint. The second command needs the extracted external testData.npy and testLabel.npy files. It writes analysis/data/external_predictions.csv. Output indices 0, 1 and 2 denote healthy, water-stressed and biotic predictions.

```bash
python analysis/vision_eval.py outputs/model_seed0.pt analysis/internal_test_manifest.csv seed0_predictions.csv
python analysis/external_vision.py outputs/model_seed0.pt /path/to/extracted/test
```

Optional retraining with PyTorch and the original processed images and groups.csv uses `python run_all.py --train`. Use a separate working copy since training replaces the checkpoint, timings and internal summaries. Archived prediction CSVs remain fixed until regenerated. Hardware and library versions may affect results.

## Station replay

Download the following files from [NOAA USCRN Hourly02, 2024](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/2024/) into analysis/data and run `python run_all.py --stations`. The file hashes below identify the versions used for the analysis.

```text
fa979f970a630f23774ce14746711c6108992ed1d6e7843be8d4a43e40fd882e  CRNH0203-2024-IL_Champaign_9_SW.txt
5adef0cd30b0a41d6b339245413c8abec3508e5006538c991b67f26a865c413a  CRNH0203-2024-NE_Lincoln_11_SW.txt
e69ab5ee2baed1a0a6c8cae04e700d46790b3ce229c3efd58baf0bd4b238bb2f  CRNH0203-2024-NE_Lincoln_8_ENE.txt
```

The replay uses 56 nonoverlapping 96-hour windows from May through August, each split equally into fit and evaluation periods. The shallower and deeper channels are 5/10 cm at Champaign 9 SW and Lincoln 11 SW, and 20/50 cm at Lincoln 8 ENE. Each condition covers 2,688 evaluation hours. The original recorded series is the reference, with no independent labels for naturally occurring faults.
