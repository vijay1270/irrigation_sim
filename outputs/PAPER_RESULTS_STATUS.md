# Paper results status

The included sensor/closed-loop outputs are **software-validated simulation examples**, not final IEEE results.

The image dataset was not included in the delivered ZIP because of size. Therefore the final vision results must be regenerated locally after the real three-class dataset is restored and the leakage-safe manifest is built.

Before using any number in the manuscript:

1. run `python vision/build_real_manifest.py --max-per-class 1200`;
2. inspect `data/processed/manifest.csv` and confirm class provenance;
3. run `python experiments/run_vision_experiment.py --seeds 0,1,2,3,4 --max-per-class 1200`;
4. run the publication-scale closed-loop suite;
5. rerun `python report/generate_report.py`;
6. use only the newly generated tables/figures in the paper.
