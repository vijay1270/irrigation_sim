# Results for IITCEE 2027, paper 1917

[Revised manuscript](../IEEE_Crop_Stress_Paper.pdf) · [Tables III–IX](results_report.md) · [Evidence by table](../report/claims_matrix.md)

Run `python report/generate_report.py` from the repository root to rebuild the tables at manuscript precision. The source CSV and JSON files retain full numerical precision for reproducibility. Use the evidence index to map filenames to the paper.

- Table III reports means across trials. Figure 3 pools samples across trials.
- Table IV summarizes five seeds. Figure 4 shows seed 0.
- Table V reports reference CPU measurements. The archived run did not measure dynamic INT8 accuracy.
- Table VI compares the policies on matched four-week schedules. Table VII uses a separate ablation experiment.
- Table VIII averages across severity levels. Table IX uses the paired runs in `analysis/data/matched_runs.csv`.
- Figure 7 compares the default controller with a separate moisture gate using `analysis/data/gate.csv`.
