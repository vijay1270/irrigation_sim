# Sensor reliability and simulated irrigation

**A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation**

[Manuscript](IEEE_Crop_Stress_Paper.pdf) · [Results](outputs/results_report.md) · [Evidence by table](report/claims_matrix.md) · [Data sources](DATASET_LINKS.md)

The controller operates on a simulated moisture probe, electrical conductivity and a visual proxy drawn from simulated moisture. The maize CNN is an independent image experiment. The study did not operate a physical valve, benchmark a microcontroller or measure field savings.

![Closed-loop simulation and separate image benchmark](outputs/fig1_system_architecture.png)

## Reproduce the analysis

From the repository root, use Python 3.11 or 3.12 in an isolated environment. For simulation and archived predictions, the first six dependencies suffice. The full requirements include PyTorch for retraining.

```bash
python -m pip install -r requirements.txt
python run_all.py
python run_all.py --publication
python demo.py
```

The first run recomputes drift errors, paired water differences and image diagnostics from archived predictions. The publication run also regenerates 1,000 fault trials, the controller comparisons, ablations, severity sweeps, matched substitutions, gate trials and report. It overwrites generated files. The demo is a separate 140-hour example. For station replay and frozen CNN inference, follow [the data guide](DATASET_LINKS.md).

## What the comparison shows

| Policy | Weekly water (L/m²) | Time below 31% VWC |
| --- | ---: | ---: |
| Fixed timer | 14.580 | 0% |
| Sensor plus vision | 11.565 | 0% |
| Full controller | 12.133 | 0% |

Each policy ran on 20 paired four-week schedules. The timer applies 27 pulses from hour 24 through hour 648. Relative to this timer the full controller used 16.8% less water. It used 4.9% more than sensor plus vision (two-sided paired Wilcoxon p = 0.231). The simulations do not establish an incremental benefit from monitoring.

The empirical bucket model updates every 15 minutes. A flag selects a probe reading or observer estimate. With one probe its weight cancels. The score combines signed deficit, visual evidence and excess EC with coefficients 1.00, 0.45 and −0.30. It triggers above 0.18 after a four-hour cooldown. At target moisture and safe EC, a false stress confidence of 0.80 can trigger 11.48 minutes of irrigation. The alternative moisture gate is a separate sensitivity experiment.

The offline drift detector compares smoothed readings 24 hours apart. In the 0.35 VWC-point/h example, reconstruction reduced post-alarm RMSE from 10.18 to 0.70 points. The online controller uses a causal water-balance observer and separate alarm rules. Historical station replay tests injected faults only.

The internal five-seed CNN accuracy of 82.9% reflects one source-dependent split. Seed 0 labeled all 60 held-out chamber controls water-stressed and predicted no water stress in 6,065 external patches. Temperature scaling increased test ECE from 2.8% to 6.4% on average.

## Version history

The [previous implementation](https://github.com/vijay1270/irrigation_sim/tree/c0c1eb054bd15b123585662cd5ce0df44af99eb6) evaluated a different controller. The older Typst and TeX drafts and additional exploratory plots are historical. Use the linked manuscript and the [output index](outputs/README.md) for this analysis.
