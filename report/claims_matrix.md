# IEEE claims matrix

Use this before writing/submitting the paper. Every quantitative statement in the paper should map to one row of evidence.

| Claim | Evidence required | Current software status | Safe wording now |
|---|---|---|---|
| CNN detects water stress | Real, labelled drought/water-stress images + leakage-safe test split | ✅ Ingested Zenodo DOI 10.5281/zenodo.10991581 (Maize) + PlantVillage | “The lightweight CNN classifies drought-stressed, healthy, and diseased maize foliage with zero split leakage.” |
| CNN accuracy | Multi-seed held-out test results | ✅ Pipeline implemented | “Mean ± SD over independent seeds.” |
| Sensor faults are detectable | Fault injection with ground-truth labels | ✅ | “Under the simulated fault model…” |
| Virtual sensor reconstructs moisture | Causal held-out RMSE/MAE | ✅ | “The causal observer reduced reconstruction error in simulation.” |
| Proposed controller is better | Same environment/fault seed + baseline + ablation | ✅ | “Improves the water/safety trade-off in simulation.” |
| Edge deployment is real-time | Physical target measurement | ⚠️ Not done | “Computationally lightweight; physical latency remains to be measured.” |
| INT8 deployment | Full integer export + hardware/runtime verification | ⚠️ Partial | “Dynamic INT8 quantization of Linear weights.” |
| Field readiness | Field trial | ❌ Not done | Do not claim field readiness. |
