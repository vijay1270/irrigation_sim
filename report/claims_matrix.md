# Evidence by manuscript table

| Manuscript | Repository records | Interpretation |
| --- | --- | --- |
| I and II | References and vision/model.py | Literature comparison and CNN design |
| III and Figs. 2–3 | outputs/table3_fault_detection_with_ci.csv, outputs/table3_fault_detection.csv, analysis/checks.py | Trial means and SDs in the table, pooled precision, recall and F1 in the plot. Drift false alarms exclude the initial 24 hours. |
| Station replay | analysis/data/station_replay.csv and analysis/data/site_sensitivity.csv | Drift injected into recorded data. Substitution also changed 25.1% of untreated samples. |
| IV and Fig. 4 | outputs/vision_multiseed_metrics.csv, outputs/table_confusion.csv, analysis/data/internal_predictions.csv and analysis/data/external_predictions.csv | Five training seeds on a fixed split. The seed-0 internal predictions include 60 false stress classifications. |
| V | outputs/table4_inference_performance.csv | Host CPU timings and serialized state in KiB. Dynamic accuracy was unmeasured in the archive. New training evaluates it separately. |
| VI and Fig. 5 | outputs/closed_loop_runs.csv, outputs/table6_paired_stats.csv and outputs/demo_fault_summary.json | Six policies on 20 seeds. Tests exclude zero differences. The separate demo injects a positive bias for 72 hours. |
| VII and Fig. 6 | outputs/table_ablation_runs.csv and outputs/table_ablation_by_fault.csv | Four variants over 15 seeds. Pulse and trigger rules differ. |
| VIII | outputs/table_fault_severity.csv | Six conditions, four severities and ten seeds. The high and low stuck_at IDs in the controller code represent signed biases on the previous state. |
| IX | analysis/data/matched_runs.csv | Twelve one-factor changes plus default and no substitution, ten seeds each. Dropouts excluded. |
| Fig. 7 | analysis/data/gate.csv | Twenty paired seeds at three injected alert rates, with and without a moisture gate. |
