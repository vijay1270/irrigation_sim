"""Generate an honest, publication-oriented experiment report from outputs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"


def _read_csv(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None


def _read_json(name):
    p = OUT / name
    if not p.exists(): return None
    with p.open() as f: return json.load(f)


def main():
    OUT.mkdir(exist_ok=True)
    lines = []
    lines.append("# Sensor-Reliability-Aware Edge Intelligence — Experiment Report\n")
    lines.append("This report is generated from files in `outputs/`. It deliberately distinguishes measured/simulated results from target values and does not invent missing experiments.\n")

    vs = _read_json("vision_summary.json")
    if vs:
        lines.append("## Vision subsystem\n")
        ds = vs.get("dataset", {})
        lines.append(f"- Images used: **{ds.get('n_images', 'n/a')}**")
        lines.append(f"- Class counts: `{ds.get('class_counts', {})}`")
        lines.append(f"- Split counts: `{ds.get('split_counts', {})}`")
        lines.append(f"- Leakage diagnostics: `{ds.get('leakage_diagnostics', {})}`")
        model = vs.get("model", {})
        lines.append(f"- CNN parameters: **{model.get('parameters', 'n/a'):,}**" if isinstance(model.get('parameters'), int) else f"- CNN parameters: **{model.get('parameters', 'n/a')}**")
        lines.append(f"- MACs per 96×96 inference: **{model.get('macs', 'n/a'):,}**" if isinstance(model.get('macs'), int) else f"- MACs: **{model.get('macs', 'n/a')}**")
        agg = vs.get("aggregate", {})
        for metric in ["accuracy", "f1_macro", "accuracy_calibrated", "ece_calibrated"]:
            if f"{metric}_mean" in agg:
                lines.append(f"- {metric}: **{agg[f'{metric}_mean']:.4f} ± {agg.get(f'{metric}_std', 0):.4f}**")
        prov_path = BASE / "data" / "dataset_provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.exists() else None
        if prov and prov.get("verified_real"):
            lines.append(f"- Dataset provenance: **Verified Real ({prov.get('dataset_name', 'Maize')})**")
            lines.append(f"  - Water stress source: {prov['classes']['water_stressed'].get('source')} (DOI: {prov['classes']['water_stressed'].get('doi')})")
            lines.append(f"  - Healthy source: Zenodo well-watered control + PlantVillage Maize")
            lines.append(f"  - Other stress source: PlantVillage Maize (Common Rust + Northern Leaf Blight)")
            lines.append("\n**Dataset provenance:** Images are verified genuine photographic Maize (*Zea mays*) data from peer-reviewed repositories (Zenodo DOI 10.5281/zenodo.10991581 & PlantVillage).\n")
        else:
            lines.append("\n**Vision caveat:** the paper may claim real water-stress recognition only when `water_stressed` images are independently verified as real drought/stress observations. A folder name alone is not evidence of provenance.\n")

    sensor = _read_csv("table3_fault_detection.csv")
    if sensor is not None:
        lines.append("## Sensor fault detection\n")
        lines.append(sensor.to_markdown(index=False, floatfmt=".3f"))
        lines.append("")
        lines.append("The five evaluated fault modes are drift, stuck-at, spike/outlier, elevated noise, and complete failure. The traces are simulated, so these metrics characterize the detector under the stated fault model rather than field sensor behavior.\n")

    closed = _read_csv("table5_water_stress_summary.csv")
    if closed is not None:
        lines.append("## Closed-loop comparison\n")
        lines.append(closed.to_markdown(index=False, floatfmt=".3f"))
        lines.append("")

    abl = _read_csv("table_ablation.csv")
    if abl is not None:
        lines.append("## Ablation study\n")
        lines.append(abl.to_markdown(index=False, floatfmt=".3f"))
        lines.append("")

    prov_path = BASE / "data" / "dataset_provenance.json"
    prov_verified = False
    if prov_path.exists():
        try:
            prov_verified = bool(json.loads(prov_path.read_text()).get("verified_real", False))
        except Exception:
            pass

    lines.append("## Publication-readiness checklist\n")
    checks = [
        ("Leakage-safe split", bool(vs and vs.get("dataset", {}).get("leakage_diagnostics", {}).get("cross_split_group_leak", 1) == 0 and vs.get("dataset", {}).get("leakage_diagnostics", {}).get("cross_split_hash_leak", 1) == 0)),
        ("Multi-seed vision evaluation", bool(vs and len(vs.get("seeds", [])) >= 5)),
        ("Real water-stress provenance independently verified", prov_verified),
        ("Ablation study completed", abl is not None),
        ("Multi-fault closed-loop study completed", closed is not None),
        ("Physical edge latency measured", False),
    ]
    lines.append("| Item | Status |")
    lines.append("|---|---|")
    for name, ok in checks:
        lines.append(f"| {name} | {'✅' if ok else '⚠️'} |")
    lines.append("\nA ⚠️ is not a software failure. It means the evidence needed for a defensible IEEE claim is still missing and should not be replaced by an assumed number.\n")

    lines.append("## Figures\n")
    for fname in sorted(OUT.glob("fig*.png")):
        lines.append(f"- `{fname.name}`")

    path = OUT / "results_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")
    return path


if __name__ == "__main__":
    main()
