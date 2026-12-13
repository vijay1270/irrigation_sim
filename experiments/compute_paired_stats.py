"""Exact paired two-sided Wilcoxon tests with zero differences excluded."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parents[1] / "outputs"

def exact_signed_rank(diff):
    """Double midranks to preserve ties, then count all sign assignments."""
    diff = np.asarray(diff, dtype=float)
    if not np.all(np.isfinite(diff)):
        raise ValueError("Nonfinite paired observations")
    d = diff[diff != 0]
    if not len(d):
        return 0, np.nan, np.nan
    ranks = np.rint(2 * rankdata(abs(d))).astype(int)
    obs = int(min(ranks[d < 0].sum(), ranks[d > 0].sum()))
    counts = [1]
    for rank in ranks:
        counts.extend([0] * rank)
        for i in range(len(counts)-1, rank-1, -1):
            counts[i] += counts[i-rank]
    return len(d), obs/2, min(1., 2*sum(counts[:obs+1]) / (2**len(d)))

def run_paired_stats():
    df = pd.read_csv(OUT / "closed_loop_runs.csv")
    rows = []
    for metric in ("water_L_m2", "stress_hours_pct"):
        values = df.pivot(index="seed", columns="controller", values=metric)
        a = values["Proposed"]
        for name, b in values.drop(columns="Proposed").items():
            n, statistic, p = exact_signed_rank(a-b)
            rows.append(dict(metric=metric, controller=name, n_pairs=len(a), nonzero_pairs=n,
                             proposed_mean=a.mean(), other_mean=b.mean(), difference_mean=(a-b).mean(),
                             statistic=statistic, p_value=p))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "table6_paired_stats.csv", index=False)
    return result

if __name__ == "__main__":
    print(run_paired_stats().to_string(index=False))
