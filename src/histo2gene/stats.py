"""Paired statistics for comparing probe / fine-tuning variants (design_rationale.md, section 6).

Within a task (one task x encoder, variant A vs B, per-gene results per fold):
    - the unit of resampling is the fold, i.e. the held-out patient (HEST folds are leave-one-patient-out),
      so a cluster bootstrap over folds gives a CI for the mean per-gene difference. With 2-4 patients
      per task the CI is wide; that is the honest answer, not a defect.
    - the Nadeau-Bengio corrected resampled t-test over fold differences (never the naive paired t-test;
      Dietterich 1998, Nadeau & Bengio 2003).
    - per-gene Wilcoxon tests across folds with Benjamini-Hochberg FDR, only when there are >= 6 folds.
Across tasks:
    - Wilcoxon signed-rank on task-level mean differences (two variants; Demsar 2006).
    - Friedman test + Nemenyi critical difference for several encoders (Demsar 2006).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Nemenyi q_alpha (alpha = 0.05) for k = 2..10 classifiers (Demsar 2006, Table 5a)
_NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN-aware)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * pv.size / (np.arange(pv.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(pv)
    out[order] = ranked
    q[ok] = out
    return q


def corrected_ttest(diffs: np.ndarray, n_train: float, n_test: float) -> tuple[float, float]:
    """Nadeau-Bengio corrected resampled t-test on per-fold differences. Returns (t, two-sided p)."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2 or d.var(ddof=1) == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


def paired_compare(a: pd.DataFrame, b: pd.DataFrame, metric: str = "pearson", n_boot: int = 5000,
                   seed: int = 0, n_train_test: tuple[float, float] | None = None) -> dict:
    """Compare variant B against A on the same task x encoder.

    a, b: per-gene tables with columns fold, gene, <metric>. Positive diff = B better (for Pearson).
    """
    m = a[["fold", "gene", metric]].merge(b[["fold", "gene", metric]], on=["fold", "gene"], suffixes=("_a", "_b"))
    m["diff"] = m[f"{metric}_b"] - m[f"{metric}_a"]
    fold_diff = m.groupby("fold")["diff"].mean().dropna()
    gene_diff = m.groupby("gene")["diff"].mean()
    out = {"n_folds": int(len(fold_diff)), "n_genes": int(gene_diff.notna().sum()),
           "mean_a": float(m.groupby("fold")[f"{metric}_a"].mean().mean()),
           "mean_b": float(m.groupby("fold")[f"{metric}_b"].mean().mean()),
           "diff": float(fold_diff.mean()) if len(fold_diff) else np.nan,
           "frac_genes_improved": float((gene_diff > 0).mean()) if len(gene_diff) else np.nan}
    if len(fold_diff) >= 2:
        rng = np.random.default_rng(seed)
        boots = rng.choice(fold_diff.values, size=(n_boot, len(fold_diff)), replace=True).mean(1)
        out["ci_low"], out["ci_high"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        n_tr, n_te = n_train_test or (len(fold_diff) - 1, 1)  # LOPO default: k-1 patients train, 1 test
        out["t_nb"], out["p_nb"] = corrected_ttest(fold_diff.values, n_tr, n_te)
    else:
        out.update(ci_low=np.nan, ci_high=np.nan, t_nb=np.nan, p_nb=np.nan)
    if len(fold_diff) >= 6:
        pw = m.pivot_table(index="gene", columns="fold", values="diff")
        p = [stats.wilcoxon(row.dropna()).pvalue if row.dropna().abs().sum() > 0 and row.notna().sum() >= 6 else np.nan
             for _, row in pw.iterrows()]
        out["n_genes_fdr05"] = int(np.nansum(bh_fdr(np.array(p)) < 0.05))
    return out


def across_tasks_wilcoxon(task_diffs: pd.Series) -> dict:
    d = task_diffs.dropna()
    if len(d) < 2 or (d == 0).all():
        return {"n_tasks": int(len(d)), "median_diff": float(d.median()) if len(d) else np.nan, "p_wilcoxon": np.nan}
    return {"n_tasks": int(len(d)), "median_diff": float(d.median()), "mean_diff": float(d.mean()),
            "n_tasks_improved": int((d > 0).sum()), "p_wilcoxon": float(stats.wilcoxon(d).pvalue)}


def friedman_nemenyi(scores: pd.DataFrame) -> dict:
    """scores: rows = tasks, columns = methods (higher is better). Complete rows only."""
    s = scores.dropna()
    k, n = s.shape[1], s.shape[0]
    if k < 3 or n < 2:
        return {"n_tasks": n, "k": k, "p_friedman": np.nan}
    ranks = s.rank(axis=1, ascending=False).mean()
    p = stats.friedmanchisquare(*[s[c].values for c in s]).pvalue
    q = _NEMENYI_Q05.get(k)
    cd = q * np.sqrt(k * (k + 1) / (6 * n)) if q else np.nan
    return {"n_tasks": n, "k": k, "p_friedman": float(p), "critical_difference": float(cd),
            "mean_ranks": ranks.sort_values().round(3).to_dict()}
