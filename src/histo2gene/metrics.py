"""Evaluation metrics, shared by the probe and fine-tuning code.

Primary metric (HEST-Benchmark): per-gene Pearson r computed on all test spots of a fold pooled
together, then averaged over genes. Secondary metrics, added after the literature review
(docs/background/design_rationale.md, section 6):

    spearman      per-gene Spearman rho (robust to zero-inflated, heavy-tailed log1p counts)
    pearson_slide per-gene Pearson computed within each test slide, then averaged over slides.
                  Pooled correlations can be inflated by between-slide differences (Dip & Zhang 2026).
    mse_z         per-gene MSE after z-scoring both arrays with the *true* test mean/sd (calibration)
    var_ratio     per-gene variance of predictions / variance of truth; << 1 flags over-smoothed
                  output that Pearson does not penalise (Zhu et al. 2025, Stem)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def pearson_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson r for each column; NaN where either vector is constant."""
    yt = y_true - y_true.mean(0)
    yp = y_pred - y_pred.mean(0)
    denom = np.sqrt((yt ** 2).sum(0) * (yp ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (yt * yp).sum(0) / denom
    r[denom == 0] = np.nan
    return r


def spearman_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Spearman rho per column (Pearson on average ranks, so ties are handled)."""
    return pearson_per_gene(rankdata(y_true, axis=0), rankdata(y_pred, axis=0))


def mse_z_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    mu, sd = y_true.mean(0), y_true.std(0)
    sd = np.where(sd > 0, sd, np.nan)
    return (((y_pred - mu) / sd - (y_true - mu) / sd) ** 2).mean(0)


def var_ratio_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    vt = y_true.var(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = y_pred.var(0) / vt
    out[vt == 0] = np.nan
    return out


def pearson_within_slides(y_true: np.ndarray, y_pred: np.ndarray, slides: np.ndarray) -> np.ndarray:
    """Per-gene Pearson computed inside each slide, then averaged over slides (NaN-aware)."""
    rs = [pearson_per_gene(y_true[slides == s], y_pred[slides == s]) for s in np.unique(slides)
          if (slides == s).sum() > 2]
    if not rs:
        return np.full(y_true.shape[1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN gene -> NaN, no warning
        return np.nanmean(np.stack(rs), axis=0)


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray, slides: np.ndarray | None = None) -> pd.DataFrame:
    """One row per gene with every metric above. `slides` gives the test sample of each spot."""
    out = {
        "pearson": pearson_per_gene(y_true, y_pred),
        "spearman": spearman_per_gene(y_true, y_pred),
        "mse_z": mse_z_per_gene(y_true, y_pred),
        "var_ratio": var_ratio_per_gene(y_true, y_pred),
    }
    out["pearson_slide"] = (pearson_within_slides(y_true, y_pred, slides) if slides is not None
                            else out["pearson"].copy())
    return pd.DataFrame(out)


METRICS = ["pearson", "spearman", "pearson_slide", "mse_z", "var_ratio"]


def summarise(per_gene: pd.DataFrame, by: str = "fold") -> dict:
    """Mean over genes within each fold, then mean and sd over folds, for every metric present."""
    fold_means = per_gene.groupby(by)[[m for m in METRICS if m in per_gene]].mean()
    out = {}
    for m in fold_means:
        out[f"{m}_mean"] = float(fold_means[m].mean())
        out[f"{m}_std"] = float(fold_means[m].std(ddof=0))
    out["fold_means"] = fold_means["pearson"].round(6).tolist() if "pearson" in fold_means else []
    return out
