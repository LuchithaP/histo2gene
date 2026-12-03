"""Linear probing of frozen embeddings -> gene expression, per HEST-Benchmark fold.

Methods (--method)
    hest         Exact HEST-Benchmark protocol: StandardScaler -> PCA(256) -> Ridge(alpha=100/(256*n_genes),
                 solver='lsqr', fit_intercept=False). alpha ~ 0.008: effectively unregularised.
                 Use this to reproduce published numbers.
    ridgecv      Same features, alpha tuned by grouped CV *inside* each outer training fold. Inner groups
                 are patients (data.patient_groups), so no patient sits on both sides of an inner split.
                 Grid 1e-3..1e5 (covers HEST's alpha); how often the choice hits a grid edge is logged.
                 --per-gene-alpha picks one alpha per gene instead of one shared alpha.
    libsize      Baseline without images: predict each gene from the spot's log total counts (true value,
                 so an upper bound on what sequencing depth alone explains). Saved under encoder "libsize".
    libsize_img  Two-stage baseline: embeddings -> log total counts (ridge) -> genes (linear). Shows how
                 much of a probe's score could come from predicting depth / cell density.

Spatial context (--context k, --context-mode)
    knn        concat own embedding with the mean of its k nearest spots on the same slide (main test).
               k=6 is the first Visium hexagonal ring (100 um), k=18 two rings.
    shuffled   control: concat with the mean of k *random* spots from the same slide.
    smooth     control: no context features; instead the k=0 predictions are smoothed over the same k
               nearest spots (0.5 * own + 0.5 * neighbour mean). If this matches knn, the "context gain"
               is smoothing of noisy, spatially smooth targets, not new morphological information.
    slidemean  control: every spot gets its slide's mean embedding (constant prediction per slide).
               Measures how much of the pooled Pearson is between-slide signal.

Targets (--target): log1p (HEST, default) or cp10k (library-size normalised, sensitivity analysis).

Every fitted step (scaler, PCA, alpha) uses training patients only. Metrics: see metrics.py.

Usage:
    python -m histo2gene.probe --task SKCM --encoder uni --method hest
    python -m histo2gene.probe --task SKCM --encoder uni --method hest --context 6 18 --context-mode knn shuffled smooth
    python -m histo2gene.probe --task SKCM --encoder uni --method hest --context-mode slidemean
    python -m histo2gene.probe --task SKCM --encoder uni --method ridgecv --per-gene-alpha
    python -m histo2gene.probe --task SKCM --encoder uni --method libsize libsize_img
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import (library_size, list_folds, load_expression, load_genes, load_split, patient_groups,
                   read_patch_meta)
from .embed import load_embeddings
from .metrics import all_metrics, pearson_per_gene, summarise  # noqa: F401  (pearson_per_gene re-exported)

METHODS = ("hest", "ridgecv", "libsize", "libsize_img")
CONTEXT_MODES = ("knn", "shuffled", "smooth", "slidemean")
_MODE_TAG = {"knn": "ctx", "shuffled": "shuf", "smooth": "smooth", "slidemean": "slidemean"}
RIDGECV_ALPHAS = tuple(np.logspace(-3, 5, 17))


def variant_name(method: str, context: int = 0, context_mode: str = "knn", target: str = "log1p") -> str:
    """hest_ctx0, hest_ctx6, hest_shuf6, hest_smooth6, hest_slidemean, ridgecv_ctx0_cp10k, ..."""
    if context_mode == "slidemean":
        name = f"{method}_slidemean"
    elif context == 0:
        name = f"{method}_ctx0"
    else:
        name = f"{method}_{_MODE_TAG[context_mode]}{context}"
    return name + ("" if target == "log1p" else f"_{target}")


# --------------------------------------------------------------------------- features
def _neighbour_index(coords: np.ndarray, k: int) -> np.ndarray | None:
    """(n, k_eff) indices of each spot's k nearest other spots, or None if the slide is too small."""
    k_eff = min(k, len(coords) - 1)
    if k_eff < 1:
        return None
    _, idx = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords).kneighbors(coords)
    return idx[:, 1:]  # drop self (column 0)


def context_features(emb: np.ndarray, coords: np.ndarray, k: int, mode: str = "knn",
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Spot features for one slide under a context mode (see module docstring)."""
    if mode == "slidemean":
        return np.repeat(emb.mean(0, keepdims=True), len(emb), axis=0)
    if k <= 0 or mode == "smooth":
        return emb
    if mode == "knn":
        idx = _neighbour_index(coords, k)
    elif mode == "shuffled":
        rng = rng or np.random.default_rng(0)
        n, k_eff = len(emb), min(k, len(emb) - 1)
        if k_eff < 1:
            idx = None
        else:  # k random other spots per spot (sampled from n-1 candidates, skipping self)
            r = rng.integers(0, n - 1, size=(n, k_eff))
            idx = r + (r >= np.arange(n)[:, None])
    else:
        raise ValueError(mode)
    ctx = emb if idx is None else emb[idx].mean(axis=1)
    return np.concatenate([emb, ctx], axis=1)


def smooth_predictions(pred: np.ndarray, coords: np.ndarray, slides: np.ndarray, k: int) -> np.ndarray:
    """0.5 * own prediction + 0.5 * mean prediction of the k nearest spots on the same slide."""
    out = pred.copy()
    for s in np.unique(slides):
        m = np.where(slides == s)[0]
        idx = _neighbour_index(coords[m], k)
        if idx is not None:
            out[m] = 0.5 * pred[m] + 0.5 * pred[m][idx].mean(axis=1)
    return out


@dataclass
class SplitArrays:
    X: np.ndarray            # features (n, d)
    Y: np.ndarray            # targets (n, n_genes)
    slides: np.ndarray       # sample_id per spot
    groups: np.ndarray       # patient group per spot
    coords: np.ndarray       # (n, 2)
    libsize: np.ndarray      # total counts per spot (all genes)


def load_split_arrays(task_dir: Path, emb_dir: Path | None, split: pd.DataFrame, genes: list[str],
                      context: int = 0, context_mode: str = "knn", target: str = "log1p",
                      groups_map: dict[str, str] | None = None, seed: int = 1,
                      need_libsize: bool = False) -> SplitArrays:
    X, Y, slides, groups, coords, libs = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    for _, r in split.iterrows():
        sid = str(r.sample_id)
        if emb_dir is not None:
            emb, barcodes, xy = load_embeddings(emb_dir, sid)
            X.append(context_features(emb, xy, context, context_mode, rng))
        else:  # libsize baseline: no embeddings needed
            barcodes, xy = read_patch_meta(task_dir / r.patches_path)
        Y.append(load_expression(task_dir / r.expr_path, genes, barcodes, target=target))
        if need_libsize:
            libs.append(library_size(task_dir / r.expr_path, barcodes))
        n = len(barcodes)
        slides += [sid] * n
        groups += [(groups_map or {}).get(sid, sid)] * n
        coords.append(np.asarray(xy)[:, :2])
    return SplitArrays(np.concatenate(X) if X else np.empty((sum(len(y) for y in Y), 0)),
                       np.concatenate(Y), np.array(slides), np.array(groups), np.concatenate(coords),
                       np.concatenate(libs) if libs else np.empty(0))


# --------------------------------------------------------------------------- regressors
def _pca_pipe(n_train: int, n_feat: int, latent_dim: int, seed: int) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("pca", PCA(n_components=min(latent_dim, n_train, n_feat), random_state=seed))])


def hest_alpha(n_components: int, n_genes: int) -> float:
    return 100 / (n_components * n_genes)


def fit_predict_hest(Xtr, ytr, Xte, latent_dim: int = 256, seed: int = 1) -> tuple[np.ndarray, dict]:
    pipe = _pca_pipe(len(Xtr), Xtr.shape[1], latent_dim, seed)
    Ztr, Zte = pipe.fit_transform(Xtr), pipe.transform(Xte)
    alpha = hest_alpha(Ztr.shape[1], ytr.shape[1])
    reg = Ridge(solver="lsqr", alpha=alpha, fit_intercept=False, max_iter=1000, random_state=seed)
    reg.fit(Ztr, ytr)
    return reg.predict(Zte), {"alpha": alpha}


def ridge_path(Ztr: np.ndarray, ytr: np.ndarray, Zev: np.ndarray, alphas) -> np.ndarray:
    """Ridge (with intercept) predictions on Zev for every alpha at once, via one SVD.

    Same objective as sklearn Ridge(alpha, fit_intercept=True): ||y - Zw - b||^2 + alpha ||w||^2.
    Returns (n_alphas, n_eval, n_genes).
    """
    zm, ym = Ztr.mean(0), ytr.mean(0)
    U, s, Vt = np.linalg.svd(Ztr - zm, full_matrices=False)
    UTy = U.T @ (ytr - ym)
    ZV = (Zev - zm) @ Vt.T
    return np.stack([ym + ZV @ ((s / (s ** 2 + a))[:, None] * UTy) for a in alphas])


def ridge_coef(Ztr: np.ndarray, ytr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights (d, n_genes) and intercept (n_genes,) of the same ridge as ridge_path."""
    zm, ym = Ztr.mean(0), ytr.mean(0)
    U, s, Vt = np.linalg.svd(Ztr - zm, full_matrices=False)
    w = Vt.T @ ((s / (s ** 2 + alpha))[:, None] * (U.T @ (ytr - ym)))
    return w, ym - zm @ w


def fit_predict_ridgecv(Xtr, ytr, Xte, groups, latent_dim: int = 256, seed: int = 1,
                        alphas=RIDGECV_ALPHAS, per_gene: bool = False) -> tuple[np.ndarray, dict]:
    """Ridge with alpha chosen by leave-one-group-out CV on the training spots (groups = patients).

    Scaler and PCA are fitted once on all outer-training spots before the inner split (documented
    simplification: unsupervised, uses no labels, and no outer-test data).
    """
    alphas = np.asarray(alphas, dtype=float)
    pipe = _pca_pipe(len(Xtr), Xtr.shape[1], latent_dim, seed)
    Ztr, Zte = pipe.fit_transform(Xtr), pipe.transform(Xte)
    n_genes = ytr.shape[1]
    uniq = np.unique(groups)
    if len(uniq) < 2:  # one training patient: grouped CV impossible -> fall back to HEST alpha
        a = hest_alpha(Ztr.shape[1], n_genes)
        return ridge_path(Ztr, ytr, Zte, [a])[0], {"alpha": a, "fallback": True, "edge_frac": None}

    scores = []  # (n_groups, n_alphas, n_genes)
    for g in uniq:
        tr, va = groups != g, groups == g
        P = ridge_path(Ztr[tr], ytr[tr], Ztr[va], alphas)
        scores.append(np.stack([pearson_per_gene(ytr[va], p) for p in P]))
    with np.errstate(invalid="ignore"):
        S = np.nanmean(np.stack(scores), axis=0)  # (n_alphas, n_genes)

    if per_gene:
        S_filled = np.where(np.isnan(S), -np.inf, S)
        best = S_filled.argmax(0)
        best[np.all(np.isnan(S), axis=0)] = len(alphas) // 2  # gene never scorable: middle of grid
    else:
        best = np.full(n_genes, int(np.nanargmax(np.nanmean(S, axis=1))))
    P = ridge_path(Ztr, ytr, Zte, alphas[np.unique(best)])
    col = {a: i for i, a in enumerate(np.unique(best))}
    pred = np.stack([P[col[b], :, j] for j, b in enumerate(best)], axis=1)
    edge = float(np.mean((best == 0) | (best == len(alphas) - 1)))
    chosen = alphas[best]
    info = {"alpha": float(np.median(chosen)) if per_gene else float(chosen[0]),
            "fallback": False, "edge_frac": edge, "per_gene": per_gene}
    if per_gene:
        info["alpha_per_gene"] = chosen.tolist()
    return pred, info


def fit_predict_libsize(lib_tr, ytr, lib_te) -> tuple[np.ndarray, dict]:
    reg = LinearRegression().fit(np.log1p(lib_tr)[:, None], ytr)
    return reg.predict(np.log1p(lib_te)[:, None]), {}


def fit_predict_libsize_img(Xtr, lib_tr, ytr, Xte, latent_dim: int = 256, seed: int = 1) -> tuple[np.ndarray, dict]:
    pipe = _pca_pipe(len(Xtr), Xtr.shape[1], latent_dim, seed)
    Ztr, Zte = pipe.fit_transform(Xtr), pipe.transform(Xte)
    a = hest_alpha(Ztr.shape[1], ytr.shape[1])
    lib_hat = ridge_path(Ztr, np.log1p(lib_tr)[:, None], Zte, [a])[0][:, 0]
    reg = LinearRegression().fit(np.log1p(lib_tr)[:, None], ytr)
    return reg.predict(lib_hat[:, None]), {"alpha": a}


# --------------------------------------------------------------------------- driver
def run_probe(task: str, encoder: str, data_root="data/hest-bench", emb_root="embeddings",
              results_root="results/probe", method: str = "hest", context: int = 0,
              latent_dim: int = 256, seed: int = 1, gene_list: str = "var_50genes.json",
              context_mode: str = "knn", target: str = "log1p", per_gene_alpha: bool = False) -> dict:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method.startswith("libsize"):
        context, context_mode = 0, "knn"
    task_dir = Path(data_root) / task
    enc_name = "libsize" if method == "libsize" else encoder
    emb_dir = None if method == "libsize" else Path(emb_root) / task / encoder
    genes = load_genes(task_dir, gene_list)
    groups_map = patient_groups(task_dir)
    variant = variant_name(method, context, context_mode, target)
    if method == "ridgecv" and per_gene_alpha:
        variant = variant.replace("ridgecv", "ridgecvpg", 1)
    out_dir = Path(results_root) / task / enc_name / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_ctx = 0 if context_mode == "smooth" else context
    need_lib = method.startswith("libsize")

    rows, infos = [], []
    for k in list_folds(task_dir):
        tr, te = load_split(task_dir, k)
        A = load_split_arrays(task_dir, emb_dir, tr, genes, feat_ctx, context_mode, target, groups_map, seed, need_lib)
        B = load_split_arrays(task_dir, emb_dir, te, genes, feat_ctx, context_mode, target, groups_map, seed, need_lib)
        if method == "hest":
            pred, info = fit_predict_hest(A.X, A.Y, B.X, latent_dim, seed)
        elif method == "ridgecv":
            pred, info = fit_predict_ridgecv(A.X, A.Y, B.X, A.groups, latent_dim, seed, per_gene=per_gene_alpha)
        elif method == "libsize":
            pred, info = fit_predict_libsize(A.libsize, A.Y, B.libsize)
        else:
            pred, info = fit_predict_libsize_img(A.X, A.libsize, A.Y, B.X, latent_dim, seed)
        if context_mode == "smooth" and context > 0:
            pred = smooth_predictions(pred, B.coords, B.slides, context)
        m = all_metrics(B.Y, pred, B.slides)
        m.insert(0, "gene", genes)
        m.insert(0, "fold", k)
        rows.append(m)
        infos.append({"fold": k, "n_train": len(A.Y), "n_test": len(B.Y),
                      "n_train_groups": int(len(np.unique(A.groups))), **info})
        np.savez_compressed(out_dir / f"preds_fold{k}.npz", pred=pred.astype(np.float32), true=B.Y,
                            slides=B.slides, coords=B.coords)
        short = {kk: v for kk, v in info.items() if kk != "alpha_per_gene"}
        print(f"[probe] {task}/{enc_name}/{variant} fold {k}: n_train={len(A.Y)} n_test={len(B.Y)} "
              f"r={np.nanmean(m.pearson):.4f} r_slide={np.nanmean(m.pearson_slide):.4f} {short}")

    per_gene = pd.concat(rows)
    per_gene.to_csv(out_dir / "per_gene.csv", index=False)
    summary = {"task": task, "encoder": enc_name, "method": method, "variant": variant,
               "context": context, "context_mode": context_mode, "target": target,
               "per_gene_alpha": per_gene_alpha, **summarise(per_gene),
               "n_nan_genes": int(per_gene.pearson.isna().sum()), "folds": infos}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[probe] {task}/{enc_name}/{variant}: {summary['pearson_mean']:.4f} +/- {summary['pearson_std']:.4f}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", nargs="+", required=True)
    p.add_argument("--encoder", nargs="+", required=True)
    p.add_argument("--method", nargs="+", default=["hest"], choices=METHODS)
    p.add_argument("--context", nargs="+", type=int, default=[0])
    p.add_argument("--context-mode", nargs="+", default=["knn"], choices=CONTEXT_MODES)
    p.add_argument("--target", nargs="+", default=["log1p"], choices=["log1p", "cp10k"])
    p.add_argument("--per-gene-alpha", action="store_true", help="ridgecv: one alpha per gene")
    p.add_argument("--data-root", default="data/hest-bench")
    p.add_argument("--emb-root", default="embeddings")
    p.add_argument("--results-root", default="results/probe")
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    done = set()
    for t in a.task:
        for e in a.encoder:
            for m in a.method:
                for tgt in a.target:
                    for mode in a.context_mode:
                        for c in ([0] if mode == "slidemean" else a.context):
                            key = (t, "libsize" if m == "libsize" else e, variant_name(m, c, mode, tgt))
                            if m.startswith("libsize"):
                                key = (t, key[1], variant_name(m, 0, "knn", tgt))
                            if key in done:  # e.g. ctx0 under several modes, libsize for several encoders
                                continue
                            done.add(key)
                            run_probe(t, e, a.data_root, a.emb_root, a.results_root, m, c, a.latent_dim, a.seed,
                                      context_mode=mode, target=tgt, per_gene_alpha=a.per_gene_alpha)


if __name__ == "__main__":
    main()
