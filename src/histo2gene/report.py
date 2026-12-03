"""Collect results into tables and figures.

    python -m histo2gene.report            # writes results/tables/*.csv and results/figures/*.png

Tables
    probe_summary.csv        one row per task x encoder x variant: every metric (mean +/- sd over folds)
    reproduction.csv         our 'hest_ctx0' Pearson next to the published HEST-Benchmark numbers
    context_gain.csv         per gene: Pearson of each context / control variant minus hest_ctx0
    context_controls.csv     per task x encoder: ctx vs smooth vs shuffled vs slidemean, side by side
    baselines.csv            libsize / libsize_img baselines next to hest_ctx0 for the same task
    finetune_summary.csv     LoRA results (mean over seeds, seed sd, fold sd) next to the frozen probe
    comparisons.csv          paired tests within each task x encoder (cluster bootstrap over patients,
                             Nadeau-Bengio t-test, per-gene FDR when >= 6 folds), see stats.py
    comparisons_across_tasks.csv  Wilcoxon signed-rank over tasks for each comparison x encoder
    encoder_ranking.csv      Friedman + Nemenyi critical difference over tasks per variant, and the
                             Spearman correlation between encoder rankings under hest vs ridgecv (RQ2)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from .stats import across_tasks_wilcoxon, friedman_nemenyi, paired_compare

# Published HEST-Benchmark results (github.com/mahmoodlab/HEST README, table dated 03.04.26,
# Ridge + PCA-256, mean Pearson over the 50 most variable genes, averaged over folds).
PUBLISHED = {
    "resnet50":  {"IDC": .4739, "PRAD": .3044, "PAAD": .3880, "SKCM": .4821, "COAD": .2500, "READ": .0783, "CCRCC": .2252, "LUNG": .4949, "LYMPH_IDC": .2305},
    "phikon":    {"IDC": .5327, "PRAD": .3420, "PAAD": .4425, "SKCM": .5355, "COAD": .2623, "READ": .1532, "CCRCC": .2423, "LUNG": .5466, "LYMPH_IDC": .2373},
    "phikon_v2": {"IDC": .5408, "PRAD": .3545, "PAAD": .4455, "SKCM": .5554, "COAD": .2500, "READ": .1749, "CCRCC": .2659, "LUNG": .5419, "LYMPH_IDC": .2437},
    "uni":       {"IDC": .5890, "PRAD": .2943, "PAAD": .4807, "SKCM": .6346, "COAD": .2614, "READ": .1836, "CCRCC": .2400, "LUNG": .5464, "LYMPH_IDC": .2559},
    "uni2_h":    {"IDC": .5898, "PRAD": .3569, "PAAD": .5001, "SKCM": .6606, "COAD": .3015, "READ": .2223, "CCRCC": .2640, "LUNG": .5587, "LYMPH_IDC": .2727},
    "hoptimus0": {"IDC": .5976, "PRAD": .3848, "PAAD": .4911, "SKCM": .6454, "COAD": .3086, "READ": .2216, "CCRCC": .2676, "LUNG": .5590, "LYMPH_IDC": .2591},
    "hoptimus1": {"IDC": .6024, "PRAD": .3781, "PAAD": .4964, "SKCM": .6589, "COAD": .3195, "READ": .2421, "CCRCC": .2533, "LUNG": .5779, "LYMPH_IDC": .2774},
    "virchow2":  {"IDC": .5971, "PRAD": .3529, "PAAD": .4779, "SKCM": .6402, "COAD": .2581, "READ": .2074, "CCRCC": .2719, "LUNG": .5685, "LYMPH_IDC": .2568},
}

BASE = "hest_ctx0"
# (A, B) pairs compared within each task x encoder; B - A > 0 means B is better
PROBE_PAIRS = [
    (BASE, "ridgecv_ctx0"), (BASE, "ridgecvpg_ctx0"),                                   # RQ2
    (BASE, "hest_ctx6"), (BASE, "hest_ctx18"),                                         # RQ3
    ("hest_smooth6", "hest_ctx6"), ("hest_smooth18", "hest_ctx18"),                    # RQ3 controls
    ("hest_shuf6", "hest_ctx6"), ("hest_shuf18", "hest_ctx18"),
]


def _load_json(paths):
    return pd.DataFrame([json.loads(p.read_text()) for p in paths]) if paths else pd.DataFrame()


def _variant(row) -> str:
    if isinstance(row.get("variant"), str):
        return row["variant"]
    return f"{row['method']}_ctx{row['context']}"  # results written before the variant field existed


def _per_gene(results_root: Path, task: str, encoder: str, variant: str) -> pd.DataFrame | None:
    p = results_root / "probe" / task / encoder / variant / "per_gene.csv"
    return pd.read_csv(p) if p.exists() else None


def _finetune_per_gene(results_root: Path) -> dict[tuple[str, str, str], pd.DataFrame]:
    """(task, encoder, tag) -> per-gene head metrics averaged over seeds, one row per fold x gene."""
    out: dict[tuple[str, str, str], list] = {}
    for p in (results_root / "finetune").glob("*/*/*/seed*/fold*/per_gene.csv"):
        fold_dir, seed_dir, tag_dir, enc_dir, task_dir = p.parent, p.parents[1], p.parents[2], p.parents[3], p.parents[4]
        d = pd.read_csv(p)
        d["fold"] = int(fold_dir.name.removeprefix("fold"))
        d["seed"] = seed_dir.name
        out.setdefault((task_dir.name, enc_dir.name, tag_dir.name), []).append(d)
    res = {}
    for k, frames in out.items():
        d = pd.concat(frames)
        cols = [c for c in d if c.startswith("head_")]
        res[k] = d.groupby(["fold", "gene"])[cols].mean().reset_index().rename(columns=lambda c: c.removeprefix("head_"))
    return res


def build(results_root: Path) -> dict[str, pd.DataFrame]:
    out = {}
    probe = _load_json(sorted((results_root / "probe").glob("*/*/*/summary.json")))
    if not probe.empty:
        probe["variant"] = [_variant(r) for _, r in probe.iterrows()]
        metric_cols = [c for c in probe if c.endswith("_mean") or c.endswith("_std")]
        out["probe_summary"] = probe[["task", "encoder", "variant", *metric_cols, "n_nan_genes"]] \
            .sort_values(["task", "variant", "pearson_mean"], ascending=[True, True, False])

        base = probe[probe.variant == BASE].copy()
        base["published"] = [PUBLISHED.get(e, {}).get(t) for e, t in zip(base.encoder, base.task)]
        base["diff"] = base.pearson_mean - base.published
        out["reproduction"] = base[["task", "encoder", "pearson_mean", "published", "diff"]]

        # per-gene context gain for every context/control variant against hest_ctx0
        rows = []
        for (task, enc), g in probe.groupby(["task", "encoder"]):
            ref = _per_gene(results_root, task, enc, BASE)
            if ref is None:
                continue
            r0 = ref.groupby("gene").pearson.mean()
            for v in g.variant:
                if v == BASE or not v.startswith(("hest_ctx", "hest_shuf", "hest_smooth", "hest_slidemean")):
                    continue
                r1 = _per_gene(results_root, task, enc, v).groupby("gene").pearson.mean()
                rows.append(pd.DataFrame({"task": task, "encoder": enc, "variant": v, "gene": r0.index,
                                          "r_no_ctx": r0.values, "r_ctx": r1.reindex(r0.index).values}))
        if rows:
            cg = pd.concat(rows)
            cg["gain"] = cg.r_ctx - cg.r_no_ctx
            out["context_gain"] = cg.sort_values("gain", ascending=False)

        ctx = probe[probe.variant.str.match(r"hest_(ctx|shuf|smooth|slidemean)")]
        if ctx.variant.nunique() > 1:
            cc = ctx.pivot_table(index=["task", "encoder"], columns="variant",
                                 values=["pearson_mean", "pearson_slide_mean"])
            cc.columns = [f"{v}:{m.removesuffix('_mean')}" for m, v in cc.columns]
            out["context_controls"] = cc.sort_index(axis=1).reset_index()

        lib = probe[probe.method.isin(["libsize", "libsize_img"])] if "method" in probe else pd.DataFrame()
        if not lib.empty:
            ref = base.groupby("task").pearson_mean.max().rename("best_hest_ctx0")
            out["baselines"] = lib[["task", "encoder", "variant", "pearson_mean", "pearson_slide_mean"]] \
                .merge(ref, on="task", how="left")

        out.update(_comparisons(results_root, probe))
        out.update(_rankings(probe))

    ft = _load_json(sorted((results_root / "finetune").glob("*/*/*/summary.json")))
    if not ft.empty:
        if not probe.empty:
            frozen = probe[probe.variant == BASE][["task", "encoder", "pearson_mean"]] \
                .rename(columns={"pearson_mean": "frozen_probe"})
            ft = ft.merge(frozen, on=["task", "encoder"], how="left")
            ft["gain_head"] = ft.pearson_head_mean - ft.frozen_probe
        out["finetune_summary"] = ft
    return out


def _comparisons(results_root: Path, probe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    for (task, enc), g in probe.groupby(["task", "encoder"]):
        have = set(g.variant)
        for a, b in PROBE_PAIRS:
            if a in have and b in have:
                res = paired_compare(_per_gene(results_root, task, enc, a), _per_gene(results_root, task, enc, b))
                rows.append({"task": task, "encoder": enc, "a": a, "b": b, **res})
    for (task, enc, tag), pg in _finetune_per_gene(results_root).items():
        ref = _per_gene(results_root, task, enc, BASE)
        if ref is not None:
            rows.append({"task": task, "encoder": enc, "a": BASE, "b": f"finetune:{tag}", **paired_compare(ref, pg)})
    if not rows:
        return {}
    comp = pd.DataFrame(rows)
    across = []
    for (enc, a, b), g in comp.groupby(["encoder", "a", "b"]):
        across.append({"encoder": enc, "a": a, "b": b, **across_tasks_wilcoxon(g.set_index("task")["diff"])})
    return {"comparisons": comp, "comparisons_across_tasks": pd.DataFrame(across)}


def _rankings(probe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    for v, g in probe[probe.encoder != "libsize"].groupby("variant"):
        scores = g.pivot_table(index="task", columns="encoder", values="pearson_mean")
        res = friedman_nemenyi(scores)
        rows.append({"variant": v, **{k: (json.dumps(x) if isinstance(x, dict) else x) for k, x in res.items()}})
    a = probe[probe.variant == BASE].groupby("encoder").pearson_mean.mean()
    b = probe[probe.variant == "ridgecv_ctx0"].groupby("encoder").pearson_mean.mean()
    common = a.index.intersection(b.index)
    if len(common) >= 3:
        rho = spearmanr(a[common], b[common]).statistic
        rows.append({"variant": "rank_agreement hest_ctx0 vs ridgecv_ctx0", "k": len(common),
                     "spearman_rho": float(rho)})
    return {"encoder_ranking": pd.DataFrame(rows)} if rows else {}


def figures(tables: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    if "reproduction" in tables and tables["reproduction"].published.notna().any():
        d = tables["reproduction"].dropna(subset=["published"])
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.scatter(d.published, d.pearson_mean, s=18)
        lo, hi = min(d.published.min(), d.pearson_mean.min()) - .02, max(d.published.max(), d.pearson_mean.max()) + .02
        ax.plot([lo, hi], [lo, hi], lw=1, color="grey", ls="--")
        ax.set(xlabel="Published HEST-Benchmark Pearson", ylabel="This reproduction", title="Reproduction check")
        fig.tight_layout()
        fig.savefig(fig_dir / "reproduction.png", dpi=200)
        plt.close(fig)
    if "context_gain" in tables:
        for variant, d in tables["context_gain"].groupby("variant"):
            fig, ax = plt.subplots(figsize=(5, 4.5))
            ax.scatter(d.r_no_ctx, d.r_ctx, s=8, alpha=.6)
            ax.plot([-.1, 1], [-.1, 1], lw=1, color="grey", ls="--")
            ax.set(xlabel="Pearson, patch only", ylabel=f"Pearson, {variant}", title="Per-gene effect of spatial context")
            fig.tight_layout()
            fig.savefig(fig_dir / f"context_gain_{variant}.png", dpi=200)
            plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", default="results")
    a = p.parse_args()
    root = Path(a.results_root)
    tables = build(root)
    (root / "tables").mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(root / "tables" / f"{name}.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(f"\n== {name} ==\n{df.head(30).to_string(index=False)}")
    figures(tables, root / "figures")


if __name__ == "__main__":
    main()
