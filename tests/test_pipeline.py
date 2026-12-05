"""Tests for histo2gene on a tiny synthetic HEST-style task (no downloads, CPU only).

    python -m pytest tests -q

The synthetic task mimics the HEST-Benchmark layout: 3 patients (P1 has two samples), leave-one-
patient-out folds, patch .h5 files with barcodes and coords, .h5ad count matrices and a gene list.
Expression depends on patch colour, so a working pipeline must find signal.
"""
from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from histo2gene import data, embed, encoders, finetune, gpu, metrics, probe, report, stats  # noqa: E402

N_GENES, N_TARGET = 60, 50
SAMPLES = {"S1a": "P1", "S1b": "P1", "S2": "P2", "S3": "P3"}


def _make_sample(task_dir: Path, sid: str, rng: np.random.Generator, side: int = 7, img: int = 224):
    import anndata as ad

    n = side * side
    xy = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2) * 200.0
    # smooth spatial field drives both colour and expression
    field = np.sin(xy[:, 0] / 400) + np.cos(xy[:, 1] / 500) + rng.normal(0, 0.1, n)
    imgs = np.zeros((n, img, img, 3), np.uint8)
    for i, f in enumerate(field):
        base = np.array([180 + 30 * f, 120 - 30 * f, 170], dtype=float)
        imgs[i] = np.clip(base + rng.normal(0, 8, (img, img, 3)), 0, 255)
    barcodes = np.array([f"{sid}_{i}" for i in range(n)], dtype="S")
    (task_dir / "patches").mkdir(parents=True, exist_ok=True)
    with h5py.File(task_dir / "patches" / f"{sid}.h5", "w") as f:
        f.create_dataset("img", data=imgs)
        f.create_dataset("barcode", data=barcodes[:, None])
        f.create_dataset("coords", data=xy)
    loadings = np.random.default_rng(123).normal(0, 1, N_GENES)  # same biology in every sample
    lam = np.exp(1.0 + 0.8 * np.outer(field, loadings) + rng.normal(0, 0.2, (n, N_GENES)))
    counts = rng.poisson(lam).astype(np.float32)
    a = ad.AnnData(counts, obs=pd.DataFrame(index=[b.decode() for b in barcodes]),
                   var=pd.DataFrame(index=[f"G{j}" for j in range(N_GENES)]))
    (task_dir / "adata").mkdir(parents=True, exist_ok=True)
    a.write_h5ad(task_dir / "adata" / f"{sid}.h5ad")


@pytest.fixture(scope="module")
def task(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("hest")
    task_dir = root / "SYN"
    rng = np.random.default_rng(0)
    for sid in SAMPLES:
        _make_sample(task_dir, sid, rng)
    rows = {sid: {"sample_id": sid, "patches_path": f"patches/{sid}.h5", "expr_path": f"adata/{sid}.h5ad"}
            for sid in SAMPLES}
    (task_dir / "splits").mkdir()
    patients = sorted(set(SAMPLES.values()))
    for k, p in enumerate(patients):
        te = [rows[s] for s, q in SAMPLES.items() if q == p]
        tr = [rows[s] for s, q in SAMPLES.items() if q != p]
        pd.DataFrame(tr).to_csv(task_dir / "splits" / f"train_{k}.csv", index=False)
        pd.DataFrame(te).to_csv(task_dir / "splits" / f"test_{k}.csv", index=False)
    (task_dir / "var_50genes.json").write_text(json.dumps({"genes": [f"G{j}" for j in range(N_TARGET)]}))
    return root


@pytest.fixture(scope="module")
def embedded(task, tmp_path_factory) -> Path:
    emb_root = tmp_path_factory.mktemp("emb")
    torch.manual_seed(0)
    embed.embed_task("SYN", "debug_vit", task, emb_root, device="cpu", batch_size=32, num_workers=0)
    return emb_root


# --------------------------------------------------------------------------- unit tests
def test_patient_groups_from_folds(task):
    g = data.patient_groups(task / "SYN")
    assert g["S1a"] == g["S1b"]
    assert len({g["S1a"], g["S2"], g["S3"]}) == 3


def test_patient_groups_override(task, tmp_path):
    t = tmp_path / "T"
    import shutil
    shutil.copytree(task / "SYN" / "splits", t / "splits")
    pd.DataFrame({"sample_id": list(SAMPLES), "patient": list(SAMPLES.values())}).to_csv(t / "patients.csv", index=False)
    assert data.patient_groups(t) == SAMPLES


def test_ridge_path_and_coef_match_sklearn():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(1)
    Z, Y, Zt = rng.normal(size=(200, 20)), rng.normal(size=(200, 5)), rng.normal(size=(30, 20))
    for a in (1e-3, 1.0, 100.0):
        ref = Ridge(alpha=a).fit(Z, Y)
        assert np.allclose(probe.ridge_path(Z, Y, Zt, [a])[0], ref.predict(Zt), atol=1e-8)
        w, b = probe.ridge_coef(Z, Y, a)
        assert np.allclose(w, ref.coef_.T, atol=1e-8) and np.allclose(b, ref.intercept_, atol=1e-8)


def test_ridgecv_grid_covers_hest_alpha():
    assert min(probe.RIDGECV_ALPHAS) <= probe.hest_alpha(256, 50) <= max(probe.RIDGECV_ALPHAS)


def test_ridgecv_groups_and_per_gene():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 40))
    Y = X[:, :3] @ rng.normal(size=(3, 6)) + rng.normal(0, .5, (300, 6))
    groups = np.repeat(["a", "b", "c"], 100)
    pred, info = probe.fit_predict_ridgecv(X, Y, X[:50], groups, latent_dim=20)
    assert pred.shape == (50, 6) and not info["fallback"] and 0 <= info["edge_frac"] <= 1
    pred, info = probe.fit_predict_ridgecv(X, Y, X[:50], groups, latent_dim=20, per_gene=True)
    assert len(info["alpha_per_gene"]) == 6
    _, info = probe.fit_predict_ridgecv(X, Y, X[:50], np.repeat("a", 300), latent_dim=20)
    assert info["fallback"]


def test_context_modes():
    rng = np.random.default_rng(3)
    emb = rng.normal(size=(49, 8))
    xy = np.stack(np.meshgrid(np.arange(7), np.arange(7)), -1).reshape(-1, 2) * 100.0
    assert probe.context_features(emb, xy, 6, "knn").shape == (49, 16)
    assert probe.context_features(emb, xy, 6, "shuffled", rng).shape == (49, 16)
    assert np.array_equal(probe.context_features(emb, xy, 6, "smooth"), emb)
    sm = probe.context_features(emb, xy, 0, "slidemean")
    assert np.allclose(sm, emb.mean(0))
    # shuffled never picks the spot itself
    r = np.random.default_rng(0).integers(0, 48, size=(49, 6))
    assert not np.any((r + (r >= np.arange(49)[:, None])) == np.arange(49)[:, None])


def test_smooth_predictions_mixes_neighbours():
    xy = np.array([[0, 0], [1, 0], [10, 0]], float)
    pred = np.array([[0.0], [2.0], [4.0]])
    out = probe.smooth_predictions(pred, xy, np.array(["s"] * 3), k=1)
    assert np.allclose(out[:, 0], [1.0, 1.0, 3.0])


def test_metrics():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(100, 4))
    m = metrics.all_metrics(y, y, np.repeat(["a", "b"], 50))
    assert np.allclose(m.pearson, 1) and np.allclose(m.spearman, 1) and np.allclose(m.mse_z, 0)
    assert np.allclose(m.var_ratio, 1) and np.allclose(m.pearson_slide, 1)
    flat = metrics.all_metrics(y, 0.01 * y)
    assert np.allclose(flat.pearson, 1) and np.all(flat.var_ratio < 0.01)  # Pearson blind to smoothing


def test_hed_jitter():
    img = torch.rand(3, 32, 32) * 0.8 + 0.1
    assert torch.allclose(encoders.HEDJitter(0.0)(img), img, atol=1e-5)
    out = encoders.HEDJitter(0.05)(img)
    assert out.shape == img.shape and 0 < (out - img).abs().mean() < 0.1
    with pytest.raises(ValueError):
        encoders.train_transform(color="bogus")


def test_stats():
    q = stats.bh_fdr(np.array([0.01, 0.04, 0.03, 0.5, np.nan]))
    assert np.allclose(q[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.5]) and np.isnan(q[4])
    t, p = stats.corrected_ttest(np.array([0.02, 0.03, 0.01, 0.04]), 3, 1)
    t_naive = 0.025 / (np.std([0.02, 0.03, 0.01, 0.04], ddof=1) / 2)
    assert t < t_naive  # the correction widens the variance
    s = pd.DataFrame({"A": [.5, .6, .4, .55], "B": [.45, .5, .35, .5], "C": [.3, .35, .2, .3]})
    res = stats.friedman_nemenyi(s)
    assert res["mean_ranks"]["A"] == 1.0 and res["critical_difference"] > 0


# --------------------------------------------------------------------------- end to end
def test_probe_variants_and_report(task, embedded, tmp_path):
    res_root = tmp_path / "results"
    common = dict(data_root=task, emb_root=embedded, results_root=res_root / "probe", latent_dim=16)
    s = probe.run_probe("SYN", "debug_vit", method="hest", **common)
    assert s["variant"] == "hest_ctx0" and s["pearson_mean"] > 0.3, s["pearson_mean"]
    for c in (6,):
        for mode in ("knn", "shuffled", "smooth"):
            probe.run_probe("SYN", "debug_vit", method="hest", context=c, context_mode=mode, **common)
    probe.run_probe("SYN", "debug_vit", method="hest", context_mode="slidemean", **common)
    s = probe.run_probe("SYN", "debug_vit", method="ridgecv", **common)
    # fold 0 holds out P1, training on P2 and P3 -> two groups -> no fallback
    assert not s["folds"][0]["fallback"] and s["folds"][0]["n_train_groups"] == 2
    probe.run_probe("SYN", "debug_vit", method="ridgecv", per_gene_alpha=True, **common)
    probe.run_probe("SYN", "debug_vit", method="hest", target="cp10k", **common)
    lib = probe.run_probe("SYN", "debug_vit", method="libsize", **common)
    assert lib["encoder"] == "libsize"
    probe.run_probe("SYN", "debug_vit", method="libsize_img", **common)

    out = {p.parent.name for p in (res_root / "probe" / "SYN" / "debug_vit").glob("*/summary.json")}
    assert {"hest_ctx0", "hest_ctx6", "hest_shuf6", "hest_smooth6", "hest_slidemean", "ridgecv_ctx0",
            "ridgecvpg_ctx0", "hest_ctx0_cp10k", "libsize_img_ctx0"} <= out

    tables = report.build(res_root)
    assert {"probe_summary", "reproduction", "context_gain", "context_controls", "baselines",
            "comparisons", "comparisons_across_tasks", "encoder_ranking"} <= set(tables)
    comp = tables["comparisons"]
    assert {"ci_low", "ci_high", "p_nb"} <= set(comp.columns)
    assert ((comp.a == "hest_smooth6") & (comp.b == "hest_ctx6")).any()


def test_finetune_lpft_seeds(task, tmp_path):
    a = Namespace(data_root=str(task), results_root=str(tmp_path / "ft"), device="cpu", epochs=1, batch_size=8,
                  max_steps_per_epoch=2, lr=1e-4, lr_head=1e-3, weight_decay=1e-4, lora_r=4, lora_alpha=8,
                  lora_dropout=0.0, head_init="ridge", lpft_max_spots=200, color_aug="hed", num_workers=0,
                  seed=1, save_adapter=False)
    results = [finetune.run_fold("SYN", "debug_vit", 0, a, seed=s) for s in (1, 2)]
    r = results[0]
    assert r["val_mode"].startswith("patient:") and "head_alpha" in r
    assert {"test_head_pearson", "test_head_pearson_slide", "test_probe_spearman"} <= set(r)
    agg = finetune.aggregate(results)
    assert "head_pearson_seed_std" in agg and np.isfinite(agg["head_pearson_mean"])
    pg = pd.read_csv(tmp_path / "ft" / "SYN" / "debug_vit" / "lora_r4_ridge_hed" / "seed1" / "fold0" / "per_gene.csv")
    assert {"head_pearson", "probe_pearson", "head_var_ratio"} <= set(pg.columns)


def test_lpft_head_reproduces_ridge(task):
    """Right after LP-FT init (LoRA = identity), the head's predictions equal the ridge fit."""
    enc = encoders.build_encoder("debug_vit")
    finetune.add_lora(enc, 4, 8, 0.0)
    model = finetune.Regressor(enc, 3).eval()
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.random((40, 3, 224, 224)).astype(np.float32))
    y = rng.normal(size=(40, 3)).astype(np.float32)
    ds = torch.utils.data.TensorDataset(x, torch.from_numpy(y))
    a = Namespace(batch_size=8, num_workers=0, lpft_max_spots=1000)
    info = finetune.init_head_from_ridge(model, ds, ds, torch.device("cpu"), a, 0)
    with torch.no_grad():
        f = model.backbone(x).numpy()
        p = model(x).numpy()
    mu, sd = f.mean(0), f.std(0) + 1e-6
    w, b = probe.ridge_coef((f - mu) / sd, y, info["head_alpha"])
    assert np.allclose(p, ((f - mu) / sd) @ w + b, atol=1e-3)


# --------------------------------------------------------------------------- GPU helpers, resuming, downloads
def test_missing_files(task, tmp_path):
    import shutil

    assert data.missing_files(task, "SYN") == []
    shutil.copytree(task / "SYN", tmp_path / "SYN")
    (tmp_path / "SYN" / "adata" / "S2.h5ad").unlink()
    assert data.missing_files(tmp_path, "SYN") == ["adata/S2.h5ad"]
    (tmp_path / "SYN" / "patches" / "S3.h5").unlink()
    assert data.missing_files(tmp_path, "SYN", include_patches=False) == ["adata/S2.h5ad"]
    assert data.missing_files(tmp_path, "NOPE") == ["splits/"]


def test_forward_chunked_shrinks_on_oom():
    calls = []

    def fn(x):
        calls.append(len(x))
        if len(x) > 4:
            raise RuntimeError("CUDA out of memory (simulated)")
        return x * 2

    x = torch.arange(10.0).view(10, 1)
    out, chunk = gpu.forward_chunked(fn, x, 16)
    assert chunk == 4 and torch.equal(out, x * 2)
    with pytest.raises(RuntimeError, match="other"):
        gpu.forward_chunked(lambda t: (_ for _ in ()).throw(RuntimeError("other error")), x, 4)


def test_fast_io_matches_pil_path(task):
    enc = encoders.build_encoder("debug_vit")
    h5 = task / "SYN" / "patches" / "S2.h5"
    cpu = torch.device("cpu")
    fast = embed.embed_patches(enc, h5, cpu, batch_size=16, num_workers=0, fast_io=True)
    slow = embed.embed_patches(enc, h5, cpu, batch_size=16, num_workers=0, fast_io=False)
    assert fast.shape == slow.shape and np.allclose(fast, slow, atol=1e-5)


class _Interrupt(Exception):
    pass


def test_finetune_resumes_from_checkpoint(task, tmp_path, monkeypatch):
    """A fold interrupted after epoch 0 and rerun gives the same result as an uninterrupted fold."""
    def args(root):
        return Namespace(data_root=str(task), results_root=str(root), device="cpu", epochs=2, batch_size=8,
                         max_steps_per_epoch=2, lr=1e-3, lr_head=1e-3, weight_decay=1e-4, lora_r=4, lora_alpha=8,
                         lora_dropout=0.0, head_init="ridge", lpft_max_spots=200, color_aug="hed", num_workers=0,
                         seed=1, save_adapter=False, micro_batch_size=4)   # 4 x 2 accumulation steps
    full = finetune.run_fold("SYN", "debug_vit", 0, args(tmp_path / "full"), seed=1)

    real_save = gpu.save_atomic

    def save_then_stop(obj, path):
        real_save(obj, path)
        raise _Interrupt

    monkeypatch.setattr(gpu, "save_atomic", save_then_stop)
    with pytest.raises(_Interrupt):
        finetune.run_fold("SYN", "debug_vit", 0, args(tmp_path / "cut"), seed=1)
    fold_dir = tmp_path / "cut" / "SYN" / "debug_vit" / "lora_r4_ridge_hed" / "seed1" / "fold0"
    assert (fold_dir / "checkpoint.pt").exists() and not (fold_dir / "summary.json").exists()

    monkeypatch.setattr(gpu, "save_atomic", real_save)
    resumed = finetune.run_fold("SYN", "debug_vit", 0, args(tmp_path / "cut"), seed=1)
    assert not (fold_dir / "checkpoint.pt").exists()
    assert len(pd.read_csv(fold_dir / "history.csv")) == 3          # epochs -1, 0, 1
    for k in ("best_val_pearson", "test_pearson_head", "test_pearson_probe"):
        assert np.isclose(full[k], resumed[k], atol=1e-5), k
    # a finished fold is skipped and returns its saved summary
    assert finetune.run_fold("SYN", "debug_vit", 0, args(tmp_path / "cut"), seed=1) == json.loads(
        (fold_dir / "summary.json").read_text())
