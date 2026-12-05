"""LoRA fine-tuning of a pathology foundation model to predict the 50 benchmark genes.

For each HEST fold and each seed:
  1. Validation = one held-out training *patient* (patient groups from data.patient_groups). If the
     fold has one training patient with several samples, one sample is held out (same patient: flagged).
     With a single training sample, 10% of spots are held out; that is optimistic because neighbouring
     spots are correlated, and is flagged as "spots(optimistic)" in the output.
  2. Inject LoRA adapters into the attention layers and add a linear head (dim -> n_genes).
     --head-init ridge (default, LP-FT; Kumar et al. 2022): the head starts at the ridge solution on
     the frozen features (LoRA starts as the identity), alpha picked on the validation patient, so
     the encoder is not distorted by gradients from a random head. --head-init random = original.
  3. Train on z-scored log1p expression (z statistics from fit spots only) with MSE; keep the epoch
     with the best validation Pearson. Augmentation: flips, 90-degree rotations and light HED stain
     jitter (--color-aug hed; Tellez et al. 2019).
  4. Report test metrics (metrics.py) for (a) the fine-tuned head -- the primary result -- and (b) the
     HEST ridge probe on fine-tuned embeddings. (b) is optimistic: the training embeddings were fitted
     to the same labels the probe is then fitted on.

Run several seeds (--seeds 1 2 3, the default): seed variance can flip conclusions (Bouthillier 2021).

Small GPUs (tested design target: 6 GB laptop RTX 4050):
  * frozen Linear/Conv weights are stored in bf16 (same numbers under bf16 autocast; LoRA stays fp32),
  * gradient checkpointing in the backbone (--grad-checkpointing, on by default on CUDA),
  * each batch of --batch-size spots is split into micro-batches whose gradients are accumulated, so
    the optimisation is the same as with the full batch; --micro-batch-size 0 (default) finds the
    largest micro-batch that fits and halves it again if a later step runs out of memory.

Checkpoints: after every epoch the run state (LoRA + head, optimiser, scheduler, best state, history)
is saved to .../fold<k>/checkpoint.pt. Rerunning the same command resumes after the last finished
epoch; the sampler and augmentation RNG are reseeded per epoch, so a resumed run follows the same
path as an uninterrupted one. A fold whose summary.json exists is skipped. The checkpoint is deleted
when the fold finishes.

Output: <results_root>/<task>/<encoder>/<tag>/seed<s>/fold<k>/{per_gene.csv, history.csv, summary.json}
        and <results_root>/<task>/<encoder>/<tag>/summary.json aggregated over seeds and folds,
        where tag = lora_r<r>_<head-init>_<color-aug>.

Usage:
    python -m histo2gene.finetune --task SKCM --encoder uni --epochs 10
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler, Subset

from . import gpu
from .data import PatchDataset, list_folds, load_expression, load_genes, load_split, patient_groups, read_patch_meta
from .embed import pick_device
from .encoders import Encoder, build_encoder
from .metrics import METRICS, all_metrics, pearson_per_gene
from .probe import fit_predict_hest, ridge_coef, ridge_path

HEAD_ALPHAS = tuple(np.logspace(-2, 5, 15))

# Settings that change the training trajectory. A checkpoint is only resumed if these match.
FINGERPRINT_KEYS = ("epochs", "batch_size", "max_steps_per_epoch", "lr", "lr_head", "weight_decay", "lora_r",
                    "lora_alpha", "lora_dropout", "head_init", "lpft_max_spots", "color_aug")

# Defaults for options added after the original CLI, so older argument namespaces keep working.
GPU_DEFAULTS = dict(micro_batch_size=0, grad_checkpointing=None, weight_dtype="auto", resume=True)


def _opt(a, name):
    return getattr(a, name, GPU_DEFAULTS[name])


# --------------------------------------------------------------------------- data
class SpotDataset(Dataset):
    """Patches of one sample + their (standardised) expression targets."""

    def __init__(self, h5_path, targets: np.ndarray, transform, indices: np.ndarray | None = None):
        self.patches = PatchDataset(h5_path, transform=transform, indices=indices)
        self.targets = torch.from_numpy(targets if indices is None else targets[indices]).float()
        assert len(self.patches) == len(self.targets)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, i):
        return self.patches[i], self.targets[i]


def _sample_targets(task_dir: Path, row, genes) -> np.ndarray:
    barcodes, _ = read_patch_meta(task_dir / row.patches_path)
    return load_expression(task_dir / row.expr_path, genes, barcodes)


def split_validation(tr_df: pd.DataFrame, groups: dict[str, str], n_spots: dict[str, int], seed: int):
    """Return (fit_df, val_df, fit_idx, val_idx, val_mode). idx maps sample_id -> spot indices or None."""
    g = np.array([groups.get(str(s), str(s)) for s in tr_df.sample_id])
    uniq = list(dict.fromkeys(g))  # order of appearance
    if len(uniq) >= 2:
        vg = uniq[-1]
        val_df, fit_df = tr_df[g == vg], tr_df[g != vg]
        return fit_df, val_df, {s: None for s in fit_df.sample_id}, {s: None for s in val_df.sample_id}, f"patient:{vg}"
    if len(tr_df) >= 2:
        val_df, fit_df = tr_df.iloc[[-1]], tr_df.iloc[:-1]
        return (fit_df, val_df, {s: None for s in fit_df.sample_id}, {s: None for s in val_df.sample_id},
                f"sample(same patient):{val_df.sample_id.iloc[0]}")
    sid = tr_df.sample_id.iloc[0]
    perm = np.random.default_rng(seed).permutation(n_spots[sid])
    n_val = max(1, len(perm) // 10)
    return tr_df, tr_df, {sid: np.sort(perm[n_val:])}, {sid: np.sort(perm[:n_val])}, "spots(optimistic)"


# --------------------------------------------------------------------------- model
class Regressor(nn.Module):
    def __init__(self, encoder: Encoder, n_out: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = encoder.model
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.dim, n_out))

    def forward(self, x):
        return self.head(self.backbone(x))


def add_lora(encoder: Encoder, r: int, alpha: int, dropout: float) -> None:
    from peft import LoraConfig, inject_adapter_in_model

    if not encoder.lora_targets:
        raise ValueError(f"Encoder {encoder.name} has no LoRA targets (LoRA needs a ViT encoder)")
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=encoder.lora_targets)
    encoder.model = inject_adapter_in_model(cfg, encoder.model)
    for n, p in encoder.model.named_parameters():
        p.requires_grad = "lora_" in n


def trainable_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device, return_features: bool = False):
    model.eval()
    preds, feats, ys = [], [], []
    n_out = model.head[1].out_features
    chunk = loader.batch_size or 1

    def fwd(x):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.backbone(x)
            p = model.head(f)
        return torch.cat([p.float(), f.float()], dim=1)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pf, chunk = gpu.forward_chunked(fwd, x, chunk)   # smaller chunks on out-of-memory
        preds.append(pf[:, :n_out].cpu().numpy())
        ys.append(y.numpy())
        if return_features:
            feats.append(pf[:, n_out:].cpu().numpy())
    out = (np.concatenate(preds), np.concatenate(ys))
    return out + (np.concatenate(feats),) if return_features else out


def find_micro_batch(model: nn.Module, params: list, device, start: int) -> int:
    """Largest micro-batch (start, start/2, ...) for which one forward+backward fits in GPU memory."""
    if device.type != "cuda":
        return start
    m = start
    model.train()
    while True:
        try:
            x = torch.randn(m, 3, 224, 224, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x).float().pow(2).mean()
            loss.backward()
            return m
        except RuntimeError as e:
            if not gpu.is_oom(e) or m == 1:
                raise
            m = max(1, m // 2)
        finally:
            for p in params:
                p.grad = None
            x = loss = None
            gpu.free()


def _fingerprint(a) -> dict:
    return {k: getattr(a, k) for k in FINGERPRINT_KEYS}


def _subsample(ds, max_n: int, seed: int):
    if len(ds) <= max_n:
        return ds
    return Subset(ds, np.sort(np.random.default_rng(seed).choice(len(ds), max_n, replace=False)))


def init_head_from_ridge(model: Regressor, fit_ds, val_ds, device, a, seed: int) -> dict:
    """LP-FT: set the linear head to the ridge solution on current (= frozen, LoRA is identity) features."""
    kw = dict(batch_size=a.batch_size * 2, shuffle=False, num_workers=a.num_workers)
    _, yf, ff = predict(model, DataLoader(_subsample(fit_ds, a.lpft_max_spots, seed), **kw), device, True)
    _, yv, fv = predict(model, DataLoader(_subsample(val_ds, a.lpft_max_spots // 4, seed), **kw), device, True)
    mu, sd = ff.mean(0), ff.std(0) + 1e-6
    zf, zv = (ff - mu) / sd, (fv - mu) / sd
    P = ridge_path(zf, yf, zv, HEAD_ALPHAS)
    scores = [np.nanmean(pearson_per_gene(yv, p)) for p in P]
    alpha = float(HEAD_ALPHAS[int(np.nanargmax(scores))])
    w, b = ridge_coef(zf, yf, alpha)
    w_raw = w / sd[:, None]                     # fold the standardisation into the layer
    b_raw = b - mu @ w_raw
    lin = model.head[1]
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(w_raw.T).to(lin.weight))
        lin.bias.copy_(torch.from_numpy(b_raw).to(lin.bias))
    return {"head_alpha": alpha, "head_init_val_pearson": float(np.nanmax(scores))}


# --------------------------------------------------------------------------- one fold, one seed
def run_fold(task: str, encoder_name: str, fold: int, a, seed: int | None = None) -> dict:
    seed = a.seed if seed is None else seed
    out_dir = Path(a.results_root) / task / encoder_name / run_tag(a) / f"seed{seed}" / f"fold{fold}"
    if _opt(a, "resume") and (out_dir / "summary.json").exists():
        print(f"[finetune] {task}/{encoder_name} fold {fold} seed {seed}: already done, skipped")
        return json.loads((out_dir / "summary.json").read_text())
    ckpt_path = out_dir / "checkpoint.pt"
    task_dir = Path(a.data_root) / task
    genes = load_genes(task_dir)
    device = pick_device(a.device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_df, te_df = load_split(task_dir, fold)

    targets = {r.sample_id: _sample_targets(task_dir, r, genes) for _, r in pd.concat([tr_df, te_df]).iterrows()}
    fit_df, val_df, fit_idx, val_idx, val_mode = split_validation(
        tr_df, patient_groups(task_dir), {s: len(y) for s, y in targets.items()}, seed)

    y_fit = np.concatenate([targets[s] if i is None else targets[s][i] for s, i in fit_idx.items()])
    mu, sd = y_fit.mean(0), y_fit.std(0) + 1e-6
    z = {s: (y - mu) / sd for s, y in targets.items()}

    encoder = build_encoder(encoder_name)
    bf16_weights = gpu.store_matmul_weights_bf16(encoder.model, device, _opt(a, "weight_dtype"))  # before LoRA
    add_lora(encoder, a.lora_r, a.lora_alpha, a.lora_dropout)
    for n, p in encoder.model.named_parameters():   # trainable adapters in fp32, whatever the base dtype
        if p.requires_grad:
            p.data = p.data.float()
    grad_ckpt = _opt(a, "grad_checkpointing")
    grad_ckpt = device.type == "cuda" if grad_ckpt is None else grad_ckpt
    if grad_ckpt and not gpu.enable_grad_checkpointing(encoder.model):
        print("  (gradient checkpointing not available for this backbone)")
        grad_ckpt = False
    model = Regressor(encoder, len(genes)).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[finetune] {task}/{encoder_name} fold {fold} seed {seed}: trainable {n_train/1e6:.2f}M, val={val_mode}"
          f"{', bf16 frozen weights' if bf16_weights else ''}{', grad checkpointing' if grad_ckpt else ''}")

    ckpt = None
    if _opt(a, "resume") and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt.get("fingerprint") != _fingerprint(a):
            print(f"  checkpoint {ckpt_path.name} was made with other settings: starting this fold afresh")
            ckpt = None

    def ds(df, idx_map, transform):
        return ConcatDataset([SpotDataset(task_dir / r.patches_path, z[r.sample_id], transform, idx_map.get(r.sample_id))
                              for _, r in df.iterrows()])

    def ds_full(df, transform):
        return ConcatDataset([SpotDataset(task_dir / r.patches_path, z[r.sample_id], transform)
                              for _, r in df.iterrows()])

    fit_ds = ds(fit_df, fit_idx, encoder.make_train_transform(a.color_aug))
    val_ds = ds(val_df, val_idx, encoder.transform)
    init_info = {}
    if a.head_init == "ridge" and ckpt is None:
        init_info = init_head_from_ridge(model, ds(fit_df, fit_idx, encoder.transform), val_ds, device, a, seed)
        print(f"  LP-FT head init: {init_info}")

    kw = dict(num_workers=a.num_workers, pin_memory=device.type == "cuda")
    steps_per_epoch = min(math.ceil(len(fit_ds) / a.batch_size), a.max_steps_per_epoch)
    g = torch.Generator().manual_seed(seed)
    fit_dl = DataLoader(fit_ds, batch_size=a.batch_size, drop_last=True, generator=g,
                        sampler=RandomSampler(fit_ds, num_samples=steps_per_epoch * a.batch_size, generator=g,
                                              replacement=len(fit_ds) < steps_per_epoch * a.batch_size), **kw)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size * 2, shuffle=False, **kw)

    head_params = list(model.head.parameters())
    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr},
                             {"params": head_params, "lr": a.lr_head}], weight_decay=a.weight_decay)
    total = a.epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    if ckpt is None:
        # epoch -1 = the starting point (ridge-initialised head on frozen features), so fine-tuning
        # is only kept if it beats LP on the validation patient
        pv, yv = predict(model, val_dl, device)
        best = float(np.nanmean(pearson_per_gene(yv, pv)))
        best_state, history = trainable_state(model), [{"epoch": -1, "train_loss": np.nan, "val_pearson": best}]
        start_ep = 0
    else:
        model.load_state_dict(ckpt["state"], strict=False)
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        best, best_state, history = ckpt["best"], ckpt["best_state"], ckpt["history"]
        init_info, start_ep = ckpt["init_info"], ckpt["epoch"] + 1
        print(f"  resumed from {ckpt_path.name}: epochs 0-{ckpt['epoch']} done, best val r {best:.4f}")

    # micro-batches: gradients of a.batch_size spots are accumulated over chunks that fit in memory
    micro = _opt(a, "micro_batch_size") or a.batch_size
    if start_ep < a.epochs:
        micro = min(micro, a.batch_size)
        if not _opt(a, "micro_batch_size"):
            micro = find_micro_batch(model, lora_params + head_params, device, micro)
        if micro < a.batch_size:
            print(f"  micro-batch {micro} x {math.ceil(a.batch_size / micro)} accumulation steps = batch {a.batch_size}")

    def train_step(x, y) -> float:
        nonlocal micro
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                total_loss = 0.0
                for xs, ys in zip(x.split(micro), y.split(micro)):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        loss = nn.functional.mse_loss(model(xs).float(), ys) * (len(xs) / len(x))
                    loss.backward()
                    total_loss += loss.item()
                return total_loss
            except RuntimeError as e:
                if not gpu.is_oom(e) or micro == 1:
                    raise
                loss = None
                opt.zero_grad(set_to_none=True)
                gpu.free()
                micro = max(1, micro // 2)
                print(f"  out of memory: micro-batch reduced to {micro}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(start_ep, a.epochs):
        # reseed per epoch: a resumed run draws the same batches and augmentations as an uninterrupted one
        torch.manual_seed(seed * 1000 + ep)
        g.manual_seed(seed * 1000 + ep)
        model.train()
        t0, losses = time.time(), []
        for x, y in fit_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            losses.append(train_step(x, y))
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            sched.step()
        pv, yv = predict(model, val_dl, device)
        val_r = float(np.nanmean(pearson_per_gene(yv, pv)))
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_pearson": val_r})
        print(f"  epoch {ep}: loss {np.mean(losses):.4f}  val r {val_r:.4f}  ({time.time() - t0:.0f}s)")
        if not np.isnan(val_r) and (np.isnan(best) or val_r > best):
            best, best_state = val_r, trainable_state(model)
        gpu.save_atomic({"fingerprint": _fingerprint(a), "epoch": ep, "state": trainable_state(model),
                         "opt": opt.state_dict(), "sched": sched.state_dict(), "best": float(best),
                         "best_state": best_state, "history": history, "init_info": init_info}, ckpt_path)
    best_epoch = int(pd.DataFrame(history).set_index("epoch").val_pearson.idxmax()) if not np.isnan(best) else -1
    model.load_state_dict(best_state, strict=False)

    # (a) fine-tuned head on the test samples (primary result), on the log1p scale
    test_dl = DataLoader(ds_full(te_df, encoder.transform), batch_size=a.batch_size * 2, shuffle=False, **kw)
    pt, yt, ft = predict(model, test_dl, device, return_features=True)
    slides = np.concatenate([[str(s)] * len(targets[s]) for s in te_df.sample_id])
    yt_log, pt_log = yt * sd + mu, pt * sd + mu
    m_head = all_metrics(yt_log, pt_log, slides)

    # (b) HEST ridge probe on fine-tuned embeddings (optimistic: train embeddings saw these labels)
    train_dl = DataLoader(ds_full(tr_df, encoder.transform), batch_size=a.batch_size * 2, shuffle=False, **kw)
    _, ytr, ftr = predict(model, train_dl, device, return_features=True)
    pp, _ = fit_predict_hest(ftr, ytr * sd + mu, ft)
    m_probe = all_metrics(yt_log, pp, slides)

    per_gene = pd.concat([pd.DataFrame({"gene": genes}), m_head.add_prefix("head_"), m_probe.add_prefix("probe_")], axis=1)
    per_gene.to_csv(out_dir / "per_gene.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    if a.save_adapter:
        torch.save(best_state, out_dir / "lora_head_state.pt")
    res = {"task": task, "encoder": encoder_name, "fold": fold, "seed": seed, "val_mode": val_mode,
           "best_val_pearson": best, "best_epoch": best_epoch, **init_info,
           **{f"test_head_{k}": float(np.nanmean(m_head[k])) for k in METRICS},
           **{f"test_probe_{k}": float(np.nanmean(m_probe[k])) for k in METRICS},
           "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, type(None)))}}
    res["test_pearson_head"], res["test_pearson_probe"] = res["test_head_pearson"], res["test_probe_pearson"]
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    ckpt_path.unlink(missing_ok=True)   # the fold is finished; summary.json now marks it as done
    print(f"[finetune] fold {fold} seed {seed}: test r head={res['test_pearson_head']:.4f} "
          f"probe={res['test_pearson_probe']:.4f} (best epoch {best_epoch})")
    del model, encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_tag(a) -> str:
    return f"lora_r{a.lora_r}_{a.head_init}_{a.color_aug}"


def aggregate(results: list[dict]) -> dict:
    """Mean over folds within each seed, then mean and sd over seeds (seed variance)."""
    df = pd.DataFrame(results)
    cols = [c for c in df if c.startswith("test_") and c not in ("test_pearson_head", "test_pearson_probe")]
    per_seed = df.groupby("seed")[cols].mean()
    out = {}
    for c in cols:
        name = c.removeprefix("test_")
        out[f"{name}_mean"] = float(per_seed[c].mean())
        out[f"{name}_seed_std"] = float(per_seed[c].std(ddof=0))
        out[f"{name}_fold_std"] = float(df.groupby("seed")[c].std(ddof=0).mean())
    out["pearson_head_mean"], out["pearson_probe_mean"] = out["head_pearson_mean"], out["probe_pearson_mean"]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--folds", nargs="+", type=int, default=None, help="Default: all folds")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--data-root", default="data/hest-bench")
    p.add_argument("--results-root", default="results/finetune")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-steps-per-epoch", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--head-init", choices=["ridge", "random"], default="ridge",
                   help="ridge = LP-FT (head starts at the frozen-feature ridge solution); random = original")
    p.add_argument("--lpft-max-spots", type=int, default=20000, help="Spots used to fit the LP-FT head")
    p.add_argument("--color-aug", choices=["hed", "rgb", "none"], default="hed")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=1, help="Used only by run_fold when called directly")
    p.add_argument("--save-adapter", action="store_true")
    p.add_argument("--micro-batch-size", type=int, default=0,
                   help="Spots per forward/backward pass; 0 = largest that fits (gradients accumulate to --batch-size)")
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=None,
                   help="Activation checkpointing in the backbone (default: on with CUDA)")
    p.add_argument("--weight-dtype", choices=["auto", "fp32", "bf16"], default="auto",
                   help="auto = frozen Linear/Conv weights in bf16 on CUDA (same numbers under autocast)")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="Ignore finished folds and checkpoints and train from scratch")
    a = p.parse_args()
    gpu.setup()

    folds = a.folds if a.folds is not None else list_folds(Path(a.data_root) / a.task)
    results = [run_fold(a.task, a.encoder, k, a, seed=s) for s in a.seeds for k in folds]
    agg = {"task": a.task, "encoder": a.encoder, "tag": run_tag(a), "lora_r": a.lora_r,
           "head_init": a.head_init, "color_aug": a.color_aug, "folds": folds, "seeds": a.seeds,
           **aggregate(results)}
    out = Path(a.results_root) / a.task / a.encoder / run_tag(a) / "summary.json"
    out.write_text(json.dumps(agg, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
