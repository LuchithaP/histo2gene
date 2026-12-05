"""Extract frozen-encoder embeddings for every sample of a task.

Output: <emb_root>/<TASK>/<encoder>/<sample_id>.h5 with datasets
    embeddings (N, D) float32, barcodes (N,) bytes, coords (N, 2)

Resuming: a sample whose .h5 exists is skipped. Files are written to <sample_id>.h5.tmp and renamed
only when complete, so an interrupted run never leaves a truncated file that would be skipped.

Small GPUs: on CUDA, Linear/Conv weights are stored in bf16 (--weight-dtype auto), which halves
weight memory and gives the same numbers as fp32 weights under the bf16 autocast used here; a batch
that runs out of memory is retried in smaller chunks.

Usage:
    python -m histo2gene.embed --task SKCM --encoder uni --data-root data/hest-bench
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import gpu
from .data import PatchDataset, list_samples, read_patch_meta
from .encoders import Encoder, build_encoder


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_encoder(encoder: Encoder, device: torch.device, weight_dtype: str = "auto") -> torch.nn.Module:
    """Move the encoder to the device once (eval mode). On CUDA, Linear/Conv weights are stored in
    bf16, which gives the same embeddings as fp32 weights under bf16 autocast (see gpu.py)."""
    if getattr(encoder, "_prepared_for", None) != str(device):
        gpu.store_matmul_weights_bf16(encoder.model, device, weight_dtype)
        encoder.model = encoder.model.to(device).eval()
        encoder._prepared_for = str(device)
    return encoder.model


def _fast_batches(h5_path, n: int, batch_size: int, mean, std, device):
    """Read contiguous 224x224 uint8 patches straight from the HDF5 file and normalise on the device.

    Gives exactly what eval_transform gives for 224 px patches (Resize/CenterCrop are no-ops at that
    size; ToTensor divides by 255; Normalize subtracts the mean and divides by the std), without PIL
    or DataLoader workers, so the GPU is not starved on Windows, where workers are disabled.
    """
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    key = PatchDataset(h5_path).img_key
    with h5py.File(h5_path, "r") as f:
        imgs = f[key]
        for i in range(0, n, batch_size):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:min(i + batch_size, n)], dtype=np.uint8))
            x = x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            yield (x - m) / s


def _can_use_fast_path(h5_path) -> bool:
    key = PatchDataset(h5_path).img_key
    with h5py.File(h5_path, "r") as f:
        shape = f[key].shape
    return len(shape) == 4 and tuple(shape[1:]) == (224, 224, 3)


@torch.inference_mode()
def embed_patches(encoder: Encoder, h5_path: str | Path, device: torch.device,
                  batch_size: int = 128, num_workers: int = 4, max_patches: int | None = None,
                  weight_dtype: str = "auto", fast_io: bool = True) -> np.ndarray:
    n_total = len(PatchDataset(h5_path))
    n = n_total if max_patches is None else min(max_patches, n_total)
    model = prepare_encoder(encoder, device, weight_dtype)

    if fast_io and _can_use_fast_path(h5_path):
        batches = _fast_batches(h5_path, n, batch_size, encoder.mean, encoder.std, device)
    else:
        ds = PatchDataset(h5_path, transform=encoder.transform, indices=np.arange(n))
        batches = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=device.type == "cuda", persistent_workers=False)

    def fwd(x):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model(x).float()

    out, chunk = [], batch_size
    for x in tqdm(batches, total=-(-n // batch_size), desc=Path(h5_path).stem, leave=False):
        x = x.to(device, non_blocking=True)
        z, chunk = gpu.forward_chunked(fwd, x, chunk)   # shrinks the chunk on out-of-memory and keeps it
        out.append(z.cpu().numpy())
    return np.concatenate(out, axis=0)


def embed_task(task: str, encoder_name: str, data_root: str | Path, emb_root: str | Path,
               device: str | None = None, batch_size: int = 128, num_workers: int = 4,
               overwrite: bool = False, max_patches: int | None = None,
               encoder: Encoder | None = None, weight_dtype: str = "auto",
               fast_io: bool = True) -> tuple[Path, Encoder | None]:
    """Embed all samples of a task. Returns the output folder and the (possibly newly built) encoder,
    so callers can reuse a loaded model across tasks."""
    task_dir = Path(data_root) / task
    out_dir = Path(emb_root) / task / encoder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.h5.tmp"):  # left behind by an interrupted run
        stale.unlink()
    dev = pick_device(device)
    samples = list_samples(task_dir)
    todo = [r for _, r in samples.iterrows() if overwrite or not (out_dir / f"{r.sample_id}.h5").exists()]
    if not todo:
        print(f"[embed] {task}/{encoder_name}: all {len(samples)} samples already embedded")
        return out_dir, encoder
    print(f"[embed] {task}/{encoder_name}: {len(samples) - len(todo)} done, {len(todo)} to go")
    encoder = encoder or build_encoder(encoder_name)
    for r in todo:
        h5_path = task_dir / r.patches_path
        t0 = time.time()
        emb = embed_patches(encoder, h5_path, dev, batch_size, num_workers, max_patches, weight_dtype, fast_io)
        barcodes, coords = read_patch_meta(h5_path)
        barcodes, coords = barcodes[: len(emb)], coords[: len(emb)]
        final, tmp = out_dir / f"{r.sample_id}.h5", out_dir / f"{r.sample_id}.h5.tmp"
        with h5py.File(tmp, "w") as f:
            f.create_dataset("embeddings", data=emb.astype(np.float32))
            f.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
            f.create_dataset("coords", data=coords)
        os.replace(tmp, final)
        dt = max(time.time() - t0, 1e-9)
        print(f"[embed] {task}/{encoder_name}/{r.sample_id}: {emb.shape} in {dt:.0f}s ({len(emb) / dt:.0f} patches/s)")
    return out_dir, encoder


def load_embeddings(emb_dir: str | Path, sample_id: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    with h5py.File(Path(emb_dir) / f"{sample_id}.h5", "r") as f:
        emb = f["embeddings"][:]
        barcodes = [b.decode() for b in f["barcodes"][:]]
        coords = f["coords"][:]
    return emb, barcodes, coords


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", nargs="+", required=True)
    p.add_argument("--encoder", nargs="+", required=True)
    p.add_argument("--data-root", default="data/hest-bench")
    p.add_argument("--emb-root", default="embeddings")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--weight-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--no-fast-io", action="store_true", help="Always use the PIL/DataLoader input path")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-patches", type=int, default=None, help="Debug: only embed the first N patches")
    a = p.parse_args()
    gpu.setup()
    for enc in a.encoder:
        encoder = None
        for t in a.task:
            _, encoder = embed_task(t, enc, a.data_root, a.emb_root, a.device, a.batch_size, a.num_workers,
                                    a.overwrite, a.max_patches, encoder=encoder, weight_dtype=a.weight_dtype,
                                    fast_io=not a.no_fast_io)
        del encoder
        gpu.free()


if __name__ == "__main__":
    main()
