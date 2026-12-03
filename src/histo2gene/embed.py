"""Extract frozen-encoder embeddings for every sample of a task.

Output: <emb_root>/<TASK>/<encoder>/<sample_id>.h5 with datasets
    embeddings (N, D) float32, barcodes (N,) bytes, coords (N, 2)

Usage:
    python -m histo2gene.embed --task SKCM --encoder uni --data-root data/hest-bench
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import PatchDataset, list_samples, read_patch_meta
from .encoders import Encoder, build_encoder


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def embed_patches(encoder: Encoder, h5_path: str | Path, device: torch.device,
                  batch_size: int = 128, num_workers: int = 4, max_patches: int | None = None) -> np.ndarray:
    n_total = PatchDataset(h5_path).__len__()
    indices = np.arange(n_total if max_patches is None else min(max_patches, n_total))
    ds = PatchDataset(h5_path, transform=encoder.transform, indices=indices)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    pin_memory=device.type == "cuda", persistent_workers=False)
    model = encoder.model.to(device).eval()
    out = []
    for x in tqdm(dl, desc=Path(h5_path).stem, leave=False):
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x)
        else:
            z = model(x)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def embed_task(task: str, encoder_name: str, data_root: str | Path, emb_root: str | Path,
               device: str | None = None, batch_size: int = 128, num_workers: int = 4,
               overwrite: bool = False, max_patches: int | None = None,
               encoder: Encoder | None = None) -> tuple[Path, Encoder | None]:
    """Embed all samples of a task. Returns the output folder and the (possibly newly built) encoder,
    so callers can reuse a loaded model across tasks."""
    task_dir = Path(data_root) / task
    out_dir = Path(emb_root) / task / encoder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    samples = list_samples(task_dir)
    todo = [r for _, r in samples.iterrows() if overwrite or not (out_dir / f"{r.sample_id}.h5").exists()]
    if not todo:
        print(f"[embed] {task}/{encoder_name}: all {len(samples)} samples already embedded")
        return out_dir, encoder
    encoder = encoder or build_encoder(encoder_name)
    for r in todo:
        h5_path = task_dir / r.patches_path
        t0 = time.time()
        emb = embed_patches(encoder, h5_path, dev, batch_size, num_workers, max_patches)
        barcodes, coords = read_patch_meta(h5_path)
        barcodes, coords = barcodes[: len(emb)], coords[: len(emb)]
        with h5py.File(out_dir / f"{r.sample_id}.h5", "w") as f:
            f.create_dataset("embeddings", data=emb.astype(np.float32))
            f.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
            f.create_dataset("coords", data=coords)
        print(f"[embed] {task}/{encoder_name}/{r.sample_id}: {emb.shape} in {time.time() - t0:.0f}s")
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
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-patches", type=int, default=None, help="Debug: only embed the first N patches")
    a = p.parse_args()
    for enc in a.encoder:
        encoder = None
        for t in a.task:
            _, encoder = embed_task(t, enc, a.data_root, a.emb_root, a.device, a.batch_size, a.num_workers,
                                    a.overwrite, a.max_patches, encoder=encoder)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
