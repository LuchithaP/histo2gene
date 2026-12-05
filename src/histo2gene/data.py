"""Loading HEST-Benchmark data: splits, gene lists, image patches and expression.

Layout of one task folder (as published on huggingface.co/datasets/MahmoodLab/hest-bench):

    <root>/<TASK>/
        splits/train_<k>.csv, test_<k>.csv   columns: sample_id, patches_path, expr_path
        patches/<sample_id>.h5               224x224 H&E patches at 0.5 um/px, with barcodes + coords
        adata/<sample_id>.h5ad               spot/cell x gene counts
        var_50genes.json                     {"genes": [...]}  the 50 most variable genes (benchmark targets)

Expression preprocessing follows HEST's benchmark code exactly: subset to the patch
barcodes and the gene list, then natural log1p (no library-size normalisation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HF_REPO = "MahmoodLab/hest-bench"

# The nine published HEST-Benchmark tasks (HF folder names). HCC is also in the repo,
# but is not part of the published results table.
TASKS = ["IDC", "PRAD", "PAAD", "SKCM", "COAD", "READ", "CCRCC", "LUNG", "LYMPH_IDC"]

IMG_KEYS = ("img", "imgs", "images")
BARCODE_KEYS = ("barcode", "barcodes")


# --------------------------------------------------------------------------- download
def download_tasks(root: str | Path, tasks: list[str], include_patches: bool = True) -> None:
    """Download benchmark tasks from Hugging Face (public, no token needed)."""
    from huggingface_hub import snapshot_download

    patterns = []
    for t in tasks:
        patterns += [f"{t}/splits/*", f"{t}/*.json", f"{t}/adata/*"]
        if include_patches:
            patterns.append(f"{t}/patches/*.h5")
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(root), allow_patterns=patterns)


def missing_files(root: str | Path, task: str, include_patches: bool = True) -> list[str]:
    """Files of a task that are not on disk yet (paths relative to the task folder).

    Checks the splits, the gene list, and every expression (and patch) file the splits refer to.
    Hugging Face writes each file under a temporary name and renames it when complete, so a file
    that exists is a whole file.
    """
    d = Path(root) / task
    if not list((d / "splits").glob("train_*.csv")):
        return ["splits/"]
    need = ["var_50genes.json"]
    for _, r in list_samples(d).iterrows():
        need.append(r.expr_path)
        if include_patches:
            need.append(r.patches_path)
    return [p for p in need if not (d / p).exists()]


def ensure_tasks(root: str | Path, tasks: list[str], include_patches: bool = True) -> None:
    """Download only the tasks that are incomplete on disk; does nothing (and needs no internet)
    when everything is already there. Safe to call at the top of every notebook."""
    todo = {}
    for t in tasks:
        miss = missing_files(root, t, include_patches)
        print(f"  {t:10s} {'ok' if not miss else f'missing {len(miss)} file(s), e.g. {miss[0]}'}")
        if miss:
            todo[t] = miss
    if not todo:
        print(f"all {len(tasks)} task(s) present in {root}")
        return
    print(f"downloading {sorted(todo)} from {HF_REPO} (resumes; files already present are skipped) ...")
    download_tasks(root, list(todo), include_patches=include_patches)
    still = {t: missing_files(root, t, include_patches) for t in todo}
    still = {t: m for t, m in still.items() if m}
    if still:
        raise FileNotFoundError(f"still missing after download: { {t: m[:3] for t, m in still.items()} }")
    print("download complete")


# --------------------------------------------------------------------------- splits / genes
def list_folds(task_dir: str | Path) -> list[int]:
    split_dir = Path(task_dir) / "splits"
    folds = sorted(int(p.stem.split("_")[1]) for p in split_dir.glob("train_*.csv"))
    if not folds:
        raise FileNotFoundError(f"No train_*.csv splits in {split_dir}")
    return folds


def load_split(task_dir: str | Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_dir = Path(task_dir) / "splits"
    return pd.read_csv(split_dir / f"train_{fold}.csv"), pd.read_csv(split_dir / f"test_{fold}.csv")


def list_samples(task_dir: str | Path) -> pd.DataFrame:
    """All samples of a task (union over folds), one row per sample."""
    frames = []
    for k in list_folds(task_dir):
        tr, te = load_split(task_dir, k)
        frames += [tr, te]
    return pd.concat(frames).drop_duplicates("sample_id").reset_index(drop=True)


def patient_groups(task_dir: str | Path) -> dict[str, str]:
    """Map each sample_id to a patient-group id, for grouped (patient-level) cross-validation.

    If <task>/patients.csv exists (columns: sample_id, patient), it is used as is. Otherwise groups
    are derived from the official folds: HEST-Benchmark folds are patient-stratified, so samples
    that appear together in a test split belong to the same patient (or, for ccRCC, whose 12 folds
    hold 2 patients each, to the same pair of patients). Derived groups are therefore never finer
    than patients, which is what leakage control needs: they can be coarser, which only makes
    inner CV more conservative.
    """
    override = Path(task_dir) / "patients.csv"
    if override.exists():
        df = pd.read_csv(override)
        return {str(s): str(p) for s, p in zip(df.sample_id, df.patient)}
    groups: dict[str, str] = {}
    for k in list_folds(task_dir):
        _, te = load_split(task_dir, k)
        members = [str(s) for s in te.sample_id]
        # union with any group a member already belongs to (a sample in several test splits)
        existing = {groups[s] for s in members if s in groups}
        gid = min(existing) if existing else f"g{k}"
        for s, g in list(groups.items()):
            if g in existing:
                groups[s] = gid
        for s in members:
            groups[s] = gid
    for s in list_samples(task_dir).sample_id:  # samples never in a test split: own group
        groups.setdefault(str(s), f"s:{s}")
    return groups


def load_genes(task_dir: str | Path, gene_list: str = "var_50genes.json") -> list[str]:
    with open(Path(task_dir) / gene_list) as f:
        return list(json.load(f)["genes"])


# --------------------------------------------------------------------------- patches
def _first_key(f: h5py.File, options: tuple[str, ...]) -> str | None:
    return next((k for k in options if k in f), None)


def decode_barcodes(arr) -> list[str]:
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1)[:, 0]
    return [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in arr]


def read_patch_meta(h5_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Barcodes and (x, y) coordinates of every patch in a patch file, without loading images."""
    with h5py.File(h5_path, "r") as f:
        bkey = _first_key(f, BARCODE_KEYS)
        if bkey is None:
            raise KeyError(f"No barcode dataset in {h5_path}; keys: {list(f.keys())}")
        barcodes = decode_barcodes(f[bkey][:])
        coords = np.asarray(f["coords"][:]).reshape(len(barcodes), -1)[:, :2]
    return barcodes, coords


def patch_count(h5_path: str | Path) -> int:
    with h5py.File(h5_path, "r") as f:
        return int(f[_first_key(f, IMG_KEYS)].shape[0])


class PatchDataset:
    """Torch-style dataset over the images of one patch file.

    The HDF5 file is opened lazily inside each worker process, which keeps
    multi-worker DataLoaders safe and avoids reopening the file per item.
    """

    def __init__(self, h5_path: str | Path, transform=None, indices: np.ndarray | None = None):
        self.h5_path = str(h5_path)
        self.transform = transform
        self._file = None
        with h5py.File(self.h5_path, "r") as f:
            self.img_key = _first_key(f, IMG_KEYS)
            n = int(f[self.img_key].shape[0])
        self.indices = np.arange(n) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        from PIL import Image

        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        img = np.asarray(self._file[self.img_key][self.indices[i]]).astype(np.uint8)
        img = Image.fromarray(img)
        return self.transform(img) if self.transform is not None else img

    def __getstate__(self):  # do not pickle open file handles into workers
        state = self.__dict__.copy()
        state["_file"] = None
        return state


# --------------------------------------------------------------------------- expression
TARGETS = ("log1p", "cp10k")


def _read_adata(expr_path: str | Path, barcodes: list[str]):
    import anndata as ad

    adata = ad.read_h5ad(expr_path)
    missing_bc = [b for b in barcodes if b not in adata.obs_names]
    if missing_bc:
        raise KeyError(f"{len(missing_bc)} patch barcodes missing from {expr_path}: {missing_bc[:5]}")
    return adata


def _dense(x) -> np.ndarray:
    from scipy import sparse

    return (x.toarray() if sparse.issparse(x) else np.asarray(x)).astype(np.float64)


def library_size(expr_path: str | Path, barcodes: list[str]) -> np.ndarray:
    """Total counts per spot over *all* genes in the file (not just the 50 targets)."""
    adata = _read_adata(expr_path, barcodes)
    return _dense(adata[barcodes].X).sum(1)


def load_expression(expr_path: str | Path, genes: list[str], barcodes: list[str], log1p: bool = True,
                    target: str = "log1p") -> np.ndarray:
    """(n_barcodes, n_genes) float32 matrix aligned to `barcodes` and `genes`.

    target="log1p"  HEST-Benchmark: raw counts -> log1p, no library-size normalisation (default).
    target="cp10k"  Sensitivity analysis: counts scaled to 10,000 per spot (over all genes) -> log1p.
                    In ST, library size tracks tissue structure (Bhuva et al. 2024), so this removes
                    some biology as well as depth; it is reported beside, not instead of, log1p.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    adata = _read_adata(expr_path, barcodes)
    missing_genes = [g for g in genes if g not in adata.var_names]
    if missing_genes:
        raise KeyError(f"{len(missing_genes)} genes missing from {expr_path}: {missing_genes[:5]}")
    x = _dense(adata[barcodes, genes].X)
    if target == "cp10k":
        lib = _dense(adata[barcodes].X).sum(1, keepdims=True)
        x = x / np.where(lib > 0, lib, 1.0) * 1e4
    if log1p:
        x = np.log1p(x)
    return x.astype(np.float32)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description="Download HEST-Benchmark tasks.")
    p.add_argument("--root", default="data/hest-bench")
    p.add_argument("--tasks", nargs="+", default=TASKS, help=f"Any of {TASKS} (or 'all')")
    p.add_argument("--no-patches", action="store_true", help="Only splits, gene lists and expression")
    a = p.parse_args()
    tasks = TASKS if a.tasks == ["all"] else a.tasks
    ensure_tasks(a.root, tasks, include_patches=not a.no_patches)
    for t in tasks:
        d = Path(a.root) / t
        print(f"{t}: {len(list_samples(d))} samples, {len(list_folds(d))} folds")


if __name__ == "__main__":
    main()
