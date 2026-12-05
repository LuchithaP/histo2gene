"""GPU helpers for small cards (tuned for a 6 GB laptop RTX 4050, works on any CUDA GPU).

What lives here:
  report()                 print the GPU, its memory and bf16 support; explain how to fix a CPU-only torch
  setup()                  TF32 matmuls and cuDNN autotuning (safe speed-ups on Ampere/Ada GPUs)
  is_oom(e) / free()       recognise a CUDA out-of-memory error, release cached memory
  forward_chunked(...)     run a model over a batch in chunks, halving the chunk on out-of-memory
  store_matmul_weights_bf16(...)  halve weight memory without changing results under bf16 autocast
  enable_grad_checkpointing(model)   trade compute for memory during fine-tuning
  save_atomic(obj, path)   torch.save via a temporary file, so a crash never leaves a half-written file
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import torch
import torch.nn as nn

TORCH_CUDA_INSTALL = (
    "pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu132\n"
    "(check the exact command for your driver at https://pytorch.org/get-started/locally/)"
)


def report() -> dict:
    """Print what PyTorch sees and return it as a dict."""
    info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if not info["cuda_available"]:
        print(f"torch {torch.__version__}: no usable CUDA GPU.")
        if torch.version.cuda is None:
            print("This is a CPU-only PyTorch build. Install a CUDA build into the project's .venv:\n  "
                  + TORCH_CUDA_INSTALL)
        else:
            print("PyTorch has CUDA, but no GPU is visible: update the NVIDIA driver, or check that the laptop "
                  "is not in a power mode that disables the discrete GPU.")
        return info
    p = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    info.update(name=p.name, total_gb=round(total_b / 1e9, 2), free_gb=round(free_b / 1e9, 2),
                capability=f"{p.major}.{p.minor}", bf16=torch.cuda.is_bf16_supported())
    print(f"{p.name} | {info['total_gb']} GB total, {info['free_gb']} GB free | compute {info['capability']} | "
          f"bf16 {info['bf16']} | torch {torch.__version__} (CUDA {torch.version.cuda})")
    if total_b < 8e9:
        print("Small GPU: weights of Linear/Conv layers are stored in bf16, fine-tuning uses gradient "
              "checkpointing with micro-batches, and batch sizes shrink automatically on out-of-memory.")
    return info


def setup() -> None:
    """Fast, accuracy-neutral defaults for training/inference on Ampere/Ada GPUs."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


MATMUL_MODULES = (nn.Linear, nn.Conv2d)


def store_matmul_weights_bf16(model: nn.Module, device: torch.device, choice: str = "auto") -> bool:
    """Store the weights of Linear and Conv2d layers in bf16 (in place). Returns True if it did.

    Under bf16 autocast (which every forward pass on CUDA uses) these layers already round their
    weights to bf16 before multiplying, so storing them in bf16 gives the *same* numbers while
    halving weight memory and skipping autocast's per-step weight copies. Norm layers, position
    embeddings, class tokens and layer-scale stay fp32, so the residual stream keeps fp32 precision.
    This is what lets ViT-g (1.1B parameters, 4.5 GB in fp32) run on a 6 GB card.

    choice: "auto" (bf16 on CUDA, fp32 on CPU, where there is no autocast), "bf16" or "fp32".
    Call it *before* adding LoRA adapters, so the trainable adapters stay fp32.
    """
    if choice not in ("auto", "bf16", "fp32"):
        raise ValueError(f"weight dtype must be auto, bf16 or fp32, not {choice!r}")
    if choice == "fp32" or device.type != "cuda":
        return False
    for m in model.modules():
        if isinstance(m, MATMUL_MODULES):
            m.to(torch.bfloat16)
    return True


def forward_chunked(fn, x: torch.Tensor, chunk: int) -> tuple[torch.Tensor, int]:
    """Apply fn to x in chunks of `chunk` rows. On CUDA out-of-memory, halve the chunk and retry.

    Returns (concatenated output, chunk size that worked) so the caller can keep the smaller size.
    Only for inference (no autograd graph is kept across chunks).
    """
    while True:
        try:
            outs = [fn(x[i:i + chunk]) for i in range(0, len(x), chunk)]
            return torch.cat(outs), chunk
        except RuntimeError as e:
            if not is_oom(e) or chunk == 1:
                raise
            outs = None
            free()
            chunk = max(1, chunk // 2)
            print(f"  [gpu] out of memory: retrying with chunks of {chunk}")


def enable_grad_checkpointing(model: nn.Module) -> bool:
    """Turn on activation checkpointing in timm and Hugging Face backbones (non-reentrant, so LoRA
    parameters inside frozen blocks still get gradients). Returns True if a backbone was found."""
    found = False
    for m in model.modules():
        if hasattr(m, "set_grad_checkpointing") and hasattr(m, "blocks"):  # timm ViT
            try:
                from timm.layers import set_reentrant_ckpt

                set_reentrant_ckpt(False)
            except ImportError:
                pass
            m.set_grad_checkpointing(True)
            found = True
        elif hasattr(m, "gradient_checkpointing_enable") and getattr(m, "supports_gradient_checkpointing", False):
            kw = {"use_reentrant": False}
            if hasattr(m, "activation_checkpointing_enable"):
                m.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)
            else:
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)
            found = True
    return found


def save_atomic(obj, path: str | Path) -> None:
    """torch.save to path.tmp, then rename: an interrupted save never replaces a good checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
