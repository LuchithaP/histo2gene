"""Patch encoders (pathology foundation models + baselines) behind one interface.

Every encoder maps a batch of 224x224 RGB patches (B, 3, 224, 224) to embeddings (B, D).
Loading arguments follow each model's Hugging Face model card. Gated models need you to
accept the licence on the model page and set HF_TOKEN (or run `huggingface-cli login`).
If a gated model fails to load, re-check its card: authors occasionally change the
recommended arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HOPTIMUS_MEAN, HOPTIMUS_STD = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)


def eval_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size: int = 224) -> Callable:
    return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])


class HEDJitter:
    """Stain augmentation in haematoxylin-eosin-DAB space (Tellez et al. 2018, 2019).

    RGB -> optical density -> HED via the Ruifrok-Johnston stain matrix; each stain channel is scaled
    by U(1-sigma, 1+sigma) and shifted by U(-sigma, sigma); then back to RGB. sigma=0.05 is the "light"
    setting Tellez et al. found slightly best. Works on a (3, H, W) tensor in [0, 1] (after ToTensor).
    """

    RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
    HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)

    def __init__(self, sigma: float = 0.05):
        self.sigma = sigma

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        od = -torch.log(img.clamp(min=1e-6)).permute(1, 2, 0)            # (H, W, 3)
        hed = od @ self.HED_FROM_RGB
        a = 1 + (torch.rand(3) * 2 - 1) * self.sigma
        b = (torch.rand(3) * 2 - 1) * self.sigma
        rgb = torch.exp(-((hed * a + b) @ self.RGB_FROM_HED))
        return rgb.clamp(0, 1).permute(2, 0, 1).contiguous()


def train_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size: int = 224, color: str = "hed") -> Callable:
    """Augmentations for fine-tuning.

    Flips and 90-degree rotations are exact symmetries of histology (Veeling et al. 2018).
    Colour: "hed" (default) = light stain jitter in HED space, the evidence-backed choice
    (Tellez et al. 2019); "rgb" = generic ColorJitter (the original setting); "none".
    """
    if color not in ("hed", "rgb", "none"):
        raise ValueError(f"color must be hed, rgb or none, not {color!r}")
    colour = [HEDJitter(0.05)] if color == "hed" else []  # tensor-space, after ToTensor
    pil_colour = [T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)] if color == "rgb" else []
    return T.Compose([
        T.Resize(size), T.CenterCrop(size),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
        *pil_colour,
        T.ToTensor(), *colour, T.Normalize(mean, std),
    ])


@dataclass
class Encoder:
    name: str
    model: nn.Module           # forward: (B,3,224,224) -> (B, dim)
    dim: int
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD
    lora_targets: list[str] = field(default_factory=list)  # module names for LoRA; empty = no LoRA

    @property
    def transform(self) -> Callable:
        return eval_transform(self.mean, self.std)

    @property
    def train_transform(self) -> Callable:
        return train_transform(self.mean, self.std)

    def make_train_transform(self, color: str = "hed") -> Callable:
        return train_transform(self.mean, self.std, color=color)


# --------------------------------------------------------------------------- wrappers
class _HFCls(nn.Module):
    """Hugging Face transformers ViT -> CLS token."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(pixel_values=x).last_hidden_state[:, 0]


class _TimmPooled(nn.Module):
    """timm ViT with num_classes=0 -> pooled (CLS) features. Handles token outputs too."""

    def __init__(self, model: nn.Module, virchow_style: bool = False, n_prefix: int = 1):
        super().__init__()
        self.model = model
        self.virchow_style = virchow_style
        self.n_prefix = n_prefix

    def forward(self, x):
        out = self.model(x)
        if out.ndim == 3:  # token sequence (B, N, C)
            cls = out[:, 0]
            if self.virchow_style:  # Virchow card: concat CLS with mean of patch tokens (skip register tokens)
                return torch.cat([cls, out[:, self.n_prefix:].mean(1)], dim=-1)
            return cls
        return out


class _ResNet50Trunc(nn.Module):
    """ImageNet ResNet50 truncated after layer3 + average pool (1024-d), as in CLAM/HEST baselines."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.body(x)).flatten(1)


# --------------------------------------------------------------------------- builders
def _resnet50():
    return Encoder("resnet50", _ResNet50Trunc(), 1024)


def _phikon():
    from transformers import ViTModel

    m = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False)
    return Encoder("phikon", _HFCls(m), 768, lora_targets=["query", "value"])


def _phikon_v2():
    from transformers import AutoModel

    m = AutoModel.from_pretrained("owkin/phikon-v2")
    return Encoder("phikon_v2", _HFCls(m), 1024, lora_targets=["query", "value"])


def _uni():
    import timm

    m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    return Encoder("uni", _TimmPooled(m), 1024, lora_targets=["qkv"])


def _uni2_h():
    import timm

    kwargs = dict(
        img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
        mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
        reg_tokens=8, dynamic_img_size=True,
    )
    m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kwargs)
    return Encoder("uni2_h", _TimmPooled(m), 1536, lora_targets=["qkv"])


def _hoptimus(version: int):
    import timm

    m = timm.create_model(f"hf-hub:bioptimus/H-optimus-{version}", pretrained=True,
                          init_values=1e-5, dynamic_img_size=False)
    return Encoder(f"hoptimus{version}", _TimmPooled(m), 1536, HOPTIMUS_MEAN, HOPTIMUS_STD, lora_targets=["qkv"])


def _virchow2():
    import timm

    m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                          mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    # Virchow2 tokens: 1 CLS + 4 register + 256 patch tokens
    return Encoder("virchow2", _TimmPooled(m, virchow_style=True, n_prefix=5), 2560, lora_targets=["qkv"])


def _debug_vit():
    """Tiny randomly initialised ViT: no download, used for tests and dry runs."""
    import timm

    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    return Encoder("debug_vit", _TimmPooled(m), 192, lora_targets=["qkv"])


REGISTRY: dict[str, Callable[[], Encoder]] = {
    "resnet50": _resnet50,
    "phikon": _phikon,
    "phikon_v2": _phikon_v2,
    "uni": _uni,
    "uni2_h": _uni2_h,
    "hoptimus0": lambda: _hoptimus(0),
    "hoptimus1": lambda: _hoptimus(1),
    "virchow2": _virchow2,
    "debug_vit": _debug_vit,
}

GATED = {"uni", "uni2_h", "hoptimus0", "hoptimus1", "virchow2"}


def build_encoder(name: str) -> Encoder:
    if name not in REGISTRY:
        raise KeyError(f"Unknown encoder '{name}'. Options: {sorted(REGISTRY)}")
    return REGISTRY[name]()
