"""Arquitecturas del Módulo 2: CNN propia (desde cero) y modelos preentrenados con fine-tuning.

Responsabilidad:
    - ``custom_cnn``: red convolucional pequeña entrenada desde cero (≈1.2 M de parámetros).
    - ``resnet18``, ``mobilenet_v3_small``, ``efficientnet_b0``: modelos de torchvision con pesos de ImageNet
      y la capa final reemplazada por una de ``num_classes`` salidas (con dropout).
    - Pesos preentrenados offline-first: se descargan UNA vez a ``<model_dir>/pretrained/<arch>_imagenet.pth``
      y desde entonces se cargan del disco local sin internet.
    - Separa parámetros del cuerpo (``backbone``) y de la cabeza (``head``) para usar tasas de aprendizaje distintas
      y para congelar el cuerpo las primeras épocas.
    - Indica la capa objetivo de Grad-CAM de cada arquitectura.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from torch import nn

ARCHS = ("custom_cnn", "resnet18", "mobilenet_v3_small", "efficientnet_b0")
PRETRAINED_ARCHS = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


class CustomCNN(nn.Module):
    """4 bloques [Conv-BN-ReLU x2 + MaxPool] con 32/64/128/256 canales, pooling global y capa lineal."""

    def __init__(self, num_classes: int, dropout: float = 0.3, widths: Tuple[int, ...] = (32, 64, 128, 256),
                 stem_stride: int = 1) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        in_c = 3
        for k, w in enumerate(widths):
            # stem_stride=2: la primera convolución avanza de 2 en 2 píxeles (≈3-4 veces menos cómputo)
            blocks += [
                nn.Conv2d(in_c, w, 3, stride=stem_stride if k == 0 else 1, padding=1, bias=False),
                nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_c = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_c, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def _torchvision_model(arch: str, imagenet_weights: bool) -> nn.Module:
    from torchvision import models

    if arch == "resnet18":
        return models.resnet18(weights=models.ResNet18_Weights.DEFAULT if imagenet_weights else None)
    if arch == "mobilenet_v3_small":
        return models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if imagenet_weights else None)
    if arch == "efficientnet_b0":
        return models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if imagenet_weights else None)
    raise ValueError(f"Arquitectura no soportada: {arch}. Opciones: {ARCHS}")


def pretrained_path(arch: str, weights_dir: str | Path) -> Path:
    return Path(weights_dir) / f"{arch}_imagenet.pth"


def ensure_pretrained_weights(arch: str, weights_dir: str | Path) -> Path:
    """Devuelve la ruta local de los pesos de ImageNet; si no existen, los descarga una vez y los guarda."""
    path = pretrained_path(arch, weights_dir)
    if not path.exists():
        print(f"Descargando pesos de ImageNet para {arch} (solo esta vez) -> {path}")
        model = _torchvision_model(arch, imagenet_weights=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return path


def build_model(arch: str, num_classes: int, dropout: float = 0.3, weights_dir: str | Path = "models/m2/pretrained",
                pretrained: bool = True, stem_stride: int = 1) -> nn.Module:
    """Construye la red. ``pretrained`` se ignora para ``custom_cnn`` (siempre desde cero)."""
    if arch == "custom_cnn":
        return CustomCNN(num_classes, dropout, stem_stride=stem_stride)

    model = _torchvision_model(arch, imagenet_weights=False)
    if pretrained:
        state = torch.load(ensure_pretrained_weights(arch, weights_dir), map_location="cpu", weights_only=True)
        model.load_state_dict(state)

    if arch == "resnet18":
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif arch == "mobilenet_v3_small":
        model.classifier[2] = nn.Dropout(dropout)  # classifier = [Linear, Hardswish, Dropout, Linear]
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    else:  # efficientnet_b0
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, num_classes))
    return model


def head_module(model: nn.Module, arch: str) -> nn.Module:
    """La parte que se entrena siempre (clasificador); el resto es el cuerpo."""
    return model.fc if arch == "resnet18" else model.classifier


def split_parameters(model: nn.Module, arch: str) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Devuelve (parámetros del cuerpo, parámetros de la cabeza)."""
    head_ids = {id(p) for p in head_module(model, arch).parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    return backbone, head


def gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Última capa convolucional, donde Grad-CAM mide qué zonas influyen en la decisión."""
    if arch == "resnet18":
        return model.layer4[-1]
    if arch in ("mobilenet_v3_small", "efficientnet_b0"):
        return model.features[-1]
    return model.features[-2]  # custom_cnn: la última ReLU, antes del MaxPool final


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
