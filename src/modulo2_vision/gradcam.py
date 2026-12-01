"""Grad-CAM del Módulo 2: ¿en qué zonas de la imagen se apoya el modelo para decidir?

Responsabilidad:
    - Implementar Grad-CAM (Selvaraju et al., 2017) sin librerías externas: mapa de calor =
      ReLU(suma de los mapas de la última capa convolucional ponderados por el gradiente medio de la clase).
    - Cargar los mejores pesos guardados (models/m2/<etiqueta>_best.pt) y explicar la PREDICCIÓN del modelo en la prueba.
    - Figuras: aciertos y errores por clase (grupos distintos) y mapa promedio por clase (¿mira siempre el mismo sitio?).
    - Número de apoyo: fracción de la atención en el centro de la imagen (si todo estuviera repartido parejo daría 0.25),
      por clase y por fuente de la foto.
    - Hoja con TODAS las imágenes de la fuente 'timestamp' para contar a ojo el ícono de pausa y ver si delata la clase.
    - ``explain`` es reutilizable por la página de Streamlit.

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.gradcam --tag resnet18
    python -m src.modulo2_vision.gradcam --tag custom_cnn_stem2
Cada etiqueta necesita models/m2/<etiqueta>_best.pt (lo crea el modo eval30).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.modulo2_vision.models import build_model, gradcam_target_layer  # noqa: E402
from src.modulo2_vision.pairs_gallery import load_thumb  # noqa: E402
from src.utils.config import add_config_override_args, load_module_config, resolve_path  # noqa: E402


class GradCAM:
    """Engancha una capa: guarda su salida y el gradiente que le llega al hacer ``backward`` de la clase elegida."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module) -> None:
        self.model, self.acts, self.grads = model, None, None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output) -> None:
        self.acts = output
        output.register_hook(lambda g: setattr(self, "grads", g))

    def close(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> Tuple[np.ndarray, np.ndarray]:
        """x: (B,3,H,W) ya normalizado. Devuelve (mapas (B,H,W) en [0,1], probabilidades (B,K)).
        Sin ``target`` se explica la clase que el modelo predijo."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(1)
        tgt = logits.argmax(1) if target is None else target
        logits.gather(1, tgt[:, None]).sum().backward()  # muestras independientes (eval): el gradiente no se mezcla
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)  # cada imagen en [0, 1]
        return cam[:, 0].detach().cpu().numpy(), probs.detach().cpu().numpy()


def explain(model: torch.nn.Module, arch: str, images_uint8: np.ndarray, mean: List[float], std: List[float],
            device: torch.device, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Grad-CAM de la clase predicha para un arreglo (N,H,W,3) uint8. Devuelve (mapas (N,H,W), probabilidades (N,K))."""
    model.eval()
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    cam_engine = GradCAM(model, gradcam_target_layer(model, arch))
    cams, probs = [], []
    try:
        for i in range(0, len(images_uint8), batch_size):
            xb = torch.from_numpy(images_uint8[i:i + batch_size]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
            c, p = cam_engine((xb - m) / s)
            cams.append(c)
            probs.append(p)
    finally:
        cam_engine.close()
    return np.concatenate(cams), np.concatenate(probs)


def load_checkpoint(config: Dict[str, Any], tag: str, device: torch.device):
    path = resolve_path(config["paths"]["model_dir"]) / f"{tag}_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Se crea al terminar `train --mode eval30` de esa configuración.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    stride = int(re.search(r"_stem(\d+)", tag).group(1)) if "_stem" in tag else 1  # el checkpoint no lo guarda
    model = build_model(arch, len(ckpt["class_names"]), float(ckpt["dropout"]), pretrained=False, stem_stride=stride)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), arch, ckpt


def overlay(ax, img: np.ndarray, cam: np.ndarray, title: str) -> None:
    ax.imshow(img)
    ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def pick_examples(mask: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n: int) -> List[int]:
    """Hasta ``n`` índices al azar de ``mask`` pero de grupos (≈ conductores) distintos."""
    chosen, seen = [], set()
    for i in rng.permutation(np.flatnonzero(mask)):
        if groups[i] not in seen:
            chosen.append(int(i))
            seen.add(groups[i])
        if len(chosen) == n:
            break
    return chosen


def example_sheet(images, cams, probs, y, pred, groups, class_names, correct: bool, n: int, title: str, path: Path,
                  seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    k = len(class_names)
    fig, axes = plt.subplots(k, n, figsize=(2.3 * n, 2.5 * k), squeeze=False)
    for c in range(k):
        mask = (y == c) & ((pred == c) if correct else (pred != c))
        idx = pick_examples(mask, groups, rng, n)
        for j in range(n):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(idx):
                i = idx[j]
                overlay(ax, images[i], cams[i], f"real {class_names[y[i]]}\npred {class_names[pred[i]]} ({probs[i].max():.2f})")
            elif j == 0:
                ax.text(0.5, 0.5, f"sin {'aciertos' if correct else 'errores'}\nen {class_names[c]}", ha="center")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def center_mass(cams: np.ndarray) -> np.ndarray:
    """Fracción de la atención dentro del cuadro central (mitad de ancho y de alto, 25 % del área)."""
    h, w = cams.shape[1:]
    inner = cams[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4].sum((1, 2))
    return inner / (cams.sum((1, 2)) + 1e-8)


def timestamp_sheet(manifest: pd.DataFrame, root: Path, path: Path, cols: int = 15) -> None:
    ts = manifest[manifest["name_pattern"] == "timestamp"].reset_index(drop=True)
    rows = int(np.ceil(len(ts) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.5 * cols, 1.25 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, r in ts.iterrows():
        ax = axes[i // cols, i % cols]
        ax.imshow(load_thumb(root / r["relpath"]))
        ax.set_title(f"{i}: clase {r['label']} ({r['split'][:2]})", fontsize=5.5, pad=1)
    fig.suptitle("Fuente 'timestamp': número = fila, clase = etiqueta (0 safe, 1 texting, 2 talking, 3 turning, 4 other), "
                 "letra = partición", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print("\n== 'timestamp': imágenes por clase y partición ==")
    print(pd.crosstab(ts["class"], ts["split"]).to_string())


def run_gradcam(config: Dict[str, Any], tag: str, per_class: int = 4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = resolve_path(config["paths"]["processed_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    metrics_dir = resolve_path(config["paths"]["metrics_file"]).parent
    root = resolve_path(config["paths"]["raw_dir"]) / config["data"]["dataset_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(config["data"]["class_names"])

    model, arch, ckpt = load_checkpoint(config, tag, device)
    manifest = pd.read_csv(proc / "manifest.csv")
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    images = np.load(proc / "images_test.npy")
    y = np.load(proc / "labels_test.npy")
    if len(images) != len(test) or not np.array_equal(y, test["label"].to_numpy()):
        raise ValueError("images_test.npy / labels_test.npy no coinciden con manifest.csv (¿partición regenerada?).")

    norm = ckpt["normalization"]
    cams, probs = explain(model, arch, images, norm["mean"], norm["std"], device)
    pred = probs.argmax(1)
    print(f"{tag}: semilla {ckpt['seed']}, val Macro-F1 {ckpt['val_macro_f1']:.3f} | "
          f"acierto en prueba de ESTA semilla: {(pred == y).mean():.3f} (solo una semilla; la cifra oficial es la de las 30)")

    groups = test["group"].to_numpy()
    example_sheet(images, cams, probs, y, pred, groups, class_names, True, per_class,
                  f"Grad-CAM de {tag}: ACIERTOS (rojo = zona que más pesa en la decisión)",
                  fig_dir / f"gradcam_{tag}_aciertos.png")
    example_sheet(images, cams, probs, y, pred, groups, class_names, False, per_class,
                  f"Grad-CAM de {tag}: ERRORES", fig_dir / f"gradcam_{tag}_errores.png", seed=1)

    # mapa promedio por clase predicha
    fig, axes = plt.subplots(1, len(class_names), figsize=(2.6 * len(class_names), 2.8))
    for c, ax in enumerate(axes):
        sel = pred == c
        ax.imshow(cams[sel].mean(0) if sel.any() else np.zeros(cams.shape[1:]), cmap="jet", vmin=0, vmax=1)
        ax.set_title(f"{class_names[c]}\n(n={int(sel.sum())})", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Atención promedio por clase predicha ({tag})", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"gradcam_{tag}_promedio_por_clase.png", dpi=110)
    plt.close(fig)

    # números de apoyo
    cm = center_mass(cams)
    by_class = pd.Series(cm).groupby(pd.Series(class_names)[pred].to_numpy()).agg(["mean", "count"]).round(3)
    by_source = pd.Series(cm).groupby(test["name_pattern"].to_numpy()).agg(["mean", "count"]).round(3)
    print("\n== Fracción de la atención en el cuadro central (parejo = 0.25) ==")
    print("por clase predicha:\n" + by_class.to_string())
    print("por fuente:\n" + by_source.to_string())
    by_class.to_csv(metrics_dir / f"m2_gradcam_{tag}_centro_por_clase.csv", encoding="utf-8")

    timestamp_sheet(manifest, root, fig_dir / "timestamp_todas.png")
    print(f"\n[OK] Figuras en {fig_dir}: gradcam_{tag}_*.png y timestamp_todas.png")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Grad-CAM del Módulo 2 sobre la partición de prueba.")
    parser.add_argument("--tag", default="resnet18", help="Etiqueta del modelo: resnet18, custom_cnn_stem2, ...")
    parser.add_argument("--per-class", type=int, default=4)
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    run_gradcam(load_module_config("m2", overrides=args.override, seed_override=args.seed), args.tag, args.per_class)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
