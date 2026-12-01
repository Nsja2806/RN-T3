"""Sonda de similitud entre imágenes del Módulo 2: ¿hay casi-duplicados y dónde están?

Responsabilidad:
    - Extraer un vector de características (embedding) de cada imagen válida del inventario con una
      ResNet18 preentrenada en ImageNet. Solo LEE las imágenes; no modifica el dataset.
    - Medir cuánto se parece cada imagen a su vecina más cercana y compararlo con pares al azar.
    - Comprobar si los números consecutivos de ``img_N`` corresponden a imágenes parecidas.
    - Simular una partición aleatoria 70/15/15 y contar cuántas imágenes de prueba tienen un
      casi-duplicado en entrenamiento (la fuga de información que queremos evitar).
    - Guardar los embeddings para reutilizarlos después en la deduplicación y la partición por grupos.

Requiere haber ejecutado antes ``python -m src.modulo2_vision.inspect_dataset``.

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.similarity_probe
    python -m src.modulo2_vision.similarity_probe --reuse      # reutiliza embeddings ya calculados
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.utils.config import resolve_path

try:  # PyTorch solo se necesita para extraer embeddings; el análisis usa NumPy
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover
    torch = None
    DataLoader = None
    Dataset = object

DEFAULT_ROOT = "data/raw/m2/Multi-Class Driver Behavior Image Dataset"
DEFAULT_INVENTORY = "data/processed/m2/inventory.csv"
OUT_EMB = "data/processed/m2/embeddings_resnet18.npy"
OUT_IDX = "data/processed/m2/embeddings_index.csv"
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- extracción de embeddings
class ImagePaths(Dataset):
    """Lee imágenes de una lista de rutas y las convierte en tensores 224x224 normalizados."""

    def __init__(self, paths: Sequence[Path], transform) -> None:
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as img:
            img.draft("RGB", (320, 320))  # JPEG: decodifica a menor escala (acelera fotos de 12 MP)
            img = ImageOps.exif_transpose(img).convert("RGB")  # corrige orientación y quita el canal alfa
            return self.transform(img)


def extract_embeddings(
    paths: Sequence[Path], batch_size: int = 64, workers: int = 0, pretrained: bool = True
) -> np.ndarray:
    """Devuelve una matriz (n_imagenes, 512) con el vector de características de cada imagen."""
    if torch is None:
        raise ImportError("PyTorch no está instalado; revisa tu entorno (.venv).")
    from torchvision import models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()  # quitamos la cabeza de 1000 clases: nos quedamos con los 512 valores
    model.eval().to(device)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    loader = DataLoader(ImagePaths(paths, transform), batch_size=batch_size, num_workers=workers)

    chunks = []
    start = time.time()
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                feats = model(batch.to(device))
            chunks.append(feats.float().cpu().numpy())
            if step % 10 == 0 or step == len(loader):
                done = min(step * batch_size, len(paths))
                print(f"  [{done}/{len(paths)}] {time.time() - start:.0f}s en {device.type}")
    return np.concatenate(chunks, axis=0)


# --------------------------------------------------------------------------- análisis
def centered_normalized(emb: np.ndarray) -> np.ndarray:
    """Resta el promedio y normaliza a longitud 1: así el coseno de dos imágenes sin relación queda cerca de 0."""
    x = emb.astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _q(values: np.ndarray, qs=(0.5, 0.9, 0.99, 0.999)) -> str:
    return "  ".join(f"p{q * 100:g}={v:.3f}" for q, v in zip(qs, np.quantile(values, qs)))


def stratified_split(classes: np.ndarray, seed: int, fractions=(0.70, 0.15, 0.15)):
    """Partición aleatoria estratificada por clase (la que NO queremos usar, para medir su fuga)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for cls in np.unique(classes):
        idx = rng.permutation(np.flatnonzero(classes == cls))
        n_train = int(round(fractions[0] * len(idx)))
        n_val = int(round(fractions[1] * len(idx)))
        train.extend(idx[:n_train])
        test.extend(idx[n_train + n_val:])
    return np.array(train), np.array(test)


def analyze(df: pd.DataFrame, emb: np.ndarray, seed: int = 42, ref_threshold: float = 0.8,
            n_pairs: int = 200_000) -> dict:
    """Imprime las 5 tablas de la sonda y devuelve un resumen numérico."""
    x = centered_normalized(emb)
    n = len(x)
    classes = df["class"].to_numpy()
    patterns = df["name_pattern"].to_numpy()
    numbers = df["img_number"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    nn_idx = sims.argmax(axis=1)
    nn_sim = sims[np.arange(n), nn_idx]

    # ---- 1. pares al azar
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    rand_sim = (x[i] * x[j]).sum(axis=1)
    same = classes[i] == classes[j]
    print("\n== 1. Similitud entre pares AL AZAR (referencia de 'imágenes sin relación') ==")
    print(f"  misma clase     : {_q(rand_sim[same])}")
    print(f"  clases distintas: {_q(rand_sim[~same])}")

    # ---- 2. vecino más cercano
    print("\n== 2. Vecino más cercano de cada imagen ==")
    print(f"  similitud del vecino: {_q(nn_sim, (0.1, 0.5, 0.9, 0.99))}")
    for t in THRESHOLDS:
        print(f"  imágenes con un vecino de similitud >= {t}: {(nn_sim >= t).sum():5d}  ({(nn_sim >= t).mean():6.1%})")

    # ---- 3. con quién se parecen
    hi = nn_sim >= ref_threshold
    print(f"\n== 3. Las {int(hi.sum())} imágenes con vecino >= {ref_threshold}: ¿con quién se parecen? ==")
    if hi.any():
        print(f"  vecino de la misma clase       : {(classes[hi] == classes[nn_idx[hi]]).mean():6.1%}")
        print(f"  vecino del mismo patrón de nombre: {(patterns[hi] == patterns[nn_idx[hi]]).mean():6.1%}")
    else:
        print("  (ninguna)")

    # ---- 4. numeración consecutiva
    print("\n== 4. ¿Los números seguidos de img_N son imágenes parecidas? ==")
    gaps, pair_sims = [], []
    for cls in np.unique(classes):
        idx = np.flatnonzero((classes == cls) & ~np.isnan(numbers))
        idx = idx[np.argsort(numbers[idx])]
        if len(idx) < 2:
            continue
        gaps.append(np.diff(numbers[idx]))
        pair_sims.append((x[idx[:-1]] * x[idx[1:]]).sum(axis=1))
    if gaps:
        gaps, pair_sims = np.concatenate(gaps), np.concatenate(pair_sims)
        both = ~np.isnan(numbers[i]) & ~np.isnan(numbers[j]) & same
        print(f"  referencia (pares al azar de la misma clase, img_N): mediana={np.median(rand_sim[both]):.3f}")
        for lo, hi_gap, label in [(0, 5, "salto <= 5"), (5, 20, "salto 6-20"), (20, 100, "salto 21-100"),
                                  (100, np.inf, "salto > 100")]:
            m = (gaps > lo) & (gaps <= hi_gap)
            if m.any():
                print(f"  vecinos consecutivos con {label:<13}: n={int(m.sum()):5d}  mediana={np.median(pair_sims[m]):.3f}"
                      f"  fracción >= {ref_threshold}: {(pair_sims[m] >= ref_threshold).mean():6.1%}")

    # ---- 5. fuga de una partición aleatoria
    train, test = stratified_split(classes, seed)
    max_to_train = sims[np.ix_(test, train)].max(axis=1)
    print(f"\n== 5. Partición ALEATORIA 70/15/15: {len(test)} imágenes de prueba vs {len(train)} de entrenamiento ==")
    print(f"  similitud de cada imagen de prueba con su vecina más parecida en entrenamiento: {_q(max_to_train, (0.1, 0.5, 0.9, 0.99))}")
    for t in THRESHOLDS:
        print(f"  imágenes de prueba con un 'gemelo' en entrenamiento (>= {t}): {(max_to_train >= t).mean():6.1%}")

    return {"nn_sim": nn_sim, "rand_sim": rand_sim, "max_to_train": max_to_train}


# --------------------------------------------------------------------------- programa principal
def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sonda de similitud entre imágenes del Módulo 2.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--inventory", default=DEFAULT_INVENTORY)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0, help="Procesos de carga (en Windows, 0 es lo más seguro).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ref-threshold", type=float, default=0.8)
    parser.add_argument("--reuse", action="store_true", help="Reutiliza embeddings guardados si existen.")
    args = parser.parse_args(argv)

    inv_path = resolve_path(args.inventory)
    if not inv_path.exists():
        raise FileNotFoundError(f"Falta {inv_path}. Ejecuta primero: python -m src.modulo2_vision.inspect_dataset")
    df = pd.read_csv(inv_path)
    df = df[df["ok"]].reset_index(drop=True)
    root = resolve_path(args.root)
    emb_path, idx_path = resolve_path(OUT_EMB), resolve_path(OUT_IDX)

    if args.reuse and emb_path.exists() and idx_path.exists():
        saved = pd.read_csv(idx_path)
        emb = np.load(emb_path).astype(np.float32)
        if len(saved) != len(df) or not (saved["file"].to_numpy() == df["file"].to_numpy()).all():
            raise ValueError("Los embeddings guardados no coinciden con el inventario; ejecuta sin --reuse.")
        print(f"Embeddings reutilizados: {emb.shape}")
    else:
        paths = [root / c / f for c, f in zip(df["class"], df["file"])]
        print(f"Extrayendo embeddings de {len(paths)} imágenes...")
        emb = extract_embeddings(paths, batch_size=args.batch_size, workers=args.workers)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, emb.astype(np.float16))
        df[["class", "file", "name_pattern", "img_number"]].to_csv(idx_path, index=False, encoding="utf-8")
        print(f"[OK] Embeddings guardados en {emb_path}")

    analyze(df, emb, seed=args.seed, ref_threshold=args.ref_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
