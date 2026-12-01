"""Galería de pares de imágenes vecinas, agrupados por nivel de similitud.

Responsabilidad:
    - Cargar los embeddings guardados por ``similarity_probe`` y hallar el vecino más cercano de cada imagen.
    - Muestrear pares al azar en rangos de similitud (0.70-0.80, 0.80-0.90, 0.90-0.95, 0.95-0.98, >=0.98).
    - Guardar una hoja PNG por rango, con cada par lado a lado, para decidir A OJO qué umbral significa
      "misma escena / casi duplicado". Sin esa calibración, un umbral de similitud es solo un número.

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.pairs_gallery
    python -m src.modulo2_vision.pairs_gallery --per-bin 8 --seed 1
Salida: reports/figures/m2/pairs/pairs_<rango>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from src.modulo2_vision.similarity_probe import (
    DEFAULT_ROOT, OUT_EMB, OUT_IDX, centered_normalized,
)
from src.utils.config import resolve_path

BINS = [(0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 0.98), (0.98, 1.01)]
THUMB_H = 240


def load_thumb(path: Path) -> Image.Image:
    """Abre la imagen con orientación corregida y la reduce a una altura fija."""
    with Image.open(path) as img:
        img.draft("RGB", (640, 640))
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        return img.resize((max(1, round(w * THUMB_H / h)), THUMB_H))


def make_sheet(pairs: list, root: Path, out_path: Path, title: str) -> None:
    """Dibuja una fila por par: imagen A | imagen B, con similitud y nombres debajo."""
    rows = []
    for a, b, sim in pairs:
        ia = load_thumb(root / a["class"] / a["file"])
        ib = load_thumb(root / b["class"] / b["file"])
        row = Image.new("RGB", (ia.width + ib.width + 10, THUMB_H + 30), "white")
        row.paste(ia, (0, 0))
        row.paste(ib, (ia.width + 10, 0))
        ImageDraw.Draw(row).text(
            (4, THUMB_H + 6),
            f"sim={sim:.3f} | {a['class']}/{a['file']} <-> {b['class']}/{b['file']}",
            fill="black",
        )
        rows.append(row)
    width = max(r.width for r in rows)
    sheet = Image.new("RGB", (width, sum(r.height for r in rows) + 28), "white")
    ImageDraw.Draw(sheet).text((4, 8), title, fill="black")
    y = 28
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def sample_pairs(x: np.ndarray, index: pd.DataFrame, per_bin: int, seed: int) -> dict:
    """Devuelve {rango: [(fila_a, fila_b, similitud), ...]} con pares únicos (a,b) muestreados al azar."""
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    nn = sims.argmax(axis=1)
    nn_sim = sims[np.arange(len(x)), nn]
    rng = np.random.default_rng(seed)
    out = {}
    for lo, hi in BINS:
        cand = np.flatnonzero((nn_sim >= lo) & (nn_sim < hi))
        seen, pairs = set(), []
        for i in rng.permutation(cand):
            key = tuple(sorted((int(i), int(nn[i]))))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((index.iloc[i], index.iloc[nn[i]], float(nn_sim[i])))
            if len(pairs) == per_bin:
                break
        out[(lo, hi)] = (pairs, len(cand))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Galería de pares vecinos por nivel de similitud.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--per-bin", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="reports/figures/m2/pairs")
    args = parser.parse_args(argv)

    index = pd.read_csv(resolve_path(OUT_IDX))
    x = centered_normalized(np.load(resolve_path(OUT_EMB)))
    if len(index) != len(x):
        raise ValueError("El índice y los embeddings no coinciden; vuelve a correr similarity_probe.")
    root, out_dir = resolve_path(args.root), resolve_path(args.out_dir)

    for (lo, hi), (pairs, total) in sample_pairs(x, index, args.per_bin, args.seed).items():
        label = f"{lo:.2f}-{min(hi, 1.0):.2f}"
        if not pairs:
            print(f"Rango {label}: sin pares")
            continue
        out_path = out_dir / f"pairs_{label}.png"
        make_sheet(pairs, root, out_path, f"Vecinos con similitud {label} ({total} imágenes en este rango)")
        print(f"Rango {label}: {total:5d} imágenes -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
