"""Crea el caché mínimo del modo demo del Módulo 2 (data/processed/m2/demo/).

Para qué sirve: los arreglos completos (images_*.npy, ~1 GB) no caben en GitHub. Este script toma una
muestra pequeña, estratificada por clase, de cada partición y la guarda aparte. Con ella,
``python run.py train --module m2 --mode demo`` corre en un clon limpio, sin data/raw/ ni los .npy completos.

IMPORTANTE: el demo con este caché solo demuestra que el pipeline funciona. NO produce resultados
científicos; las cifras oficiales salen de las 30 semillas sobre los datos completos.

Solo LEE data/processed/m2/ (manifest.csv, images_*.npy, labels_*.npy) y escribe en data/processed/m2/demo/.
No toca los archivos completos.

Uso (desde la raíz, con los datos completos ya generados):
    python -m src.modulo2_vision.make_demo_cache
"""
from __future__ import annotations

import argparse
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config import add_config_override_args, load_module_config, resolve_path

SPLITS = ("train", "val", "test")
# Imágenes por partición: 128 en train (igual que max_samples del modo demo) y 48 en val/test.
N_PER_SPLIT = {"train": 128, "val": 48, "test": 48}
SAMPLE_SEED = 42


def stratified_indices(rows: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Elige n filas repartidas lo más parejo posible entre las clases (determinista con la semilla)."""
    rng = np.random.default_rng(seed)
    classes = sorted(rows["label"].unique())
    per_class = max(1, n // len(classes))
    chosen: list[int] = []
    for c in classes:
        idx = np.flatnonzero(rows["label"].to_numpy() == c)
        take = min(per_class, len(idx))
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    # Si faltan por redondeo, se completa con filas al azar que aún no estén elegidas.
    rest = np.setdiff1d(np.arange(len(rows)), np.array(chosen, dtype=int))
    missing = n - len(chosen)
    if missing > 0 and len(rest) > 0:
        chosen.extend(rng.choice(rest, size=min(missing, len(rest)), replace=False).tolist())
    return np.sort(np.array(chosen, dtype=int))


def build_demo_cache(config: dict) -> None:
    proc = resolve_path(config["paths"]["processed_dir"])
    out = proc / "demo"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(proc / "manifest.csv")
    kept_rows = []
    for name in SPLITS:
        rows = manifest[manifest["split"] == name].reset_index(drop=True)
        images = np.load(proc / f"images_{name}.npy", mmap_mode="r")  # mmap: no carga el GB completo en memoria
        labels = np.load(proc / f"labels_{name}.npy")
        idx = stratified_indices(rows, N_PER_SPLIT[name], SAMPLE_SEED)
        np.save(out / f"images_{name}.npy", np.ascontiguousarray(images[idx]))
        np.save(out / f"labels_{name}.npy", labels[idx])
        kept_rows.append(rows.iloc[idx])
        counts = pd.Series(labels[idx]).value_counts().sort_index().to_dict()
        print(f"  {name}: {len(idx)} imágenes (por clase: {counts})")
    pd.concat(kept_rows, ignore_index=True).to_csv(out / "manifest.csv", index=False)
    print(f"Caché demo guardado en {out}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Crea el caché mínimo del modo demo del Módulo 2.")
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    config = load_module_config("m2", overrides=args.override, seed_override=args.seed)
    build_demo_cache(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
