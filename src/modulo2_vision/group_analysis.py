
"""Agrupación por similitud y partición por grupos del Módulo 2.
 
Responsabilidad:
    - Unir en un mismo GRUPO las imágenes conectadas por similitud >= umbral (componentes conexas,
      es decir, "amigo de amigo"). Cada grupo es una escena/sesión que nunca debe quedar repartida
      entre entrenamiento, validación y prueba.
    - Mostrar, para varios umbrales, cuántos grupos salen y cuánto pesa el más grande
      (si un solo grupo se traga casi todo, ese umbral no sirve para partir).
    - Con el umbral elegido, partir por grupos en ~70/15/15 y VERIFICAR que la fuga baja
      (comparar con la partición aleatoria de similarity_probe).
    - Guardar el CSV de grupos y de partición para el preprocesamiento.
 
Uso (desde la raíz del repo):
    python -m src.modulo2_vision.group_analysis                  # solo explora umbrales
    python -m src.modulo2_vision.group_analysis --threshold 0.8  # además parte y guarda
"""
 
from __future__ import annotations
 
import argparse
from typing import Optional
 
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
 
from src.modulo2_vision.similarity_probe import OUT_EMB, OUT_IDX, centered_normalized
from src.utils.config import resolve_path
 
SCAN = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
 
 
def make_groups(sims: np.ndarray, threshold: float) -> np.ndarray:
    """Etiqueta de grupo por imagen: componentes conexas del grafo 'similitud >= umbral'."""
    adj = csr_matrix(sims >= threshold)
    _, labels = connected_components(adj, directed=False)
    return labels
 
 
def scan_thresholds(sims: np.ndarray, df: pd.DataFrame) -> None:
    n = len(df)
    print(f"{'umbral':>6} {'grupos':>7} {'unitarios':>9} {'mayor':>6} {'mayor %':>8} {'top-5 tamaños':>28} "
          f"{'mezclan clases':>15}")
    for t in SCAN:
        labels = make_groups(sims, t)
        sizes = np.bincount(labels)
        n_cls = df.groupby(labels)["class"].nunique()
        top5 = ",".join(str(s) for s in np.sort(sizes)[::-1][:5])
        print(f"{t:>6.2f} {len(sizes):>7d} {int((sizes == 1).sum()):>9d} {sizes.max():>6d} "
              f"{sizes.max() / n:>8.1%} {top5:>28} {int((n_cls > 1).sum()):>9d}/{len(sizes)}")
 
 
def split_by_groups(df: pd.DataFrame, labels: np.ndarray, seed: int) -> np.ndarray:
    """Asigna cada GRUPO entero a train/val/test buscando ~70/15/15 en cada celda (clase, fuente).
 
    La fuente es el patrón de nombre (img_numerado / otro / timestamp). Equilibrar por clase Y fuente evita que
    una fuente rara caiga casi entera en un solo conjunto (voraz, grupos grandes primero).
    """
    rng = np.random.default_rng(seed)
    cells = df["class"] + "|" + df["name_pattern"]
    classes = sorted(cells.unique())
    cls_idx = {c: k for k, c in enumerate(classes)}
    g_counts = np.zeros((labels.max() + 1, len(classes)))
    for g, c in zip(labels, cells):
        g_counts[g, cls_idx[c]] += 1
    target = {s: f * g_counts.sum(axis=0) for s, f in FRACTIONS.items()}
    current = {s: np.zeros(len(classes)) for s in FRACTIONS}
    order = sorted(rng.permutation(len(g_counts)), key=lambda g: -g_counts[g].sum())  # desempate al azar
    assign = {}
    for g in order:
        # elige el split con mayor déficit relativo en las clases presentes en este grupo
        def deficit(s):
            present = g_counts[g] > 0
            return ((target[s][present] - current[s][present]) / target[s][present]).sum()
        best = max(FRACTIONS, key=deficit)
        assign[g] = best
        current[best] += g_counts[g]
    return np.array([assign[g] for g in labels])
 
 
def report_split(df: pd.DataFrame, split: np.ndarray, sims: np.ndarray) -> None:
    print("\nImágenes por partición y clase:")
    print(pd.crosstab(df["class"], split, margins=True).to_string())
    print("\nImágenes por partición y fuente (patrón de nombre):")
    print(pd.crosstab(df["name_pattern"], split, margins=True).to_string())
    print("\nProporción por partición:", {s: f"{(split == s).mean():.1%}" for s in FRACTIONS})
    test, train = np.flatnonzero(split == "test"), np.flatnonzero(split == "train")
    mx = sims[np.ix_(test, train)].max(axis=1)
    print(f"\nFUGA tras partir por grupos: {len(test)} imágenes de prueba vs {len(train)} de entrenamiento")
    for t in (0.7, 0.8, 0.9):
        print(f"  prueba con 'gemelo' en entrenamiento (>= {t}): {(mx >= t).mean():6.1%}")
    print(f"  similitud máxima prueba-entrenamiento: mediana={np.median(mx):.3f}  máximo={mx.max():.3f}")
 
 
def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Grupos por similitud y partición por grupos (M2).")
    parser.add_argument("--threshold", type=float, default=None, help="Umbral elegido; si se omite solo explora.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
 
    df = pd.read_csv(resolve_path(OUT_IDX))
    x = centered_normalized(np.load(resolve_path(OUT_EMB)))
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
 
    print("== Grupos según el umbral de similitud ==")
    scan_thresholds(sims, df)
    if args.threshold is None:
        return 0
 
    labels = make_groups(sims, args.threshold)
    split = split_by_groups(df, labels, args.seed)
    report_split(df, split, sims)
 
    out = df[["class", "file", "name_pattern"]].copy()
    out["group"], out["split"] = labels, split
    out_path = resolve_path(f"data/processed/m2/groups_t{args.threshold:.2f}.csv")
    out.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\n[OK] Guardado en {out_path}")
    return 0
 
 
if __name__ == "__main__":
    raise SystemExit(main())