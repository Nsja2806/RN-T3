"""Inventario del dataset crudo del Módulo 2 (conducción distractiva).

Responsabilidad:
    - Recorrer ``data/raw/m2/<dataset>/<clase>/`` y abrir CADA imagen para comprobar que es válida.
    - Registrar por archivo: clase, extensión, tamaño en bytes, ancho, alto, modo de color y si está dañada.
    - Clasificar cada nombre de archivo en un patrón (``timestamp`` o ``img_numerado``), porque el patrón
      es una pista de qué imágenes son originales y cuáles son versiones aumentadas por los autores.
    - Imprimir un resumen y guardar el detalle en un CSV para los pasos siguientes (deduplicación y partición).

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.inspect_dataset
    python -m src.modulo2_vision.inspect_dataset --root "data/raw/m2/Multi-Class Driver Behavior Image Dataset"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from PIL import Image

from src.utils.config import resolve_path

DEFAULT_ROOT = "data/raw/m2/Multi-Class Driver Behavior Image Dataset"
DEFAULT_OUTPUT = "data/processed/m2/inventory.csv"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# 2019-04-2416-05-13.png  -> año-mes-día + hora-min-seg pegados (fotograma con marca de tiempo)
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\d{2}-\d{2}-\d{2}$")
# img_70552.jpg           -> imagen numerada
NUMBERED_RE = re.compile(r"^img_(\d+)$")


def classify_name(stem: str) -> tuple[str, Optional[int]]:
    """Devuelve (patrón, número) para el nombre sin extensión."""
    if TIMESTAMP_RE.match(stem):
        return "timestamp", None
    match = NUMBERED_RE.match(stem)
    if match:
        return "img_numerado", int(match.group(1))
    return "otro", None


def inspect_image(path: Path) -> Dict[str, Any]:
    """Abre una imagen y devuelve sus propiedades; si está dañada, registra el error en lugar de fallar."""
    record: Dict[str, Any] = {"ok": True, "width": None, "height": None, "mode": None, "error": ""}
    try:
        with Image.open(path) as img:
            img.load()  # decodifica todos los píxeles: detecta archivos truncados
            record["width"], record["height"] = img.size
            record["mode"] = img.mode
    except Exception as exc:  # PIL lanza varios tipos de error según el daño
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"[:120]
    return record


def build_inventory(root: Path) -> pd.DataFrame:
    """Recorre las carpetas de clase y construye la tabla con una fila por archivo."""
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No hay carpetas de clase dentro de: {root}")

    rows: List[Dict[str, Any]] = []
    for class_dir in class_dirs:
        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue
            pattern, number = classify_name(path.stem)
            row: Dict[str, Any] = {
                "class": class_dir.name,
                "file": path.name,
                "ext": path.suffix.lower(),
                "bytes": path.stat().st_size,
                "name_pattern": pattern,
                "img_number": number,
                "is_image_ext": path.suffix.lower() in IMAGE_SUFFIXES,
            }
            row.update(inspect_image(path))
            rows.append(row)
    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame) -> None:
    """Imprime las tablas que necesitamos para decidir cómo deduplicar y particionar."""
    pd.set_option("display.width", 140)
    print(f"\nTotal de archivos: {len(df)}")
    print(f"Imágenes válidas : {int(df['ok'].sum())}")
    print(f"Imágenes dañadas : {int((~df['ok']).sum())}")

    print("\n== Archivos por clase y extensión ==")
    print(pd.crosstab(df["class"], df["ext"], margins=True).to_string())

    print("\n== Archivos por clase y patrón de nombre ==")
    print(pd.crosstab(df["class"], df["name_pattern"], margins=True).to_string())

    print("\n== Extensión vs patrón de nombre ==")
    print(pd.crosstab(df["ext"], df["name_pattern"], margins=True).to_string())

    valid = df[df["ok"]].copy()
    if not valid.empty:
        valid["size"] = valid["width"].astype(int).astype(str) + "x" + valid["height"].astype(int).astype(str)
        print("\n== Resoluciones más frecuentes (por patrón de nombre) ==")
        top = valid.groupby(["name_pattern", "size"]).size().sort_values(ascending=False).head(10)
        print(top.to_string())
        print("\n== Modos de color ==")
        print(valid["mode"].value_counts().to_string())
        print("\n== Tamaño en disco (bytes) por patrón de nombre ==")
        print(valid.groupby("name_pattern")["bytes"].describe()[["count", "min", "50%", "max"]].round(0).to_string())

    broken = df[~df["ok"]]
    if not broken.empty:
        print(f"\n== Archivos dañados ({len(broken)}); primeros 20 ==")
        print(broken[["class", "file", "bytes", "error"]].head(20).to_string(index=False))

    numbered = df[df["img_number"].notna()]
    if not numbered.empty:
        print("\n== Numeración de los img_N ==")
        print(f"mínimo={int(numbered['img_number'].min())}  máximo={int(numbered['img_number'].max())}  "
              f"cantidad={len(numbered)}  distintos={numbered['img_number'].nunique()}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inventario del dataset crudo del Módulo 2.")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Carpeta que contiene una subcarpeta por clase.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="CSV de salida con una fila por archivo.")
    args = parser.parse_args(argv)

    root = resolve_path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"No existe la carpeta del dataset: {root}")

    df = build_inventory(root)
    print_summary(df)

    out_path = resolve_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\n[OK] Inventario guardado en {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
