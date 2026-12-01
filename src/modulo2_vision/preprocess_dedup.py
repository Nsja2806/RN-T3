"""Preprocesamiento del Módulo 2: grupos por similitud, partición sin fuga y caché de imágenes.

Responsabilidad:
    - Reunir en un solo flujo reproducible lo explorado antes: inventario -> embeddings -> grupos -> partición.
    - Excluir las imágenes dañadas (los 10 archivos llenos de ceros) y registrar cuántas fueron.
    - NO borra casi-duplicados: los agrupa y los mantiene juntos en un mismo conjunto (train, val o test).
      Así ninguna escena queda repartida entre entrenamiento y prueba.
    - Normaliza cada imagen: corrige orientación EXIF, convierte a RGB (quita el canal alfa) y la redimensiona a
      ``data.image_size`` estirándola (sin recorte ni bordes negros, porque ambos delatarían la fuente de la foto).
    - Guarda manifest.csv, images_<split>.npy (uint8), labels_<split>.npy y leakage_report.json en processed_dir.

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.preprocess_dedup
    python -m src.modulo2_vision.preprocess_dedup --force      # recalcula todo aunque ya exista
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.modulo2_vision.group_analysis import make_groups, split_by_groups
from src.modulo2_vision.inspect_dataset import build_inventory
from src.modulo2_vision.similarity_probe import centered_normalized, extract_embeddings
from src.utils.config import add_config_override_args, load_module_config, resolve_path

SPLITS = ("train", "val", "test")


def load_or_build_inventory(root: Path, path: Path, force: bool) -> pd.DataFrame:
    if path.exists() and not force:
        return pd.read_csv(path)
    df = build_inventory(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def load_or_extract_embeddings(valid: pd.DataFrame, root: Path, emb_path: Path, idx_path: Path, force: bool) -> np.ndarray:
    """Reutiliza embeddings guardados solo si corresponden EXACTAMENTE a las mismas imágenes y en el mismo orden."""
    if emb_path.exists() and idx_path.exists() and not force:
        saved = pd.read_csv(idx_path)
        if len(saved) == len(valid) and (saved["file"].to_numpy() == valid["file"].to_numpy()).all() \
                and (saved["class"].to_numpy() == valid["class"].to_numpy()).all():
            return np.load(emb_path).astype(np.float32)
    paths = [root / c / f for c, f in zip(valid["class"], valid["file"])]
    emb = extract_embeddings(paths)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb.astype(np.float16))
    valid[["class", "file", "name_pattern", "img_number"]].to_csv(idx_path, index=False, encoding="utf-8")
    return emb


def load_resized(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)


def run_preprocess_dedup(config: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Genera manifest, caché de imágenes y reporte de fuga en ``paths.processed_dir``."""
    data_cfg, paths_cfg = config["data"], config["paths"]
    grouping = data_cfg["grouping"]
    root = resolve_path(paths_cfg["raw_dir"]) / data_cfg["dataset_dir"]
    out_dir = resolve_path(paths_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (int(data_cfg["image_size"][1]), int(data_cfg["image_size"][0]))  # PIL usa (ancho, alto)
    class_names = list(data_cfg["class_names"])
    label_of = {name: k for k, name in enumerate(class_names)}

    inventory = load_or_build_inventory(root, out_dir / "inventory.csv", force)
    unknown = set(inventory["class"]) - set(class_names)
    if unknown:
        raise ValueError(f"Carpetas de clase que no están en config data.class_names: {sorted(unknown)}")
    n_broken = int((~inventory["ok"]).sum())
    valid = inventory[inventory["ok"]].reset_index(drop=True)

    emb = load_or_extract_embeddings(valid, root, out_dir / "embeddings_resnet18.npy",
                                     out_dir / "embeddings_index.csv", force)
    x = centered_normalized(emb)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)

    threshold = float(grouping["similarity_threshold"])
    groups = make_groups(sims, threshold)
    split = split_by_groups(valid, groups, int(grouping["split_seed"]))

    manifest = valid[["class", "file", "name_pattern", "width", "height", "bytes"]].copy()
    manifest.insert(0, "relpath", valid["class"] + "/" + valid["file"])
    manifest["label"] = manifest["class"].map(label_of)
    manifest["group"], manifest["split"] = groups, split
    manifest.to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8")

    for name in SPLITS:
        rows = manifest[manifest["split"] == name]
        images = np.stack([load_resized(root / r, size) for r in rows["relpath"]])
        np.save(out_dir / f"images_{name}.npy", images)
        np.save(out_dir / f"labels_{name}.npy", rows["label"].to_numpy(dtype=np.int64))
        print(f"  {name}: {images.shape} -> images_{name}.npy")

    test, train = np.flatnonzero(split == "test"), np.flatnonzero(split == "train")
    random_sims = sims  # misma matriz; la comparación con partición aleatoria se hace en similarity_probe
    max_ts = random_sims[np.ix_(test, train)].max(axis=1)
    report = {
        "n_files": int(len(inventory)), "n_excluded_broken": n_broken, "n_images": int(len(valid)),
        "similarity_threshold": threshold, "split_seed": int(grouping["split_seed"]),
        "n_groups": int(groups.max() + 1), "largest_group": int(np.bincount(groups).max()),
        "split_counts": {s: int((split == s).sum()) for s in SPLITS},
        "split_by_source": pd.crosstab(manifest["name_pattern"], manifest["split"]).to_dict(),
        "test_to_train_max_similarity": {"median": float(np.median(max_ts)), "max": float(max_ts.max())},
        "note": "La fuga es 0 a este umbral por construcción; lo informativo es la similitud máxima test-train.",
    }
    (out_dir / "leakage_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocesamiento del Módulo 2 (Seguridad Vial).")
    parser.add_argument("--force", action="store_true", help="Recalcula inventario y embeddings.")
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    config = load_module_config("m2", overrides=args.override, seed_override=args.seed)
    run_preprocess_dedup(config, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
