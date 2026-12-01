"""Análisis exploratorio (EDA) del Módulo 2, enfocado en lo que afecta la validez de la evaluación.

Responsabilidad:
    - Distribución de clases por partición y de fuentes por clase (posible atajo).
    - Estructura de los grupos por similitud: tamaños y cuántos mezclan clases.
    - ¿Cuántas imágenes caen en grupos con etiquetas mezcladas según el umbral de similitud?
      (si a umbral alto casi no hay mezcla, las casi-copias rara vez tienen etiquetas en conflicto).
    - Hojas de muestra: 4 imágenes de entrenamiento por clase y hojas de los grupos mixtos más grandes,
      para comprobar a ojo si un grupo grande es un conductor haciendo varias acciones o ruido de etiquetas.
    - Guarda figuras en ``paths.figures_dir`` y tablas CSV en ``paths.metrics_dir``.

Requiere ``preprocess_dedup`` ejecutado. Uso:
    python -m src.modulo2_vision.eda
"""

from __future__ import annotations

import argparse
import itertools
from collections import Counter
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.modulo2_vision.group_analysis import make_groups  # noqa: E402
from src.modulo2_vision.pairs_gallery import load_thumb  # noqa: E402
from src.modulo2_vision.similarity_probe import centered_normalized  # noqa: E402
from src.utils.config import add_config_override_args, load_module_config, resolve_path  # noqa: E402

THRESHOLDS = (0.70, 0.80, 0.90, 0.95)


def mixed_by_threshold(emb: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    """Para cada umbral: grupos totales, grupos con >1 clase e imágenes que viven en grupos mixtos."""
    x = centered_normalized(emb)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    rows = []
    for t in THRESHOLDS:
        labels = make_groups(sims, t)
        n_cls = pd.Series(classes).groupby(labels).nunique()
        mixed = n_cls[n_cls > 1].index
        rows.append({"umbral": t, "grupos": len(n_cls), "grupos_mixtos": len(mixed),
                     "imagenes_en_grupos_mixtos": int(np.isin(labels, mixed).sum()),
                     "pct_imagenes_en_grupos_mixtos": round(100 * np.isin(labels, mixed).mean(), 1)})
    return pd.DataFrame(rows)


def sample_sheet(manifest: pd.DataFrame, root, class_names, per_class: int, seed: int, title: str, out_path) -> None:
    """Una columna por clase con ``per_class`` imágenes al azar; si la clase no está en el subconjunto, queda vacía."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(per_class, len(class_names), figsize=(3.0 * len(class_names), 2.4 * per_class))
    axes = np.atleast_2d(axes).reshape(per_class, len(class_names))
    for j, name in enumerate(class_names):
        rows = manifest[manifest["class"] == name]
        pick = rows.iloc[rng.permutation(len(rows))[:per_class]]
        for i in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if i < len(pick):
                ax.imshow(load_thumb(root / pick.iloc[i]["relpath"]))
            if i == 0:
                ax.set_title(f"{name}\n({len(rows)} en el subconjunto)", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run_eda(config: Dict[str, Any]) -> None:
    proc = resolve_path(config["paths"]["processed_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    tab_dir = resolve_path(config["paths"]["metrics_file"]).parent
    root = resolve_path(config["paths"]["raw_dir"]) / config["data"]["dataset_dir"]
    class_names = list(config["data"]["class_names"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(proc / "manifest.csv")
    emb = np.load(proc / "embeddings_resnet18.npy").astype(np.float32)

    # 1. clases por partición y fuentes por clase
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pd.crosstab(m["class"], m["split"])[["train", "val", "test"]].reindex(class_names).plot.bar(ax=axes[0])
    axes[0].set_title("Imágenes por clase y partición")
    axes[0].set_xlabel("")
    (pd.crosstab(m["class"], m["name_pattern"], normalize="index") * 100).reindex(class_names).plot.bar(
        stacked=True, ax=axes[1])
    axes[1].set_title("Fuente de la foto dentro de cada clase (%)")
    axes[1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_clases_y_fuentes.png", dpi=130)
    plt.close(fig)

    # 2. estructura de grupos
    g = m.groupby("group").agg(tamano=("file", "size"), n_clases=("class", "nunique"),
                               particion=("split", "first"), fuente=("name_pattern", lambda s: s.mode()[0]))
    g.sort_values("tamano", ascending=False).to_csv(tab_dir / "m2_eda_grupos.csv", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([g.loc[g["n_clases"] == 1, "tamano"], g.loc[g["n_clases"] > 1, "tamano"]], bins=30, log=True,
            stacked=True, label=["una clase", "varias clases"])
    ax.set(title="Tamaño de los grupos (umbral 0.70)", xlabel="imágenes por grupo", ylabel="grupos (escala log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_tamano_grupos.png", dpi=130)
    plt.close(fig)

    # 3. mezcla de etiquetas según umbral
    table = mixed_by_threshold(emb, m["class"].to_numpy())
    table.to_csv(tab_dir / "m2_eda_mezcla_por_umbral.csv", index=False)
    print("\n== Grupos con etiquetas mezcladas según el umbral de similitud ==")
    print(table.to_string(index=False))

    pairs = Counter()
    for _, rows in m.groupby("group"):
        if rows["class"].nunique() > 1:
            pairs.update(itertools.combinations(sorted(rows["class"].unique()), 2))
    pd.DataFrame([(a, b, n) for (a, b), n in pairs.most_common()], columns=["clase_a", "clase_b", "grupos"]).to_csv(
        tab_dir / "m2_eda_pares_mixtos.csv", index=False)

    # 4. hojas de muestra
    sample_sheet(m[m["split"] == "train"], root, class_names, 4, 0, "4 imágenes de entrenamiento por clase",
                 fig_dir / "eda_muestras_por_clase.png")
    big_mixed = g[g["n_clases"] > 1].sort_values("tamano", ascending=False).head(3)
    for gid, row in big_mixed.iterrows():
        sample_sheet(m[m["group"] == gid], root, class_names, 3, 0,
                     f"Grupo {gid}: {int(row['tamano'])} imágenes, {int(row['n_clases'])} clases, fuente {row['fuente']}",
                     fig_dir / f"eda_grupo_mixto_{gid}.png")
    print(f"\n[OK] Figuras en {fig_dir} y tablas en {tab_dir}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="EDA del Módulo 2 (Seguridad Vial).")
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    run_eda(load_module_config("m2", overrides=args.override, seed_override=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
