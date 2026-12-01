"""Búsqueda aleatoria de hiperparámetros del Módulo 2, con el MISMO presupuesto para cada arquitectura.

Responsabilidad:
    - Prueba 0 = hiperparámetros por defecto (para saber si la búsqueda realmente mejora algo).
      Las demás pruebas se muestrean al azar con una semilla fija (reproducible).
    - Cada prueba entrena con el protocolo final (mismas épocas, parada anticipada, aumentos) y 1 semilla.
    - Se elige SOLO con el Macro-F1 de VALIDACIÓN. La prueba no se usa ni se imprime.
    - Para no elegir por suerte de una sola semilla, las ``--refine`` mejores pruebas se repiten con 2 semillas más
      y gana la de mayor promedio de validación en 3 semillas.
    - Reanudable: guarda el progreso en reports/metrics/m2_hpo_<arquitectura>.json tras cada entrenamiento.
    - Imprime el comando exacto para lanzar después las 30 semillas con la mejor configuración.

Uso (desde la raíz del repo; una arquitectura a la vez):
    python -m src.modulo2_vision.hpo --arch resnet18
    python -m src.modulo2_vision.hpo --arch custom_cnn --override model.stem_stride=2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.utils.config import add_config_override_args, apply_overrides, load_module_config, resolve_path

PRETRAINED = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")
KEEP = ("seed", "val_macro_f1", "val_accuracy", "val_nll", "best_epoch", "train_seconds")


def sample_space(arch: str, rng: np.random.Generator) -> Dict[str, Any]:
    """Una configuración al azar. Las claves son rutas del YAML (``seccion.clave``)."""
    space: Dict[str, Any] = {
        "training.learning_rate": float(f"{10 ** rng.uniform(np.log10(1e-4), np.log10(2e-3)):.2e}"),
        "training.weight_decay": float(f"{10 ** rng.uniform(-5, -2):.2e}"),
        "model.dropout": float(rng.choice([0.1, 0.2, 0.3, 0.4, 0.5])),
        "training.label_smoothing": float(rng.choice([0.0, 0.05, 0.1])),
        "training.batch_size": int(rng.choice([32, 64])),
    }
    if arch in PRETRAINED:
        space["model.freeze_backbone_epochs"] = int(rng.choice([0, 1, 3]))
        space["training.backbone_lr_multiplier"] = float(rng.choice([0.05, 0.1, 0.3]))
    return space


def override_args(overrides: Dict[str, Any]) -> str:
    return " ".join(f"--override {k}={v}" for k, v in overrides.items())


def run_hpo(config: Dict[str, Any], arch: str, n_trials: int, refine: int, runner: Callable, data: Any,
            base_overrides: List[str], out_path: Path, hpo_seed: int = 2026) -> Dict[str, Any]:
    seed = int(config["reproducibility"]["seed"])
    epochs = int(config["training"]["modes"]["single"]["epochs"])
    rng = np.random.default_rng(hpo_seed)
    trials = [{"id": 0, "overrides": {}}] + [{"id": i, "overrides": sample_space(arch, rng)}
                                             for i in range(1, n_trials)]
    state = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if state.get("trials") and [t["overrides"] for t in state["trials"]] != [t["overrides"] for t in trials]:
        raise ValueError(f"{out_path} pertenece a otra búsqueda (otras pruebas/semilla). Bórralo o cambia --hpo-seed.")
    state.setdefault("trials", [dict(t, runs=[]) for t in trials])
    state.update(arch=arch, hpo_seed=hpo_seed, epochs=epochs, base_overrides=base_overrides)

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    def run_one(trial: Dict[str, Any], run_seed: int) -> None:
        if any(r["seed"] == run_seed for r in trial["runs"]):
            return
        cfg = apply_overrides(config, trial["overrides"])
        record, _, _ = runner(cfg, data, run_seed, epochs, verbose=False)
        trial["runs"].append({k: record[k] for k in KEEP})  # solo validación: la prueba no se guarda
        save()
        r = trial["runs"][-1]
        print(f"  prueba {trial['id']} semilla {run_seed}: val F1 {r['val_macro_f1']:.4f} "
              f"(época {r['best_epoch']}, {r['train_seconds']:.0f}s)")

    print(f"Fase 1: {n_trials} pruebas con la semilla {seed}")
    for trial in state["trials"]:
        print(f"Prueba {trial['id']}: {trial['overrides'] or 'hiperparámetros por defecto'}")
        run_one(trial, seed)

    ranked = sorted(state["trials"], key=lambda t: -t["runs"][0]["val_macro_f1"] if t["runs"] else 1.0)
    finalists = ranked[:max(1, refine)]
    print(f"\nFase 2: las {len(finalists)} mejores se repiten con 2 semillas más: {[t['id'] for t in finalists]}")
    for trial in finalists:
        for extra in (seed + 1, seed + 2):
            run_one(trial, extra)

    def mean_f1(t: Dict[str, Any]) -> float:
        return float(np.mean([r["val_macro_f1"] for r in t["runs"]]))

    best = max(finalists, key=mean_f1)
    state["best_trial"] = best["id"]
    state["command"] = ("python run.py train --module m2 --mode eval30 "
                        + " ".join(f"--override {o}" for o in base_overrides) + " " + override_args(best["overrides"]))
    save()

    print("\n== Resultados (solo validación) ==")
    print(f"{'prueba':>6} {'F1 sem.1':>9} {'F1 prom.':>9} {'semillas':>9} {'min/corrida':>11}  configuración")
    for t in ranked:
        runs = t["runs"]
        print(f"{t['id']:>6} {runs[0]['val_macro_f1']:>9.4f} {mean_f1(t):>9.4f} {len(runs):>9d} "
              f"{np.mean([r['train_seconds'] for r in runs]) / 60:>11.1f}  {t['overrides'] or 'por defecto'}")
    print(f"\nGanadora: prueba {best['id']} (promedio de validación {mean_f1(best):.4f} en {len(best['runs'])} semillas)")
    print("\nComando para las 30 semillas:\n  " + state["command"])
    return state


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Búsqueda de hiperparámetros del Módulo 2 (por validación).")
    parser.add_argument("--arch", required=True, choices=["custom_cnn", "resnet18", "mobilenet_v3_small",
                                                          "efficientnet_b0"])
    parser.add_argument("--trials", type=int, default=8, help="Pruebas totales, contando la de valores por defecto.")
    parser.add_argument("--refine", type=int, default=2, help="Cuántas mejores se repiten con 2 semillas más.")
    parser.add_argument("--hpo-seed", type=int, default=2026)
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    from src.modulo2_vision.train import _tag, load_data, run_seed  # import tardío: necesita PyTorch

    base_overrides = [f"model.architecture={args.arch}"] + list(args.override or [])
    config = load_module_config("m2", overrides=base_overrides, seed_override=args.seed)
    data = load_data(config, None, int(config["reproducibility"]["seed"]))
    out = resolve_path(config["paths"]["metrics_file"]).parent / f"m2_hpo_{_tag(config)}.json"
    print(f"Búsqueda para {_tag(config)} | pruebas={args.trials} | refinar={args.refine}")
    run_hpo(config, args.arch, args.trials, args.refine, run_seed, data, base_overrides, out, args.hpo_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
