"""Entrenamiento reproducible del Módulo 2 (modos demo, single y eval30).

Responsabilidad:
    - Leer offline las imágenes ya procesadas (``images_*.npy``) y el ``manifest.csv`` de ``paths.processed_dir``.
    - Entrenar ``model.architecture`` con AdamW, cosine annealing, label smoothing, precisión mixta (GPU),
      aumentos solo en entrenamiento (sin volteo horizontal) y parada anticipada por Macro-F1 de VALIDACIÓN.
    - Evaluar en prueba UNA vez, con los mejores pesos de validación.
    - ``demo``: 2 épocas con 128 imágenes, no guarda pesos. ``single``: 1 semilla completa, guarda pesos.
      ``eval30``: 30 semillas con media/std/min/max; se puede reanudar si se interrumpe.
    - Guarda probabilidades de validación y prueba por semilla (para umbrales de alerta y bootstrap por grupo).

Uso:
    python run.py train --module m2 --mode demo
    python run.py train --module m2 --mode single --override model.architecture=resnet18
    python run.py train --module m2 --mode eval30 --override model.architecture=resnet18
    # ablación de fuentes: entrenar solo con img_numerado
    python run.py train --module m2 --mode single --override "data.train_sources=[img_numerado]"
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn

from src.modulo2_vision.models import (
    PRETRAINED_ARCHS, build_model, count_parameters, split_parameters,
)
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.metrics_logger import save_eval30_results, save_single_run_metrics
from src.utils.seed import get_seed_list, set_seed

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- datos
def load_data(config: Dict[str, Any], max_samples: Optional[int], seed: int) -> Dict[str, Any]:
    """Carga imágenes (uint8, NHWC) y etiquetas de cada partición; aplica filtro de fuentes y límite de demo."""
    proc = resolve_path(config["paths"]["processed_dir"])
    if not (proc / "images_train.npy").exists() and (proc / "demo" / "images_train.npy").exists():
        print("AVISO: no están los arreglos completos; se usa el caché mínimo de data/processed/m2/demo/ "
              "(solo sirve para demostrar que el pipeline corre, NO para resultados).")
        proc = proc / "demo"
    manifest = pd.read_csv(proc / "manifest.csv")
    train_sources = config["data"].get("train_sources")
    rng = np.random.default_rng(seed)
    data: Dict[str, Any] = {}
    for name in SPLITS:
        rows = manifest[manifest["split"] == name].reset_index(drop=True)
        images = np.load(proc / f"images_{name}.npy")
        labels = np.load(proc / f"labels_{name}.npy")
        keep = np.ones(len(rows), dtype=bool)
        if name == "train" and train_sources:
            keep = rows["name_pattern"].isin(list(train_sources)).to_numpy()
        idx = np.flatnonzero(keep)
        if max_samples is not None and len(idx) > max_samples:
            idx = np.sort(rng.choice(idx, size=max_samples, replace=False))
        if len(idx) < len(rows):  # solo se copia si hay filtro; así no se duplica la memoria
            images, labels = images[idx], labels[idx]
        data[name] = {
            "x": torch.from_numpy(images), "y": torch.from_numpy(labels.astype(np.int64)),
            "rows": rows.iloc[idx].reset_index(drop=True),
        }
    return data


def to_input(batch_uint8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 NHWC -> float NCHW en [0, 1] dentro de la GPU."""
    return batch_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


def augment(x: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    """Aumentos en GPU, solo entrenamiento: zoom 85-100 %, rotación, traslación y brillo/contraste. SIN volteo."""
    b, dev = x.size(0), x.device
    angle = (torch.rand(b, device=dev) * 2 - 1) * math.radians(float(cfg.get("rotation_degrees", 10)))
    scale = 0.85 + 0.15 * torch.rand(b, device=dev)  # fracción de la imagen que se muestrea (zoom)
    tx, ty = (torch.rand(b, device=dev) * 2 - 1) * 0.05, (torch.rand(b, device=dev) * 2 - 1) * 0.05
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.size()), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    bright = float(cfg.get("color_jitter_brightness", 0.2))
    contrast = float(cfg.get("color_jitter_contrast", 0.2))
    x = x * (1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * bright)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * contrast) + mean
    return x.clamp_(0, 1)


# --------------------------------------------------------------------------- métricas
def compute_metrics(y: np.ndarray, probs: np.ndarray, n_classes: int, risk: List[int]) -> Dict[str, Any]:
    pred = probs.argmax(1)
    recalls = recall_score(y, pred, labels=list(range(n_classes)), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(n_classes)), zero_division=0)),
        "recall_riesgo": float(np.mean([recalls[c] for c in risk])),
        "recalls": [float(r) for r in recalls],
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean()),
        "confusion": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }


@torch.no_grad()
def predict_probs(model: nn.Module, x: torch.Tensor, device: torch.device, mean: torch.Tensor, std: torch.Tensor,
                  use_amp: bool, batch_size: int = 128, channels_last: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = (to_input(x[i:i + batch_size], device) - mean) / std
        if channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        out.append(F.softmax(logits.float(), dim=1).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- entrenamiento de una semilla
def run_seed(config: Dict[str, Any], data: Dict[str, Any], seed: int, epochs: int, verbose: bool = True):
    """Entrena una semilla. Devuelve (registro plano de métricas, mejores pesos, probabilidades)."""
    set_seed(seed, bool(config["reproducibility"].get("deterministic_torch", True)))
    dev_cfg = config["runtime"].get("device", "auto")
    device = torch.device("cuda" if (dev_cfg == "auto" and torch.cuda.is_available()) else
                          ("cpu" if dev_cfg == "auto" else dev_cfg))
    use_amp = bool(config["training"].get("amp", True)) and device.type == "cuda"

    arch = config["model"]["architecture"]
    n_classes = int(config["data"]["num_classes"])
    class_names = list(config["data"]["class_names"])
    risk = list(config["alerting"]["alert_groupings"]["A_turning_sin_alerta"])
    pretrained = arch in PRETRAINED_ARCHS
    weights_dir = config["model"].get("pretrained_local_weights") or (
        Path(resolve_path(config["paths"]["model_dir"])) / "pretrained")
    stem_stride = int(config["model"].get("stem_stride", 1))
    model = build_model(arch, n_classes, float(config["model"]["dropout"]), weights_dir, pretrained, stem_stride)
    data_on_gpu = bool(config["training"].get("data_on_gpu", True)) and device.type == "cuda"
    # channels_last quedó APAGADO por defecto: en la RTX 3050 con modo determinista resultó ~5x más lento
    chlast = bool(config["training"].get("channels_last", False)) and device.type == "cuda"
    model = model.to(device, memory_format=torch.channels_last) if chlast else model.to(device)

    t = config["training"]
    lr, wd, bs = float(t["learning_rate"]), float(t["weight_decay"]), int(t["batch_size"])
    freeze_epochs = int(config["model"].get("freeze_backbone_epochs", 0)) if pretrained else 0
    backbone, head = split_parameters(model, arch) if pretrained else ([], list(model.parameters()))
    groups = ([{"params": backbone, "lr": lr * float(t["backbone_lr_multiplier"])}, {"params": head, "lr": lr}]
              if pretrained else [{"params": head, "lr": lr}])
    optimizer = torch.optim.AdamW(groups, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except AttributeError:  # PyTorch antiguo
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(t.get("label_smoothing", 0.0)))

    norm = config["data"]["normalization"]
    mean = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)

    xtr, ytr = data["train"]["x"], data["train"]["y"]
    xval, xtest = data["val"]["x"], data["test"]["x"]
    if data_on_gpu:
        xtr, ytr, xval, xtest = xtr.to(device), ytr.to(device), xval.to(device), xtest.to(device)
    best = {"f1": -1.0, "epoch": -1, "state": None}
    patience, bad = int(t["early_stopping_patience"]), 0
    start = time.time()
    history = []  # una fila por época: [época, pérdida entr., val NLL, val accuracy, val Macro-F1, cuerpo congelado]

    for epoch in range(epochs):
        frozen = epoch < freeze_epochs
        for p in backbone:
            p.requires_grad_(not frozen)
        model.train()
        if frozen:  # cuerpo congelado: sus capas BatchNorm tampoco deben actualizar estadísticas
            for m in model.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        order = torch.randperm(len(xtr), device=device if data_on_gpu else None)
        losses = []
        t0 = time.time()
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            if len(idx) < 2:  # BatchNorm necesita al menos 2 ejemplos
                continue
            xb = (augment(to_input(xtr[idx], device), config["augmentation"]) - mean) / std
            if chlast:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yb = ytr[idx].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        pv = predict_probs(model, xval, device, mean, std, use_amp, channels_last=chlast)
        mv = compute_metrics(data["val"]["y"].numpy(), pv, n_classes, risk)
        history.append([epoch + 1, float(np.mean(losses)), mv["nll"], mv["accuracy"], mv["macro_f1"], float(frozen)])
        if mv["macro_f1"] > best["f1"]:
            best.update(f1=mv["macro_f1"], epoch=epoch, state={k: v.detach().cpu().clone() for k, v in
                                                               model.state_dict().items()})
            bad = 0
        else:
            bad += 1
        if verbose:
            print(f"  época {epoch + 1:02d}/{epochs} | pérdida entr {np.mean(losses):.3f} | val nll {mv['nll']:.3f} "
                  f"acc {mv['accuracy']:.3f} F1 {mv['macro_f1']:.3f} | mejor F1 {best['f1']:.3f} (ép. {best['epoch'] + 1})"
                  f"{' [cuerpo congelado]' if frozen else ''} | {time.time() - t0:.0f}s")
        if bad >= patience and not frozen:
            if verbose:
                print(f"  parada anticipada: {patience} épocas sin mejorar Macro-F1 de validación")
            break

    model.load_state_dict(best["state"])
    pv = predict_probs(model, xval, device, mean, std, use_amp, channels_last=chlast)
    pt = predict_probs(model, xtest, device, mean, std, use_amp, channels_last=chlast)
    yv, yt = data["val"]["y"].numpy(), data["test"]["y"].numpy()
    mv, mt = compute_metrics(yv, pv, n_classes, risk), compute_metrics(yt, pt, n_classes, risk)

    record: Dict[str, Any] = {
        "seed": seed, "best_epoch": best["epoch"] + 1, "train_seconds": round(time.time() - start, 1),
        "n_params": count_parameters(model), "n_train": int(len(xtr)),
        "val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"], "val_nll": mv["nll"],
        "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"], "test_recall_riesgo": mt["recall_riesgo"],
        "test_nll": mt["nll"],
    }
    for name, r in zip(class_names, mt["recalls"]):
        record[f"test_recall_{name}"] = r
    src = data["test"]["rows"]["name_pattern"].to_numpy() == "img_numerado"
    if src.sum() > 0:
        m_src = compute_metrics(yt[src], pt[src], n_classes, risk)
        record["test_accuracy_img_numerado"], record["test_macro_f1_img_numerado"] = m_src["accuracy"], m_src["macro_f1"]
    extras = {"probs_val": pv, "y_val": yv, "probs_test": pt, "y_test": yt, "confusion_test": np.array(mt["confusion"]), "history": np.array(history, dtype=np.float32)}
    return record, best["state"], extras


# --------------------------------------------------------------------------- modos
def _tag(config: Dict[str, Any]) -> str:
    sources = config["data"].get("train_sources")
    arch = config["model"]["architecture"]
    stride = int(config["model"].get("stem_stride", 1))
    run_tag = config.get("run_tag")  # etiqueta opcional para análisis de sensibilidad: --override run_tag=pat20
    suffix = str(config["training"].get("run_suffix", "") or "")  # p. ej. "_pac10" para un análisis de sensibilidad
    return arch + (f"_stem{stride}" if arch == "custom_cnn" and stride != 1 else "") + (
        ("_solo_" + "+".join(sources)) if sources else "") + suffix + (f"_{run_tag}" if run_tag else "")


def _save_weights(config: Dict[str, Any], state: Dict[str, Any], record: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "arch": config["model"]["architecture"],
                "class_names": config["data"]["class_names"], "image_size": config["data"]["image_size"],
                "normalization": config["data"]["normalization"], "dropout": config["model"]["dropout"],
                "seed": record["seed"], "val_macro_f1": record["val_macro_f1"]}, path)


def _save_preds(config: Dict[str, Any], extras: Dict[str, Any], seed: int) -> None:
    out = resolve_path(config["paths"]["metrics_file"]).parent / "m2_preds"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{_tag(config)}_seed{seed}.npz", **extras)


def run_train(config: Dict[str, Any], mode: str = "demo") -> Dict[str, Any]:
    """Ejecuta el entrenamiento de M2 según el modo solicitado."""
    mode_cfg = config["training"]["modes"][mode]
    epochs, max_samples, n_seeds = int(mode_cfg["epochs"]), mode_cfg["max_samples"], int(mode_cfg["n_seeds"])
    base_seed = int(config["reproducibility"]["seed"])
    tag = _tag(config)
    model_dir = resolve_path(config["paths"]["model_dir"])
    metrics_dir = resolve_path(config["paths"]["metrics_file"]).parent
    print(f"Módulo 2 | modo={mode} | arquitectura={tag} | épocas={epochs} | semillas={n_seeds}")
    data = load_data(config, max_samples, base_seed)
    print("Imágenes:", {s: len(data[s]["y"]) for s in SPLITS})

    if mode in ("demo", "single"):
        record, state, extras = run_seed(config, data, base_seed, epochs)
        print("\nResultado:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in record.items()}, ensure_ascii=False))
        if mode == "single":
            _save_weights(config, state, record, model_dir / f"{tag}_seed{base_seed}.pt")
            _save_preds(config, extras, base_seed)
            save_single_run_metrics(record, metrics_dir / f"m2_{tag}_single.json",
                                    {"module": "m2", "mode": mode, "architecture": tag})
        return record

    # eval30 con reanudación: cada semilla terminada se guarda en un JSON parcial
    seeds = get_seed_list(int(config["reproducibility"]["seed_list_start"]), n_seeds)
    partial = metrics_dir / f"m2_eval30_{tag}_parcial.json"
    # huella de la configuración: evita "reanudar" con resultados de OTRA configuración sin avisar
    fp_path = partial.with_suffix(".cfg.json")
    fingerprint = json.dumps({"training": config["training"], "model": config["model"],
                              "augmentation": config["augmentation"],
                              "train_sources": config["data"].get("train_sources")}, sort_keys=True, default=str)
    if partial.exists():
        if fp_path.exists() and fp_path.read_text(encoding="utf-8") != fingerprint:
            raise ValueError(f"{partial.name} se creó con OTRA configuración. Cambia --override run_tag=... "
                             f"o borra ese archivo (y su .cfg.json) para empezar de cero.")
        if not fp_path.exists():
            print("Aviso: el archivo parcial no tiene huella de configuración; no se puede comprobar que coincida.")
    partial.parent.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(fingerprint, encoding="utf-8")
    records: List[Dict[str, Any]] = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else []
    done = {int(r["seed"]) for r in records}
    best_val = max((r["val_macro_f1"] for r in records), default=-1.0)
    if done:
        print(f"Reanudando: ya hay {len(done)} semillas completas ({sorted(done)[:3]}...)")
    for k, seed in enumerate(seeds, start=1):
        if seed in done:
            continue
        print(f"\n=== Semilla {seed} ({k}/{len(seeds)}) ===")
        record, state, extras = run_seed(config, data, seed, epochs, verbose=False)
        print(f"  val F1 {record['val_macro_f1']:.3f} | test acc {record['test_accuracy']:.3f} "
              f"F1 {record['test_macro_f1']:.3f} | {record['train_seconds']}s, mejor época {record['best_epoch']}")
        records.append(record)
        _save_preds(config, extras, seed)
        if record["val_macro_f1"] > best_val:  # pesos de la mejor semilla según VALIDACIÓN (no según prueba)
            best_val = record["val_macro_f1"]
            _save_weights(config, state, record, model_dir / f"{tag}_best.pt")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    csv_path = resolve_path(config["paths"]["eval30_csv"])
    json_path = resolve_path(config["paths"]["eval30_json"])
    payload = save_eval30_results(records, csv_path.with_name(f"{csv_path.stem}_{tag}.csv"),
                                  json_path.with_name(f"{json_path.stem}_{tag}.json"),
                                  {"module": "m2", "mode": mode, "architecture": tag, "epochs": epochs})
    s = payload["summary"]
    for key in ("test_accuracy", "test_macro_f1", "test_recall_riesgo"):
        print(f"{key}: {s[key]['mean']:.3f} ± {s[key]['std']:.3f}  (min {s[key]['min']:.3f}, max {s[key]['max']:.3f})")
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento del Módulo 2 (Seguridad Vial).")
    parser.add_argument("--mode", choices=["demo", "single", "eval30"], default="demo")
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    config = load_module_config("m2", overrides=args.override, seed_override=args.seed)
    run_train(config=config, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
