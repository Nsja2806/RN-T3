"""Inferencia pura del Módulo 2 (la consume Streamlit): imagen de cabina -> clase, probabilidades, alerta y Grad-CAM.

Responsabilidad:
    - Cargar los pesos desde ``models/m2/`` SIN reentrenar y SIN internet (los pesos de ImageNet no hacen falta:
      el checkpoint ya trae todo lo aprendido).
    - Preprocesar la imagen igual que en el entrenamiento: orientación EXIF, RGB y estiramiento a ``data.image_size``
      (sin recorte ni bordes), interpolación bilineal.
    - Calibrar las probabilidades con la temperatura T guardada en ``models/m2/<modelo>_calibration.json``
      (ajustada con la VALIDACIÓN del checkpoint; sin ese archivo se usa T=1 y se avisa).
    - Decidir la alerta: P(distracción) = suma de las probabilidades de las clases de alerta (agrupación A o B)
      ≥ umbral. El umbral por defecto sale de ``config['alerting']['distraction_prob_threshold']``.
    - Grad-CAM de la clase predicha, superpuesto sobre la imagen.

Uso como script (una sola vez, tras terminar eval30, para crear el archivo de calibración):
    python -m src.modulo2_vision.predict --calibrate
    python -m src.modulo2_vision.predict --image ruta/a/foto.jpg        # prueba rápida por consola
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.special import softmax

from src.modulo2_vision.gradcam import explain, load_checkpoint
from src.utils.config import load_module_config, resolve_path

DEFAULT_TAG = "resnet18"          # modelo desplegado: el mejor del protocolo de 30 semillas
DEFAULT_GROUPING = "A_turning_sin_alerta"


def _model_tag(config: Dict[str, Any]) -> str:
    return str(config.get("inference", {}).get("model_tag", DEFAULT_TAG))


def calibration_path(config: Dict[str, Any], tag: str) -> Path:
    return resolve_path(config["paths"]["model_dir"]) / f"{tag}_calibration.json"


def write_calibration(config: Optional[Dict[str, Any]] = None, tag: Optional[str] = None) -> Path:
    """Ajusta T con las probabilidades de VALIDACIÓN de la semilla del checkpoint y la guarda junto a los pesos."""
    from src.modulo2_vision.alerts import fit_temperature  # import tardío: solo se necesita aquí

    config = config or load_module_config("m2")
    tag = tag or _model_tag(config)
    _, _, ckpt = load_checkpoint(config, tag, torch.device("cpu"))
    preds = resolve_path(config["paths"]["metrics_file"]).parent / "m2_preds" / f"{tag}_seed{ckpt['seed']}.npz"
    z = np.load(preds)
    t = fit_temperature(z["probs_val"], z["y_val"])
    out = calibration_path(config, tag)
    out.write_text(json.dumps({"tag": tag, "checkpoint_seed": int(ckpt["seed"]), "temperature": t,
                               "fit_on": "probabilidades de validación del checkpoint"}, indent=2), encoding="utf-8")
    print(f"T = {t:.3f} (semilla {ckpt['seed']}) -> {out}")
    return out


def load_artifacts(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Carga el modelo entrenado de M2 y metadatos desde ``models/m2/``."""
    config = config or load_module_config("m2")
    tag = _model_tag(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch, ckpt = load_checkpoint(config, tag, device)
    cal_file = calibration_path(config, tag)
    if cal_file.exists():
        temperature, warning = float(json.loads(cal_file.read_text(encoding="utf-8"))["temperature"]), None
    else:
        temperature = 1.0
        warning = (f"No existe {cal_file.name}: se usa T=1 (probabilidades sin calibrar). "
                   "Créalo con `python -m src.modulo2_vision.predict --calibrate`.")
    size = config["data"]["image_size"]
    return {"model": model, "arch": arch, "tag": tag, "device": device, "temperature": temperature,
            "calibration_warning": warning, "class_names": list(ckpt["class_names"]),
            "normalization": ckpt["normalization"], "size": (int(size[1]), int(size[0])),  # PIL: (ancho, alto)
            "checkpoint_seed": int(ckpt["seed"]), "val_macro_f1": float(ckpt["val_macro_f1"])}


def to_rgb_array(image: Any, size: tuple) -> np.ndarray:
    """Acepta ruta, archivo subido (Streamlit), PIL o arreglo; devuelve (H, W, 3) uint8 con el preprocesamiento del entrenamiento."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    elif not isinstance(image, Image.Image):
        image = Image.open(image)  # objeto tipo archivo
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.array(image.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)


def overlay_heatmap(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = matplotlib.colormaps["jet"](np.clip(cam, 0, 1))[..., :3] * 255.0
    return np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype(np.uint8)


def predict_driver_state(
    image: Any,
    include_gradcam: bool = True,
    threshold: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    grouping: str = DEFAULT_GROUPING,
) -> Dict[str, Any]:
    """Clasifica el estado del conductor y evalúa si dispara alerta de distracción."""
    config = config or load_module_config("m2")
    art = artifacts or load_artifacts(config)
    alerting = config["alerting"]
    classes = list(alerting["alert_groupings"][grouping])
    thr = float(alerting["distraction_prob_threshold"] if threshold is None else threshold)

    img = to_rgb_array(image, art["size"])
    batch = img[None]
    model, norm, device = art["model"], art["normalization"], art["device"]
    if include_gradcam:
        cams, raw = explain(model, art["arch"], batch, norm["mean"], norm["std"], device)
        cam = cams[0]
    else:
        m = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
        s = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)
        x = (torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255.0) - m) / s
        with torch.no_grad():
            raw = model.eval()(x).softmax(1).cpu().numpy()
        cam = None
    raw = raw[0]
    probs = softmax(np.log(np.clip(raw, 1e-12, 1.0)) / art["temperature"])  # = softmax(logits / T)
    p_distraction = float(probs[classes].sum())
    names = art["class_names"]
    pred = int(probs.argmax())
    return {"class_index": pred, "class_name": names[pred],
            "probabilities": {n: float(p) for n, p in zip(names, probs)},
            "raw_probabilities": {n: float(p) for n, p in zip(names, raw)},
            "p_distraction": p_distraction, "threshold": thr, "alert": bool(p_distraction >= thr),
            "grouping": grouping, "alert_classes": [names[c] for c in classes],
            "temperature": art["temperature"], "input_image": img,
            "gradcam_map": cam, "gradcam_overlay": overlay_heatmap(img, cam) if cam is not None else None}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inferencia y calibración del Módulo 2.")
    parser.add_argument("--calibrate", action="store_true", help="Crea models/m2/<modelo>_calibration.json.")
    parser.add_argument("--image", default=None, help="Clasifica una imagen y muestra el resultado.")
    args = parser.parse_args(argv)
    if args.calibrate:
        write_calibration()
    if args.image:
        out = predict_driver_state(args.image, include_gradcam=False)
        print(f"Clase: {out['class_name']} | P(distracción)={out['p_distraction']:.3f} "
              f"(umbral {out['threshold']:.3f}) -> {'ALERTA' if out['alert'] else 'sin alerta'}")
        for n, p in out["probabilities"].items():
            print(f"  {n:18s} {p:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
