"""Punto de entrada de ``python run.py preprocess --module m2``.

``run.py`` busca ``run_preprocess(config)`` en ``<modulo>/preprocess.py`` (igual que M1 y M3). En M2 el trabajo real
vive en ``preprocess_dedup.py`` (inventario, casi-duplicados, grupos, partición sin fuga y arreglos ``.npy``);
este archivo solo lo expone con el nombre que espera ``run.py``, para no tocar ese archivo compartido.
"""

from __future__ import annotations

from typing import Any, Dict

from src.modulo2_vision.preprocess_dedup import run_preprocess_dedup


def run_preprocess(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta el preprocesamiento reproducible del M2 (reutiliza lo ya calculado si existe)."""
    return run_preprocess_dedup(config, force=False)
