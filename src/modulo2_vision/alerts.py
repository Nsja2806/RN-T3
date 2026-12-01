"""Política de alertas del Módulo 2: de las probabilidades del modelo a la decisión "alertar / no alertar".

Responsabilidad:
    - "Distracción" = la imagen pertenece a una clase de alerta. Se prueban dos definiciones (config.alerting):
        A: texting y talking (``turning`` NO alerta)      B: texting, talking y turning (``turning`` SÍ alerta).
      La probabilidad de distracción es la suma de las probabilidades de esas clases.
    - Calibración por temperatura, ajustada SOLO con validación (el entrenamiento usa label smoothing, así que
      las probabilidades salen "suavizadas" y no se pueden leer como probabilidades reales sin calibrar).
    - Costos: costo = C_FP·(falsas alarmas) + C_FN·(omisiones), con C_FP = 1 y C_FN = r para r en {1, 3, 5, 10}
      (y el valor de la configuración). Los costos son SUPUESTOS declarados, no datos del problema.
    - Políticas comparadas por razón r:
        argmax      alerta si la clase predicha es de alerta (sin umbral)
        teorico     alerta si P(distracción) ≥ τ* = C_FP / (C_FP + C_FN)   (óptimo si las probabilidades están calibradas)
        validacion  alerta si P(distracción) ≥ τ elegido minimizando el costo en validación
        nunca / siempre   referencias de lo peor y lo trivial
    - Falsas alarmas y omisiones "por cada 1000 imágenes" (de la prueba completa; dependen del balance de clases del dataset).
    - IC95 del costo por imagen con bootstrap de GRUPOS de la prueba (el umbral nunca se ajusta con la prueba).
    - Simulación de persistencia (``consecutive_frames_trigger``): las imágenes son fotos sueltas, no video, así que
      se calcula bajo independencia entre cuadros. Es una COTA OPTIMISTA, no una medición.

Uso (desde la raíz del repo):
    python -m src.modulo2_vision.alerts
    python -m src.modulo2_vision.alerts --tags resnet18 custom_cnn_stem2
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import logsumexp, softmax  # noqa: E402

from src.modulo2_vision.evaluate import BOOT_SEED, N_BOOT, ci, find_tags, group_weights  # noqa: E402
from src.utils.config import add_config_override_args, load_module_config, resolve_path  # noqa: E402

TAUS = np.linspace(0.02, 0.98, 97)  # umbrales candidatos para elegir con validación
PERSIST_K = (1, 3, 5)


# ---------------------------------------------------------------- calibración y conteos
def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """T que minimiza el NLL en validación. Se parte de log(p), que es el logit salvo una constante por fila."""
    lp = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(t: float) -> float:
        z = lp / t
        return float(-(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).mean())

    return float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


def calibrate(probs: np.ndarray, t: float) -> np.ndarray:
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) / t, axis=1)


def counts_by_group(alert: np.ndarray, pos: np.ndarray, inv: np.ndarray, n_groups: int) -> np.ndarray:
    """(G, 4) con [aciertos de alerta TP, falsas alarmas FP, omisiones FN, TN] por grupo."""
    idx = np.where(pos & alert, 0, np.where(~pos & alert, 1, np.where(pos, 2, 3)))
    return np.bincount(inv * 4 + idx, minlength=n_groups * 4).reshape(n_groups, 4)


def summarize(counts: np.ndarray, weights: np.ndarray, c_fp: float, c_fn: float) -> Dict[str, Any]:
    """counts (S,G,4); weights (R,G) con la fila 0 = todos los grupos una vez (estimación puntual)."""
    agg = np.einsum("rg,sgc->rsc", weights, counts.astype(np.float64))
    tp, fp, fn, tn = (agg[..., i] for i in range(4))
    total = tp + fp + fn + tn
    out = {"omision": fn / np.maximum(tp + fn, 1), "falsa_alarma": fp / np.maximum(fp + tn, 1),
           "alertas": (tp + fp) / total, "costo": (c_fp * fp + c_fn * fn) / total,
           "fp_1000": 1000 * fp / total, "fn_1000": 1000 * fn / total}
    out = {k: v.mean(1) for k, v in out.items()}  # promedio sobre semillas -> (R,)
    return {"point": {k: float(v[0]) for k, v in out.items()}, "ci_costo": ci(out["costo"][1:])}


# ---------------------------------------------------------------- núcleo
def compute_tables(models: Dict[str, Dict[str, Any]], inv: np.ndarray, n_groups: int,
                   groupings: Dict[str, List[int]], ratios: List[float], main_ratio: float,
                   weights: np.ndarray) -> Dict[str, pd.DataFrame]:
    """models[tag] = {pv, yv, pt, yt}: listas con una entrada por semilla (probabilidades y etiquetas)."""
    rows, curves, persist = [], [], []
    w_full = np.vstack([np.ones(n_groups), weights])
    for tag, m in models.items():
        temps = [fit_temperature(p, y) for p, y in zip(m["pv"], m["yv"])]
        cal_v = [calibrate(p, t) for p, t in zip(m["pv"], temps)]
        cal_t = [calibrate(p, t) for p, t in zip(m["pt"], temps)]
        print(f"{tag}: temperatura media T = {np.mean(temps):.2f} (T<1: el modelo estaba poco seguro; T>1: demasiado)")
        for gname, cls in groupings.items():
            pos_v = [np.isin(y, cls) for y in m["yv"]]
            pos_t = [np.isin(y, cls) for y in m["yt"]]
            pa_v = [p[:, cls].sum(1) for p in cal_v]
            pa_t = [p[:, cls].sum(1) for p in cal_t]

            def add(policy: str, r: float, alerts: List[np.ndarray], taus: Optional[List[float]]) -> None:
                counts = np.stack([counts_by_group(a, p, inv, n_groups) for a, p in zip(alerts, pos_t)])
                s = summarize(counts, w_full, 1.0, r)
                rows.append({"modelo": tag, "agrupacion": gname, "razon_CFN_CFP": r, "politica": policy,
                             "tau": round(float(np.mean(taus)), 3) if taus is not None else np.nan,
                             "omision_pct": round(100 * s["point"]["omision"], 1),
                             "falsa_alarma_pct": round(100 * s["point"]["falsa_alarma"], 1),
                             "alertas_pct": round(100 * s["point"]["alertas"], 1),
                             "falsas_alarmas_por_1000_img": round(s["point"]["fp_1000"], 1),
                             "omisiones_por_1000_img": round(s["point"]["fn_1000"], 1),
                             "costo_por_imagen": round(s["point"]["costo"], 4),
                             "IC95_costo": f"[{s['ci_costo'][0]:.4f}, {s['ci_costo'][1]:.4f}]"})
                if policy == "teorico" and r == main_ratio:
                    for k in PERSIST_K:
                        persist.append({"modelo": tag, "agrupacion": gname, "K_cuadros": k,
                                        "deteccion_de_distraccion_sostenida_pct": round(100 * (1 - s["point"]["omision"]) ** k, 1),
                                        "falsas_alarmas_pct": round(100 * s["point"]["falsa_alarma"] ** k, 2)})

            argmax = [np.isin(p.argmax(1), cls) for p in m["pt"]]
            for r in ratios:
                add("argmax", r, argmax, None)
                tau_th = 1.0 / (1.0 + r)
                add("teorico", r, [a >= tau_th for a in pa_t], [tau_th] * len(pa_t))
                tau_val = []
                for a_v, p_v in zip(pa_v, pos_v):
                    al = a_v[:, None] >= TAUS[None, :]
                    fp = (al & ~p_v[:, None]).sum(0)
                    fn = (~al & p_v[:, None]).sum(0)
                    tau_val.append(float(TAUS[np.argmin(fp + r * fn)]))
                add("validacion", r, [a >= t for a, t in zip(pa_t, tau_val)], tau_val)
                add("nunca", r, [np.zeros_like(p) for p in pos_t], None)
                add("siempre", r, [np.ones_like(p) for p in pos_t], None)

            # curva omisión vs falsa alarma (probabilidades calibradas, promedio de semillas)
            grid = np.linspace(0, 1, 101)
            om = np.zeros(len(grid))
            fa = np.zeros(len(grid))
            for a_t, p_t in zip(pa_t, pos_t):
                al = a_t[:, None] >= grid[None, :]
                om += (~al & p_t[:, None]).sum(0) / p_t.sum()
                fa += (al & ~p_t[:, None]).sum(0) / (~p_t).sum()
            for g, o, f in zip(grid, om / len(pa_t), fa / len(pa_t)):
                curves.append({"modelo": tag, "agrupacion": gname, "tau": g, "omision": o, "falsa_alarma": f})
    return {"alertas": pd.DataFrame(rows), "persistencia": pd.DataFrame(persist), "curvas": pd.DataFrame(curves)}


# ---------------------------------------------------------------- entrada / salida
def run_alerts(config: Dict[str, Any], tags: Optional[List[str]] = None, n_boot: int = N_BOOT) -> None:
    proc = resolve_path(config["paths"]["processed_dir"])
    metrics_dir = resolve_path(config["paths"]["metrics_file"]).parent
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    preds_dir = metrics_dir / "m2_preds"
    fig_dir.mkdir(parents=True, exist_ok=True)
    groupings = {k: list(v) for k, v in config["alerting"]["alert_groupings"].items()}
    c_fp, c_fn = float(config["alerting"]["cost_false_positive"]), float(config["alerting"]["cost_false_negative"])
    main_ratio = c_fn / c_fp
    ratios = sorted({1.0, 3.0, 5.0, 10.0, main_ratio})

    manifest = pd.read_csv(proc / "manifest.csv")
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    uniq, inv = np.unique(test["group"].to_numpy(), return_inverse=True)
    found = find_tags(preds_dir)
    chosen = tags or [t for t, s in found.items() if len(s) >= 30]  # por defecto, los modelos del protocolo oficial
    if not chosen:
        raise FileNotFoundError(f"No hay predicciones de 30 semillas en {preds_dir}.")
    models: Dict[str, Dict[str, Any]] = {}
    for t in chosen:
        m = {"pv": [], "yv": [], "pt": [], "yt": []}
        for s in found[t]:
            z = np.load(preds_dir / f"{t}_seed{s}.npz")
            if len(z["y_test"]) != len(test) or not np.array_equal(z["y_test"], test["label"].to_numpy()):
                raise ValueError(f"{t} semilla {s}: la prueba no coincide con manifest.csv.")
            m["pv"].append(z["probs_val"]); m["yv"].append(z["y_val"])
            m["pt"].append(z["probs_test"]); m["yt"].append(z["y_test"])
        models[t] = m
    weights = group_weights(len(uniq), n_boot, BOOT_SEED)
    print(f"Modelos: {chosen} | prueba: {len(test)} imágenes, {len(uniq)} grupos | razones C_FN/C_FP: {ratios}")
    print(f"Caso principal declarado: C_FP={c_fp:g}, C_FN={c_fn:g} (SUPUESTO)\n")

    res = compute_tables(models, inv, len(uniq), groupings, ratios, main_ratio, weights)
    tab, per, cur = res["alertas"], res["persistencia"], res["curvas"]
    tab.to_csv(metrics_dir / "m2_alertas.csv", index=False, encoding="utf-8")
    per.to_csv(metrics_dir / "m2_alertas_persistencia.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    main = tab[tab["razon_CFN_CFP"] == main_ratio].drop(columns="razon_CFN_CFP")
    print(f"== Caso principal (C_FN/C_FP = {main_ratio:g}); costo por imagen, menor es mejor ==")
    print(main.to_string(index=False))
    print("\n== Política 'teorico' según la razón de costos (omisión vs falsa alarma) ==")
    print(tab[tab["politica"] == "teorico"].drop(columns=["politica"]).to_string(index=False))
    print("\n== Persistencia (K cuadros seguidos), política 'teorico', caso principal. "
          "COTA OPTIMISTA: supone cuadros independientes ==")
    print(per.to_string(index=False))

    fig, axes = plt.subplots(1, len(groupings), figsize=(5.6 * len(groupings), 4.6), squeeze=False)
    for ax, gname in zip(axes[0], groupings):
        for tag in chosen:
            d = cur[(cur["modelo"] == tag) & (cur["agrupacion"] == gname)]
            ax.plot(100 * d["falsa_alarma"], 100 * d["omision"], label=tag)
            for r in ratios:
                tau = 1 / (1 + r)
                row = d.iloc[(d["tau"] - tau).abs().argmin()]
                ax.scatter(100 * row["falsa_alarma"], 100 * row["omision"], s=28, zorder=3, color="k")
                ax.annotate(f"r={r:g}", (100 * row["falsa_alarma"], 100 * row["omision"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set(xlabel="falsas alarmas (% de imágenes no distraídas)", ylabel="omisiones (% de imágenes distraídas)",
               title=f"{gname}\n(puntos: umbral teórico para cada razón r = C_FN/C_FP)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "alertas_curva.png", dpi=130)
    plt.close(fig)
    print(f"\n[OK] Tablas m2_alertas*.csv en {metrics_dir}; figura alertas_curva.png en {fig_dir}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Política de alertas del Módulo 2 (umbral y costos con validación).")
    parser.add_argument("--tags", nargs="*", default=None, help="Etiquetas (por defecto, las de 30 semillas).")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    run_alerts(load_module_config("m2", overrides=args.override, seed_override=args.seed), args.tags, args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
