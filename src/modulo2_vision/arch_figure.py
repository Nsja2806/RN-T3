"""Diagrama de arquitectura de los dos modelos del Módulo 2 (ResNet18 y CNN propia).

Solo dibuja con matplotlib: no lee datos, no entrena y no carga pesos.
Salida: reports/figures/m2/arquitectura_modelos.png

Uso (desde la raíz del repositorio):
    python -m src.modulo2_vision.arch_figure
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("reports/figures/m2/arquitectura_modelos.png")

# Colores: azul = parte con pesos de ImageNet; naranja = parte nueva (se entrena desde cero);
# gris = entrada; verde = capa usada por Grad-CAM.
C_PRE, C_NEW, C_IN, C_CAM = "#cfe3f7", "#fbd9b5", "#e6e6e6", "#cfeccf"
EDGE = "#444444"

BOX_W, BOX_H, GAP = 1.55, 1.6, 0.28


def draw_row(ax, y, boxes, title):
    """Dibuja una fila de cajas conectadas con flechas. boxes = [(texto, color), ...]."""
    ax.text(0.0, y + BOX_H + 0.35, title, fontsize=12, fontweight="bold", ha="left", va="bottom")
    for i, (text, color) in enumerate(boxes):
        x = i * (BOX_W + GAP)
        ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=color, edgecolor=EDGE, linewidth=1.1))
        ax.text(x + BOX_W / 2, y + BOX_H / 2, text, ha="center", va="center", fontsize=8)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + BOX_W, y + BOX_H / 2), (x + BOX_W + GAP, y + BOX_H / 2),
                                         arrowstyle="-|>", mutation_scale=10, color=EDGE, linewidth=1.1))


def main() -> None:
    resnet = [
        ("Entrada\n3×224×224\n(RGB, normalizada)", C_IN),
        ("conv1 7×7, stride 2\nBN + ReLU\n64×112×112", C_PRE),
        ("MaxPool 3×3, s 2\n64×56×56", C_PRE),
        ("layer1\n2 bloques residuales\n64×56×56", C_PRE),
        ("layer2\n2 bloques residuales\n128×28×28", C_PRE),
        ("layer3\n2 bloques residuales\n256×14×14", C_PRE),
        ("layer4\n2 bloques residuales\n512×7×7\n(Grad-CAM)", C_CAM),
        ("Pooling global\n512", C_PRE),
        ("Dropout + Linear\n512 → 5", C_NEW),
    ]
    custom = [
        ("Entrada\n3×224×224\n(RGB, normalizada)", C_IN),
        ("Bloque 1\n2×[Conv 3×3,\nBN, ReLU]\n1.ª conv stride 2\nMaxPool 2×2\n32×56×56", C_NEW),
        ("Bloque 2\n2×[Conv 3×3,\nBN, ReLU]\nMaxPool 2×2\n64×28×28", C_NEW),
        ("Bloque 3\n2×[Conv 3×3,\nBN, ReLU]\nMaxPool 2×2\n128×14×14", C_NEW),
        ("Bloque 4\n2×[Conv 3×3,\nBN, ReLU]\n256×14×14\n(Grad-CAM)\nMaxPool → 256×7×7", C_CAM),
        ("Pooling global\n256", C_NEW),
        ("Dropout + Linear\n256 → 5", C_NEW),
    ]

    fig, ax = plt.subplots(figsize=(17, 6.6))
    draw_row(ax, 3.9, resnet,
             "ResNet18 con ajuste fino (11 179 077 parámetros). Cuerpo: pesos de ImageNet; "
             "congelado las primeras 3 épocas, luego lr del cuerpo = 0.1 × lr de la cabeza")
    draw_row(ax, 0.9, custom, "CNN propia, stem stride 2 (1 174 501 parámetros). Entrenada desde cero")

    # Leyenda
    ley = [(C_IN, "Entrada"), (C_PRE, "Preentrenado en ImageNet"), (C_NEW, "Entrenado desde cero / cabeza nueva"),
           (C_CAM, "Capa usada por Grad-CAM")]
    for i, (c, t) in enumerate(ley):
        x0 = i * 3.6
        ax.add_patch(FancyBboxPatch((x0, -0.35), 0.35, 0.25, boxstyle="round,pad=0.01", facecolor=c, edgecolor=EDGE))
        ax.text(x0 + 0.5, -0.225, t, fontsize=9, va="center")

    ax.text(0.0, -0.85, "5 clases de salida: safe_driving, texting_phone, talking_phone, turning, other_activities. "
            "Se aplica softmax a los 5 logits.", fontsize=9, style="italic")

    ax.set_xlim(-0.2, len(resnet) * (BOX_W + GAP))
    ax.set_ylim(-1.1, 6.2)
    ax.axis("off")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Figura guardada en {OUT}")


if __name__ == "__main__":
    main()
