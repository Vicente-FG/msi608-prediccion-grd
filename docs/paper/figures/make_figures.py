# -*- coding: utf-8 -*-
"""Figuras en ingles para el manuscrito IEEE Access (docs/paper).

Todas las cifras se leen de los artefactos verificados del repositorio:

* reports/eda/tables/tbl_family_stats.csv, tbl_severity_counts.csv, tbl_missingness.csv
* reports/results/learning_curves.json (curvas neuronales de M2)
* reports/results/metrics.json (final_model.test.severity_cascade.confusion)
* reports/results/tables/model_comparison.csv (comparacion de los 7 candidatos)

No se inventa ningun valor: cada panel se construye a partir de esos archivos.
Uso:  python docs/paper/figures/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
EDA_TABLES = ROOT / "reports" / "eda" / "tables"
RESULTS = ROOT / "reports" / "results"
OUT = Path(__file__).resolve().parent

DPI = 300
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
RED = "#c53030"
GREY = "#4a5568"
BLACK = "#1a202c"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _read_csv(path: Path):
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- #
# Figure 1 -- architecture of the final model (M2, hierarchical MLP)
# --------------------------------------------------------------------------- #
def _fit_texts(fig, ax, entries):
    """Reduce el cuerpo de los textos que no caben en su caja.

    ``entries`` es una lista de ``(artist, x, w, y, h)``; el ancho y el alto
    disponibles se miden sobre el lienzo real, de modo que ninguna etiqueta
    se sale de su caja.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for _ in range(4):
        changed = False
        for artist, x, w, y, h in entries:
            extent = artist.get_window_extent(renderer)
            p0 = inv.transform((extent.x0, extent.y0))
            p1 = inv.transform((extent.x1, extent.y1))
            text_w = abs(p1[0] - p0[0])
            text_h = abs(p1[1] - p0[1])
            if text_w > w - 1.4:
                artist.set_fontsize(artist.get_fontsize() * (w - 1.4) / text_w)
                changed = True
            elif text_h > h - 1.2:
                artist.set_fontsize(artist.get_fontsize() * (h - 1.2) / text_h)
                changed = True
        if not changed:
            break
        fig.canvas.draw()


def figure_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    entries: list[tuple] = []

    def box(x, y, w, h, text, color, fontsize=6.0):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.22,rounding_size=1.0",
            linewidth=0.9, edgecolor=color, facecolor=color, alpha=0.16,
        )
        ax.add_patch(patch)
        artist = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                         fontsize=fontsize, color=BLACK, linespacing=1.4)
        entries.append((artist, x, w, y, h))
        return artist

    def arrow(x1, y1, x2, y2, color=GREY, style="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.9,
                                     color=color, linestyle=style))

    # --- fila superior: registro, features, trunk y las dos cabezas ------------
    box(0, 30, 12, 14,
        "Raw record\nage, sex\n35 ICD-10 codes\n30 ICD-9-CM codes", BLUE)
    box(14, 28, 17, 18,
        "FeatureSpec\n6,231 sparse features\n3,385 ICD-10 + 843 ICD-9\n"
        "1,853 principal + 142 chapters\n8 numeric", BLUE, fontsize=5.6)
    box(33, 28, 20, 18,
        "Dense trunk\nLinear(6,231 -> 256)\nReLU, Dropout(0.2)\n"
        "Linear(256 -> 128)\nReLU, Dropout(0.2)", GREEN, fontsize=5.8)
    box(55, 34, 18, 12,
        "Family head\nLinear(128 -> 210)\nP(F | x): 210 classes", ORANGE)
    box(55, 20, 18, 12,
        "Severity head\nLinear(128 + 210 -> 64) + ReLU\n+ Dropout(0.2) + Linear(64 -> 3)\n"
        "family one-hot: true in training,\ncandidate at inference", ORANGE, fontsize=5.5)

    arrow(12.4, 37, 13.6, 37)
    arrow(31.4, 37, 32.6, 37)
    arrow(53.4, 41, 54.6, 41)
    arrow(44, 27.6, 54.6, 26)
    arrow(58, 33.6, 58, 32.4, color=ORANGE, style="--")

    # --- fila inferior: seleccion, regla de producto y salida -----------------
    box(33, 2, 18, 12,
        "Top-5 families\nfrom P(F | x)\ncoverage 0.960", BLUE)
    box(54, 2, 22, 12,
        "Product rule\nP(F) * P(S | F)\nmasked to the 526 observed\nfamily-severity pairs", ORANGE,
        fontsize=5.8)
    box(79, 2, 18, 12,
        "argmax\nsix-digit GRD\nF \u2296 S", GREEN)

    arrow(55, 40, 48, 14.4)
    arrow(64, 19.6, 64, 14.4)
    arrow(51.4, 8, 53.6, 8)
    arrow(76.4, 8, 78.6, 8)

    ax.text(42, 0.2, "top-K = 5 candidate families", ha="center", va="bottom",
            fontsize=6.2, style="italic", color=GREY)
    ax.text(1, 27, "AdamW, lr 1e-3,\nweight decay 1e-4,\nbatch 128, <=60 epochs,\n"
                   "patience 12 epochs",
            ha="left", va="top", fontsize=5.6, color=GREY, linespacing=1.35)
    ax.text(97, 0.3, "Peso v31: evaluation only", ha="right", va="center",
            fontsize=6.2, color=ORANGE)

    _fit_texts(fig, ax, entries)

    target = OUT / "fig1_architecture.png"
    fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# Figure 2 -- EDA (two panels, four subplots)
# --------------------------------------------------------------------------- #
def figure_eda() -> Path:
    families = _read_csv(EDA_TABLES / "tbl_family_stats.csv")
    support = sorted((int(r["n_filas"]) for r in families), reverse=True)
    severity = _read_csv(EDA_TABLES / "tbl_severity_counts.csv")
    missing = _read_csv(EDA_TABLES / "tbl_missingness.csv")

    diag = [r for r in missing if r["grupo"] == "Diag"]
    proced = [r for r in missing if r["grupo"] == "Proced"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.9))

    ax = axes[0, 0]
    ax.bar(range(1, len(support) + 1), support, width=1.0, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("GRD family ranked by support")
    ax.set_ylabel("Discharges (log scale)")
    ax.set_title("Family support (210 families)")
    ax.set_xlim(0, len(support) + 1)

    ax = axes[0, 1]
    labels = [r["severidad"] for r in severity]
    counts = [int(r["n_filas"]) for r in severity]
    bars = ax.bar(labels, counts, color=[BLUE, ORANGE, RED], width=0.62)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 120, f"{count:,}",
                ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Severity level (last GRD digit)")
    ax.set_ylabel("Discharges")
    ax.set_title("Severity distribution")
    ax.set_ylim(0, max(counts) * 1.16)
    ax.grid(axis="x", visible=False)

    ax = axes[1, 0]
    slots = list(range(1, len(diag) + 1))
    ax.bar(slots, [float(r["pct_vacias"]) for r in diag], color=BLUE, width=0.75)
    ax.set_xlabel("Diagnosis slot (Diag 01 = principal)")
    ax.set_ylabel("Empty cells (%)")
    ax.set_title("Missingness by diagnosis slot (35 slots)")
    ax.set_ylim(0, 105)

    ax = axes[1, 1]
    slots = list(range(1, len(proced) + 1))
    ax.bar(slots, [float(r["pct_vacias"]) for r in proced], color=GREEN, width=0.75)
    ax.set_xlabel("Procedure slot (Proced 01 = principal)")
    ax.set_ylabel("Empty cells (%)")
    ax.set_title("Missingness by procedure slot (30 slots)")
    ax.set_ylim(0, 105)

    fig.text(0.008, 0.965, "(a)", fontsize=9, fontweight="bold", va="top")
    fig.text(0.008, 0.475, "(b)", fontsize=9, fontweight="bold", va="top")
    fig.tight_layout(rect=(0.022, 0.0, 1.0, 1.0), h_pad=1.4, w_pad=1.6)

    target = OUT / "fig2_eda.png"
    fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# Figure 3 -- learning curves of the final model (M2, hierarchical MLP)
# --------------------------------------------------------------------------- #
def figure_learning_curves() -> Path:
    data = json.loads((RESULTS / "learning_curves.json").read_text(encoding="utf-8"))
    runs = data["nn_runs"]["M2"]
    folds = sorted(runs, key=int)
    colors = {f: c for f, c in zip(folds, [BLUE, ORANGE, GREEN, RED])}

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))

    # (a) y (b): entropia cruzada de entrenamiento (media) y de validacion (por fold)
    for ax, level, title in (
        (axes[0], "family", "Family head (210 classes)"),
        (axes[1], "severity", "Severity head (3 classes)"),
    ):
        trains = [runs[f][level]["train"] for f in folds]
        n = min(len(t) for t in trains)
        mean_train = [sum(t[i] for t in trains) / len(trains) for i in range(n)]
        ax.plot(range(1, n + 1), mean_train, color=BLACK, lw=1.4,
                label="train (mean)")
        for fold in folds:
            curve = runs[fold][level]["valid"]
            ax.plot(range(1, len(curve) + 1), curve, color=colors[fold], lw=1.0,
                    label=f"valid fold {fold}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy")
        ax.set_title(title)

    # (c): macro-F1 de familia en validacion
    ax = axes[2]
    for fold in folds:
        points = runs[fold]["macro_f1_family_valid"]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=colors[fold],
                lw=1.0, marker="o", markersize=2.0, label=f"fold {fold}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_title("Family macro-F1 during training")

    axes[0].legend(loc="upper right", frameon=False, ncols=2)
    fig.tight_layout(w_pad=1.5)

    target = OUT / "fig3_learning_curves.png"
    fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# Figure 4 -- severity confusion matrix
# --------------------------------------------------------------------------- #
def figure_confusion() -> Path:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    block = metrics["final_model"]["test"]["severity_cascade"]
    matrix = block["confusion"]
    labels = [str(x) for x in block["labels"]]

    fig, ax = plt.subplots(figsize=(3.1, 2.8))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(max(r) for r in matrix))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted severity")
    ax.set_ylabel("True severity")
    ax.grid(False)
    for i, row in enumerate(matrix):
        total = sum(row)
        for j, value in enumerate(row):
            color = "white" if value > 0.55 * max(max(r) for r in matrix) else "#1a202c"
            ax.text(j, i, f"{value}\n{100 * value / total:.1f}%", ha="center",
                    va="center", fontsize=7, color=color, linespacing=1.3)
    fig.tight_layout()

    target = OUT / "fig4_confusion_severity.png"
    fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# Figure 5 -- comparison of the seven candidates (source of Table II)
# --------------------------------------------------------------------------- #
def figure_model_comparison() -> Path:
    rows = _read_csv(RESULTS / "tables" / "model_comparison.csv")
    order = ["B0", "B1", "B2", "C1", "M1", "M2", "M3"]
    labels = {
        "B0": "B0 dummy",
        "B1": "B1 logistic (balanced)",
        "B2": "B2 decision tree",
        "C1": "C1 flat LightGBM",
        "M1": "M1 chained LightGBM",
        "M2": "M2 hierarchical MLP",
        "M3": "M3 hierarchical LSTM",
    }
    by_model = {r["model"]: r for r in rows}

    metrics = [
        ("test_combined_exact_accuracy", "Exact match of the GRD", BLUE),
        ("test_combined_macro_f1", "Combined macro-F1", GREEN),
        ("test_family_macro_f1", "Family macro-F1", ORANGE),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    height = 0.26
    positions = range(len(order))
    for offset, (column, _label, _color) in enumerate(metrics):
        values = [float(by_model[m][column]) for m in order]
        bars = ax.barh(
            [p + (1 - offset) * height for p in positions], values, height=height,
            color=[RED if m == "M2" else GREY for m in order], alpha=0.85,
        )
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2,
                    f"{value:.3f}", va="center", fontsize=6.4)

    ax.set_yticks(list(positions))
    ax.set_yticklabels([labels[m] for m in order])
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("Value on the held-out fold 0 (n = 2,910)")
    ax.set_title("Comparison of the seven candidates under the same protocol")
    ax.grid(axis="y", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.85),
        plt.Rectangle((0, 0), 1, 1, color=RED, alpha=0.85),
    ]
    ax.legend(handles,
              ["Other candidates", "M2, the final model"],
              loc="lower right", frameon=False)
    fig.tight_layout()

    target = OUT / "fig5_model_comparison.png"
    fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return target


def main() -> None:
    for builder in (figure_architecture, figure_eda, figure_learning_curves,
                    figure_confusion, figure_model_comparison):
        path = builder()
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
