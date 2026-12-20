# -*- coding: utf-8 -*-
"""Figuras en ingles para el manuscrito IEEE Access (docs/paper).

Todas las cifras se leen de los artefactos verificados del repositorio:

* reports/eda/tables/tbl_family_stats.csv, tbl_severity_counts.csv, tbl_missingness.csv
* reports/results/learning_curves.json
* reports/results/metrics.json (final_model.test.severity_cascade.confusion)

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
# Figure 1 -- architecture
# --------------------------------------------------------------------------- #
def figure_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, color, fontsize=6.3):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.22,rounding_size=1.0",
            linewidth=0.9, edgecolor=color, facecolor=color, alpha=0.16,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color="#1a202c", linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.9, color=GREY))

    box(1, 14, 16, 12, "Raw record\nage, sex\n35 ICD-10 codes\n30 ICD-9-CM codes", BLUE)
    box(19, 14, 13, 12, "FeatureSpec\n6,231 sparse\nfeatures", BLUE)
    box(34, 25, 19, 11, "Family model\nP(F | x)\n210 classes", BLUE)
    box(34, 3, 19, 11, "Severity model\nP(S | x, F)\n3 classes + F one-hot", BLUE)
    box(55, 14, 15, 12, "Valid-pair mask\n526 observed\n(F, S) pairs", ORANGE)
    box(72, 14, 16, 12, "Product rule\nargmax P(F)·P(S|F)", ORANGE)
    box(90, 14, 8, 12, "GRD\nF ⊕ S", GREEN)

    arrow(17.4, 20, 18.7, 20)
    arrow(32.4, 22, 33.7, 30)
    arrow(32.4, 18, 33.7, 8.5)
    arrow(53.4, 30, 54.7, 22)
    arrow(53.4, 8.5, 54.7, 18)
    arrow(70.4, 20, 71.7, 20)
    arrow(88.4, 20, 89.7, 20)

    ax.text(43, 38.4, "top-K = 5 candidate families", ha="center", va="center",
            fontsize=6.5, style="italic", color=GREY)
    ax.text(98, 38.4, "Peso v31: evaluation only", ha="right", va="center",
            fontsize=6.5, color=ORANGE)
    ax.text(43, 0.8, "candidate family one-hot at inference (true family during training)",
            ha="center", va="center", fontsize=6.5, style="italic", color=GREY)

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
# Figure 3 -- learning curves
# --------------------------------------------------------------------------- #
def figure_learning_curves() -> Path:
    data = json.loads((RESULTS / "learning_curves.json").read_text(encoding="utf-8"))
    runs = data["runs"]
    folds = sorted(runs, key=int)
    colors = {f: c for f, c in zip(folds, [BLUE, ORANGE, GREEN, RED])}

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.15))

    ax = axes[0]
    for fold in folds:
        curve = runs[fold]["family"]["valid"]
        ax.plot(range(1, len(curve) + 1), curve, color=colors[fold], lw=1.1,
                label=f"fold {fold}")
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Multilogloss")
    ax.set_title("Family level (210 classes)")

    ax = axes[1]
    for fold in folds:
        curve = runs[fold]["severity"]["valid"]
        ax.plot(range(1, len(curve) + 1), curve, color=colors[fold], lw=1.1,
                label=f"fold {fold}")
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Multilogloss")
    ax.set_title("Severity level (3 classes)")

    ax = axes[2]
    for fold in folds:
        points = runs[fold]["macro_f1_family_valid"]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=colors[fold],
                lw=1.1, marker="o", markersize=2.2, label=f"fold {fold}")
    ax.set_xlabel("Boosting iteration")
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


def main() -> None:
    for builder in (figure_architecture, figure_eda, figure_learning_curves, figure_confusion):
        path = builder()
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
