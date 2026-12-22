"""Evaluación, tablas y figuras del proyecto «Predicción del GRD» (MSI608).

Todas las figuras se guardan como PNG de fondo blanco a 300 dpi. Las tablas se
devuelven como ``DataFrame`` para que los scripts las escriban en CSV.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (los scripts corren en consola)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_fscore_support

from . import config

DPI = 300
BACKGROUND = "white"
SEVERITY_LABELS = (1, 2, 3)

#: Metadatos del bundle publicado (``models/final/metadata.json``).
METADATA_PATH = config.MODEL_DIR / "final" / "metadata.json"
#: Métricas de la corrida que produjo el bundle publicado.
METRICS_PATH = config.REPORTS_DIR / "results" / "metrics.json"
#: Hardware del entrenamiento del modelo final (constante del proyecto).
TRAINING_HARDWARE = "NVIDIA RTX 5060"

#: Buckets de soporte de familia (nº de ejemplos de entrenamiento).
RARITY_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1-4", 1, 4),
    ("5-19", 5, 19),
    ("20-99", 20, 99),
    (">=100", 100, None),
)


# --------------------------------------------------------------------------- #
# Utilidades de figura
# --------------------------------------------------------------------------- #
def _new_figure(nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] = (10, 6)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=BACKGROUND)
    axes_arr = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
    for ax in axes_arr:
        ax.set_facecolor(BACKGROUND)
    return fig, axes


def _save(fig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=DPI, facecolor=BACKGROUND, bbox_inches="tight")
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# Utilidades de metadatos del bundle publicado
# --------------------------------------------------------------------------- #
def published_metadata(path: str | Path | None = None) -> dict[str, Any]:
    """Metadatos del bundle publicado (``models/final/metadata.json``).

    Si el archivo no existe o no se puede leer, devuelve un diccionario vacío:
    las figuras se degradan a los valores por defecto en vez de fallar.
    """
    target = Path(path) if path is not None else METADATA_PATH
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - archivo corrupto
        return {}


def final_model_info(metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Descripción del modelo final publicado (nombre, tipo, capas y parámetros)."""
    meta = dict(metadata) if metadata is not None else published_metadata()
    model = meta.get("model") or {}
    features_block = meta.get("features") or {}
    return {
        "name": str(model.get("name", "")),
        "kind": str(model.get("kind", "")),
        "description": str(model.get("description", "")),
        "params": dict(model.get("params") or {}),
        "architecture": dict(model.get("architecture") or {}),
        "severities": list(model.get("severities") or SEVERITY_LABELS),
        "top_k": int(model.get("top_k", 5) or 5),
        "n_families": int(model.get("n_families", 0) or 0),
        "n_valid_pairs": int(model.get("n_valid_pairs", 0) or 0),
        "n_features": int(features_block.get("n_features", 0) or 0),
    }


def final_model_name(metadata: Mapping[str, Any] | None = None) -> str:
    """Nombre del modelo final publicado (ADR 0003)."""
    info = final_model_info(metadata)
    if info["name"]:
        return info["name"]
    if METRICS_PATH.exists():
        try:
            doc = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):  # pragma: no cover - archivo corrupto
            return ""
        return str((doc.get("final_model") or {}).get("name", ""))
    return ""


def published_feature_blocks() -> dict[str, int]:
    """Columnas por bloque del ``FeatureSpec`` del bundle publicado.

    Se leen del bundle (``models/final/hierarchical_model.joblib``) para que la
    figura describa las columnas exactas del modelo publicado. Si el bundle no
    está disponible se devuelve un diccionario vacío y la figura omite el
    desglose (nunca falla por esto).
    """
    path = config.MODEL_DIR / "final" / "hierarchical_model.joblib"
    if not path.exists():
        return {}
    try:
        import joblib

        bundle = joblib.load(path)
        names = list(bundle["spec"].feature_names)
    except Exception:  # pragma: no cover - bundle ausente o ilegible
        return {}
    counts = {"numeric": 0, "cie10": 0, "cie9": 0, "principal": 0, "chapters": 0, "otros": 0}
    for name in names:
        if name.startswith("num__"):
            counts["numeric"] += 1
        elif name.startswith(("diag01__", "proced01__")):
            counts["principal"] += 1
        elif name.startswith("diag__"):
            counts["cie10"] += 1
        elif name.startswith("proced__"):
            counts["cie9"] += 1
        elif name.startswith(("cie10_chapter__", "cie9_chapter__", "cie9_category__")):
            counts["chapters"] += 1
        else:
            counts["otros"] += 1
    return counts


def _es_number(value: float, digits: int = 1) -> str:
    """Número con coma decimal (notación del proyecto)."""
    return f"{float(value):.{digits}f}".replace(".", ",")


def _es_int(value: int) -> str:
    """Entero con punto de miles (notación del proyecto)."""
    return f"{int(value):,}".replace(",", ".")


def _training_note() -> str:
    """Línea de pie: hardware y versión de PyTorch del entrenamiento.

    En GPU la reproducibilidad es solo hasta precisión numérica; en CPU es
    exacta (semillas fijas y algoritmos deterministas de torch).
    """
    version = ""
    device = ""
    try:  # pragma: no cover - depende del entorno de ejecución
        import torch

        version = str(torch.__version__)
        if torch.cuda.is_available():
            device = str(torch.cuda.get_device_name(0))
    except Exception:  # pragma: no cover - torch no disponible
        pass
    hardware = device or TRAINING_HARDWARE
    where = f"GPU {hardware}" if device else f"GPU {hardware} (entrenamiento registrado)"
    suffix = f" (PyTorch {version})" if version else ""
    return f"Entrenamiento en {where}{suffix}; en CPU la reproducibilidad es exacta"


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def plot_learning_curves(
    runs: Mapping[str, Mapping[str, Any]],
    path: str | Path,
    title: str = "Curvas de aprendizaje",
    x_label: str = "iteración",
) -> Path:
    """Multilogloss (train/valid) y macro-F1 de familia (valid) por iteración.

    ``runs`` mapea nombre de corrida → ``{"family": {"train": [...], "valid": [...]},
    "severidad": {...}, "macro_f1_family_valid": [[iter, f1], ...]}``.

    ``x_label`` rotula el eje horizontal: ``"iteración"`` para el boosting de
    LightGBM y ``"época"`` para las redes neuronales, donde el eje son las épocas
    de entrenamiento y no las iteraciones del booster.
    """
    fig, axes = _new_figure(1, 3, figsize=(15, 4.5))
    panels = (
        ("family", "multilogloss — familia (210 clases)"),
        ("severity", "multilogloss — severidad (3 clases)"),
    )
    for ax, (level, ylabel) in zip(axes[:2], panels):
        for name, run in runs.items():
            curves = run.get(level) or {}
            for split, style in (("train", "--"), ("valid", "-")):
                values = curves.get(split)
                if not values:
                    continue
                ax.plot(
                    np.arange(1, len(values) + 1),
                    values,
                    style,
                    linewidth=1.6 if split == "valid" else 1.0,
                    alpha=0.9 if split == "valid" else 0.6,
                    label=f"{name} · {split}",
                )
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    for name, run in runs.items():
        points = run.get("macro_f1_family_valid") or []
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.plot(xs, ys, "o-", markersize=3, linewidth=1.4, label=name)
    ax.set_xlabel(x_label)
    ax.set_ylabel("macro-F1 de familia (validación)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_severity(
    confusion: Sequence[Sequence[int]],
    path: str | Path,
    title: str = "Matriz de confusión — severidad",
    labels: Sequence[int] = SEVERITY_LABELS,
) -> Path:
    """Matriz 3×3 de severidad con conteos y porcentaje por fila."""
    matrix = np.asarray(confusion, dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    percent = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    fig, ax = _new_figure(figsize=(5.5, 4.8))
    image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [str(l) for l in labels])
    ax.set_yticks(range(len(labels)), [str(l) for l in labels])
    ax.set_xlabel("severidad predicha")
    ax.set_ylabel("severidad verdadera")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if percent[i, j] > 0.55 else "#1f2933"
            ax.text(j, i, f"{int(matrix[i, j])}\n{percent[i, j]*100:.1f} %", ha="center", va="center", color=color, fontsize=10)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="proporción por fila")
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path: str | Path, split: str = "test") -> Path:
    """Barras por modelo: macro-F1 de familia y exact-match del GRD."""
    metrics_cols = [
        (f"{split}_family_macro_f1", "macro-F1 familia"),
        (f"{split}_combined_exact_accuracy", "exact-match GRD"),
    ]
    available = [(col, label) for col, label in metrics_cols if col in table.columns]
    if not available:
        raise ValueError(f"la tabla no tiene columnas para el split {split!r}")
    fig, ax = _new_figure(figsize=(9, 5))
    x = np.arange(len(table))
    width = 0.8 / len(available)
    for i, (col, label) in enumerate(available):
        values = table[col].to_numpy(dtype=float)
        bars = ax.bar(x + i * width, values, width=width, label=label)
        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width * (len(available) - 1) / 2, table["model"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("valor")
    ax.set_title(f"Comparación de candidatos ({split})")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_family_top(pairs: Sequence[tuple[str, str, int]], path: str | Path, top_n: int = 15) -> Path:
    """Top confusiones de familia (verdadera → predicha)."""
    rows = sorted(pairs, key=lambda item: -item[2])[:top_n]
    fig, ax = _new_figure(figsize=(9, 0.42 * max(len(rows), 1) + 2))
    labels = [f"{true} → {pred}" for true, pred, _ in rows]
    values = [count for _, _, count in rows]
    ax.barh(range(len(rows))[::-1], values, color="#4C78A8")
    ax.set_yticks(range(len(rows))[::-1], labels, fontsize=8)
    ax.set_xlabel("casos")
    ax.set_title(f"Top {len(rows)} confusiones de familia (familia verdadera → predicha)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_error_by_rarity(table: pd.DataFrame, path: str | Path) -> Path:
    """Exact-match y accuracy de familia por bucket de soporte."""
    fig, ax = _new_figure(figsize=(8, 5))
    x = np.arange(len(table))
    width = 0.38
    for i, (col, label) in enumerate((("family_accuracy", "accuracy de familia"), ("exact_accuracy", "exact-match GRD"))):
        values = table[col].to_numpy(dtype=float)
        bars = ax.bar(x + i * width, values, width=width, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width / 2, table["bucket"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("soporte de la familia en entrenamiento (nº de ejemplos)")
    ax.set_ylabel("valor")
    ax.set_title("Error por rareza de la familia")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_ablation(table: pd.DataFrame, path: str | Path) -> Path:
    """Barras de la ablación de bloques de features."""
    fig, ax = _new_figure(figsize=(9, 5))
    x = np.arange(len(table))
    width = 0.27
    series = (
        ("family_macro_f1", "macro-F1 familia"),
        ("severity_cascade_macro_f1", "macro-F1 severidad (cascada)"),
        ("combined_exact_accuracy", "exact-match GRD"),
    )
    for i, (col, label) in enumerate(series):
        if col not in table.columns:
            continue
        values = table[col].to_numpy(dtype=float)
        ax.bar(x + i * width, values, width=width, label=label)
        for xi, value in zip(x + i * width, values):
            ax.text(xi, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + width, table["block"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("valor (validación, fold 4)")
    winner = final_model_name()
    suffix = f" — {winner}" if winner else ""
    ax.set_title(f"Ablación de bloques de features{suffix}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_importance(table: pd.DataFrame, path: str | Path, top_n: int = 20) -> Path:
    """Importancia de las features del modelo publicado — top-N.

    La medida depende del modelo: *gain* nativo de LightGBM para los candidatos
    de árboles y magnitud L1 de la primera capa densa para el MLP (M2), que no
    tiene importancia nativa de LightGBM.
    """
    rows = table.head(top_n).iloc[::-1]
    info = final_model_info()
    is_nn = info["kind"].startswith("nn_")
    name = info["name"]
    if is_nn:
        xlabel = "magnitud L1 (suma de |pesos| de la 1.ª capa)"
        title = f"Top {len(rows)} features por magnitud L1 de la 1.ª capa densa ({name})"
    else:
        xlabel = "gain"
        title = f"Top {len(rows)} features por gain (LightGBM)"
    fig, ax = _new_figure(figsize=(9, 0.36 * len(rows) + 2))
    ax.barh(range(len(rows)), rows["gain"].to_numpy(dtype=float), color="#72B7B2")
    ax.set_yticks(range(len(rows)), rows["feature"].tolist(), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_architecture(
    path: str | Path,
    n_features: int | None = None,
    n_families: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Esquema de la arquitectura del **modelo final publicado**.

    La figura se arma con los metadatos del bundle publicado
    (``models/final/metadata.json``): si el modelo es neuronal (M2, MLP
    jerárquico) dibuja el trunk denso con sus dos cabezas; si es el jerárquico
    de LightGBM (M1) mantiene el esquema encadenado con la máscara de pares.
    """
    info = final_model_info(metadata)
    n_feat = int(n_features or info["n_features"] or 0)
    n_fam = int(n_families or info["n_families"] or 0)
    if info["kind"].startswith("nn_"):
        return _plot_neural_architecture(path, info, n_feat, n_fam)
    return _plot_lgbm_architecture(path, info, n_feat, n_fam)


def _plot_lgbm_architecture(
    path: str | Path,
    info: Mapping[str, Any],
    n_features: int,
    n_families: int,
) -> Path:
    """Esquema del modelo jerárquico encadenado (LightGBM, M1)."""
    features_label = f"{n_features:,}".replace(",", ".") + " columnas" if n_features else "6.720 columnas"
    families_label = f"{n_families} clases" if n_families else "210 clases"
    fig, ax = _new_figure(figsize=(14, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.2, 1.9, 2.0, 1.4, "Entrada cruda\nEdad · Sexo\n35 Diag · 30 Proced", "#E8F1FA"),
        (2.7, 1.9, 2.0, 1.4, f"FeatureSpec\n{features_label}\ndispersas", "#DCE9F7"),
        (5.2, 3.0, 2.3, 1.5, f"Modelo familia\nP(F | x)\n{families_label}", "#BBD6F2"),
        (5.2, 0.7, 2.3, 1.5, "Modelo severidad\nP(S | x, F)\n3 clases + one-hot F", "#BBD6F2"),
        (8.1, 1.9, 2.0, 1.4, "Máscara de\npares válidos\n(F, S)", "#F7E3C4"),
        (10.6, 1.9, 1.7, 1.4, "Producto\nP(F)·P(S|F)\nargmax", "#F7E3C4"),
        (12.7, 1.9, 1.2, 1.4, "GRD\nF ⊕ S", "#CFE8CF"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=color, edgecolor="#44546A", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color="#1f2933")

    arrows = [
        ((2.2, 2.6), (2.7, 2.6)),
        ((4.7, 2.8), (5.2, 3.6)),
        ((4.7, 2.4), (5.2, 1.5)),
        ((7.5, 3.7), (8.1, 2.9)),
        ((7.5, 1.4), (8.1, 2.3)),
        ((10.1, 2.6), (10.6, 2.6)),
        ((12.3, 2.6), (12.7, 2.6)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#44546A", linewidth=1.2))

    ax.text(6.35, 4.75, "top-K = 5 familias", ha="center", va="center", fontsize=9, color="#44546A", style="italic")
    ax.text(6.35, 0.42, "one-hot de la familia candidata", ha="center", va="center", fontsize=9, color="#44546A", style="italic")
    ax.text(11.45, 1.45, "Peso v31: solo evaluación\n(weight MAE / tasa de error)", ha="center", va="center", fontsize=8, color="#7A5C1E")
    name = info.get("name") or "M1"
    ax.text(7.0, 5.02, f"Arquitectura del modelo jerárquico encadenado ({name})", ha="center", va="center", fontsize=12, color="#1f2933")
    fig.tight_layout()
    return _save(fig, path)


def _plot_neural_architecture(
    path: str | Path,
    info: Mapping[str, Any],
    n_features: int,
    n_families: int,
) -> Path:
    """Esquema del modelo neuronal jerárquico (M2, MLP jerárquico en PyTorch)."""
    params = dict(info.get("params") or {})
    arch = dict(info.get("architecture") or {})
    name = info.get("name") or "M2"
    top_k = int(info.get("top_k", 5) or 5)
    n_pairs = int(info.get("n_valid_pairs", 0) or 0)
    n_sev = len(info.get("severities") or SEVERITY_LABELS)
    dropout = _es_number(float(params.get("dropout", 0.2)), 1)
    hidden = list(params.get("hidden_sizes") or arch.get("hidden_sizes") or [256, 128])
    sev_hidden = int(params.get("severity_hidden", 64) or 64)
    n_feat_label = f"{n_features:,}".replace(",", ".") if n_features else "6.231"

    if info.get("kind") == "nn_lstm":
        input_text = "Entrada cruda\n35 Diag · 30 Proced"
        spec_text = "Tokenizador\n65 códigos tokenizados\n(vocabulario solo-train)"
        trunk_text = (
            "Trunk secuencial\n"
            f"{arch.get('architecture', 'Embedding(64) → LSTM(32)')}\n"
            "estado final de la secuencia"
        )
        family_text = f"Cabeza de familia\n{arch.get('family_head', 'Linear(32 → 210)')}\nP(F | x)"
        severity_text = (
            "Cabeza de severidad\n"
            f"{arch.get('severity_head', 'Linear(32 + 210 → 64) → Linear(64 → 3)')}\n"
            "P(S | x, F)"
        )
        input_note = "secuencia de tokens"
    else:
        input_text = "Entrada cruda\nEdad · Sexo\n35 Diag · 30 Proced"
        counts = published_feature_blocks()
        if counts:
            spec_text = (
                f"FeatureSpec\n{n_feat_label} columnas\ndispersas (csr)\n"
                f"{_es_int(counts['cie10'])} CIE-10 · {_es_int(counts['cie9'])} CIE-9\n"
                f"{_es_int(counts['principal'])} principales · {_es_int(counts['chapters'])} capítulos\n"
                f"{_es_int(counts['numeric'])} numéricas (edad, sexo, conteos, flags)"
            )
        else:
            spec_text = f"FeatureSpec\n{n_feat_label} columnas\ndispersas (csr)"
        trunk_text = (
            "Trunk denso\n"
            f"Linear({n_feat_label} → {hidden[0]})\n"
            f"ReLU · Dropout({dropout})\n"
            f"Linear({hidden[0]} → {hidden[1]})\n"
            f"ReLU · Dropout({dropout})"
        )
        family_text = f"Cabeza de familia\nLinear({hidden[1]} → {n_families})\nP(F | x)"
        severity_text = (
            "Cabeza de severidad\n"
            f"Linear({hidden[1]} + {n_families} → {sev_hidden})\n"
            f"ReLU · Dropout({dropout})\n"
            f"Linear({sev_hidden} → {n_sev})\n"
            "P(S | x, F)"
        )
        input_note = "matriz dispersa → tensor disperso de torch"

    fig, ax = _new_figure(figsize=(16.2, 6.2))
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    boxes = [
        (0.2, 2.3, 1.7, 1.3, input_text, "#E8F1FA", 9),
        (2.2, 2.05, 2.6, 1.8, spec_text, "#DCE9F7", 7.5),
        (5.2, 2.05, 2.6, 1.8, trunk_text, "#BBD6F2", 8),
        (8.2, 3.15, 2.2, 1.45, family_text, "#BBD6F2", 9),
        (8.2, 0.95, 2.2, 1.9, severity_text, "#BBD6F2", 8),
        (10.8, 2.3, 1.9, 1.3, f"Máscara de pares\nobservados (F, S)\n{n_pairs} pares válidos", "#F7E3C4", 9),
        (13.0, 2.3, 1.8, 1.3, "Producto\nP(F)·P(S|F)\nargmax", "#F7E3C4", 9),
        (15.05, 2.3, 1.0, 1.3, "GRD\nF ⊕ S", "#CFE8CF", 9),
    ]
    for x, y, w, h, text, color, size in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=color, edgecolor="#44546A", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="#1f2933")

    arrows = [
        ((1.9, 2.95), (2.2, 2.95)),
        ((4.8, 2.95), (5.2, 2.95)),
        ((7.8, 3.40), (8.2, 3.85)),
        ((7.8, 2.50), (8.2, 2.05)),
        ((10.4, 3.70), (10.8, 3.40)),
        ((10.4, 1.60), (10.8, 2.50)),
        ((12.7, 2.95), (13.0, 2.95)),
        ((14.8, 2.95), (15.05, 2.95)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#44546A", linewidth=1.2))

    ax.text(13.9, 3.85, f"top-K = {top_k} familias", ha="center", va="center", fontsize=9, color="#44546A", style="italic")
    ax.text(
        9.3,
        0.58,
        "one-hot de la familia (verdadera en entrenamiento,\ncandidata en inferencia)",
        ha="center",
        va="center",
        fontsize=8,
        color="#44546A",
        style="italic",
    )
    ax.text(6.5, 1.72, input_note, ha="center", va="center", fontsize=8, color="#44546A", style="italic")
    ax.text(13.9, 1.72, "Peso v31: solo evaluación\n(weight MAE / tasa de error)", ha="center", va="center", fontsize=8, color="#7A5C1E")
    ax.text(8.1, 0.12, _training_note(), ha="center", va="center", fontsize=8, color="#44546A")
    ax.text(
        8.1,
        5.95,
        f"Arquitectura del modelo final {name}: MLP jerárquico en PyTorch",
        ha="center",
        va="center",
        fontsize=12,
        color="#1f2933",
    )
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Tablas
# --------------------------------------------------------------------------- #
def _metric(metrics_block: Mapping[str, Any] | None, *path: str) -> float:
    node: Any = metrics_block
    for key in path:
        if node is None:
            return float("nan")
        node = node.get(key) if isinstance(node, Mapping) else None
    return float("nan") if node is None else float(node)


def comparison_table(metrics_doc: Mapping[str, Any], split: str = "test") -> pd.DataFrame:
    """Tabla comparativa de candidatos (una fila por modelo)."""
    rows = []
    for name, entry in metrics_doc["candidates"].items():
        block = entry.get(split)
        if block is None:
            continue
        rows.append(
            {
                "model": name,
                "description": entry.get("description", ""),
                f"{split}_family_accuracy": _metric(block, "family", "accuracy"),
                f"{split}_family_macro_f1": _metric(block, "family", "macro_f1"),
                f"{split}_family_weighted_f1": _metric(block, "family", "weighted_f1"),
                f"{split}_family_top3": _metric(block, "family", "top3"),
                f"{split}_family_top5": _metric(block, "family", "top5"),
                f"{split}_severity_cascade_accuracy": _metric(block, "severity_cascade", "accuracy"),
                f"{split}_severity_cascade_macro_f1": _metric(block, "severity_cascade", "macro_f1"),
                f"{split}_severity_oracle_macro_f1": _metric(block, "severity_oracle", "macro_f1"),
                f"{split}_severity_marginal_macro_f1": _metric(block, "severity_marginal", "macro_f1"),
                f"{split}_combined_exact_accuracy": _metric(block, "combined", "exact_accuracy"),
                f"{split}_combined_macro_f1": _metric(block, "combined", "macro_f1"),
                f"{split}_combined_weighted_f1": _metric(block, "combined", "weighted_f1"),
                f"{split}_combined_top3": _metric(block, "combined", "top3"),
                f"{split}_weight_mae": _metric(block, "weight_mae"),
                f"{split}_weight_error_rate": _metric(block, "weight_error_rate"),
                f"{split}_n": _metric(block, "n"),
            }
        )
    return pd.DataFrame(rows)


def cv_table(metrics_doc: Mapping[str, Any]) -> pd.DataFrame:
    """Tabla de CV: media ± sd por fold y métricas OOF agrupadas (una fila por modelo)."""
    rows = []
    for name, entry in metrics_doc["candidates"].items():
        cv = entry.get("cv")
        if not cv:
            continue
        row: dict[str, Any] = {"model": name, "description": entry.get("description", "")}
        for key, value in cv["mean"].items():
            row[f"cv_{key}_mean"] = value
        for key, value in cv["sd"].items():
            row[f"cv_{key}_sd"] = value
        oof = cv["oof"]
        for level, key in (
            ("family", "accuracy"),
            ("family", "macro_f1"),
            ("severity_cascade", "macro_f1"),
            ("severity_oracle", "macro_f1"),
            ("combined", "exact_accuracy"),
            ("combined", "macro_f1"),
            ("combined", "top3"),
        ):
            row[f"oof_{level}_{key}"] = _metric(oof, level, key)
        row["oof_weight_mae"] = _metric(oof, "weight_mae")
        row["oof_weight_error_rate"] = _metric(oof, "weight_error_rate")
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_table(y_true: Sequence[str], grd_pred: Sequence[str]) -> pd.DataFrame:
    """Métricas por clase GRD (etiquetas = unión de y_true y y_pred)."""
    labels = sorted(set(y_true) | set(grd_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, grd_pred, labels=labels, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "grd_code": labels,
            "family": [code[:5] for code in labels],
            "severity": [int(code[5]) for code in labels],
            "support_true": support.astype(int),
            "support_pred": [int(sum(1 for p in grd_pred if p == label)) for label in labels],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


def _bucket_of(support: int) -> str:
    for name, low, high in RARITY_BUCKETS:
        if support >= low and (high is None or support <= high):
            return name
    return RARITY_BUCKETS[-1][0]


def error_by_rarity_table(
    y_true: Sequence[str],
    grd_pred: Sequence[str],
    family_support: Mapping[str, int],
) -> pd.DataFrame:
    """Error por bucket de soporte de la familia (soporte de entrenamiento)."""
    y_true = np.asarray(y_true, dtype=object)
    grd_pred = np.asarray(grd_pred, dtype=object)
    fam_true = np.array([str(c)[:5] for c in y_true], dtype=object)
    fam_pred = np.array([str(c)[:5] for c in grd_pred], dtype=object)
    buckets = np.array([_bucket_of(int(family_support.get(f, 0))) for f in fam_true], dtype=object)

    rows = []
    for name, _, _ in RARITY_BUCKETS:
        mask = buckets == name
        n = int(mask.sum())
        families = sorted(set(fam_true[mask]))
        rows.append(
            {
                "bucket": name,
                "n_families": len(families),
                "n_rows": n,
                "family_accuracy": float((fam_true[mask] == fam_pred[mask]).mean()) if n else float("nan"),
                "exact_accuracy": float((y_true[mask] == grd_pred[mask]).mean()) if n else float("nan"),
                "share_of_rows": float(n / len(y_true)) if len(y_true) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def top_family_confusions(
    y_true: Sequence[str],
    grd_pred: Sequence[str],
    top_n: int = 15,
) -> list[tuple[str, str, int]]:
    """Pares (familia verdadera, familia predicha, casos) más frecuentes."""
    counts: dict[tuple[str, str], int] = {}
    for true_code, pred_code in zip(y_true, grd_pred):
        true_family, pred_family = str(true_code)[:5], str(pred_code)[:5]
        if true_family != pred_family:
            counts[(true_family, pred_family)] = counts.get((true_family, pred_family), 0) + 1
    pairs = [(true_f, pred_f, count) for (true_f, pred_f), count in counts.items()]
    return sorted(pairs, key=lambda item: (-item[2], item[0], item[1]))[:top_n]


def feature_importance_table(
    model: Any,
    feature_names: Sequence[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Importancia de entrada del modelo publicado (top-N).

    Para los candidatos de LightGBM es la importancia nativa (``gain`` y
    ``split``); para los neuronales, el adaptador de ``grd.nn`` entrega la
    magnitud L1 de la primera capa densa (M2) o la oclusión de token (M3), con
    ``split`` en ceros porque las redes no tienen equivalente de esa métrica.
    """
    estimator = model.family_estimator
    names = list(feature_names)
    booster = estimator.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    table = pd.DataFrame({"feature": names, "gain": gain, "split": split})
    return table.sort_values("gain", ascending=False).head(top_n).reset_index(drop=True)


def ablation_row(block: str, blocks: Iterable[str], metrics_block: Mapping[str, Any], seconds: float) -> dict[str, Any]:
    """Fila de la tabla de ablación con las métricas clave."""
    return {
        "block": block,
        "blocks": "+".join(blocks),
        "family_macro_f1": _metric(metrics_block, "family", "macro_f1"),
        "family_accuracy": _metric(metrics_block, "family", "accuracy"),
        "severity_cascade_macro_f1": _metric(metrics_block, "severity_cascade", "macro_f1"),
        "severity_oracle_macro_f1": _metric(metrics_block, "severity_oracle", "macro_f1"),
        "combined_exact_accuracy": _metric(metrics_block, "combined", "exact_accuracy"),
        "combined_macro_f1": _metric(metrics_block, "combined", "macro_f1"),
        "weight_mae": _metric(metrics_block, "weight_mae"),
        "seconds": float(seconds),
    }
