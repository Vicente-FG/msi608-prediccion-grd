"""Métricas y regla de decisión combinada del proyecto «Predicción del GRD».

La predicción del GRD se descompone en dos niveles:

* nivel 1 — familia (5 primeros dígitos del código GRD, 210 clases);
* nivel 2 — severidad (último dígito, 1/2/3), condicionada a la familia.

``predict_combined`` aplica la regla de producto sobre las TOP-K familias de
``P1`` (coste acotado): para cada fila y cada familia candidata evalúa
``P2(s | x, f)``, anula las severidades sin par válido observado, puntúa
``P1(f)·P2(s|f)`` y se queda con el argmax. Con K=5 se cubre la cola de
probabilidad de la familia; el argmax conjunto queda restringido a esas K
familias por costo de inferencia.

``score`` resume todas las métricas que consumen el paper y la presentación.
Todas las salidas son JSON-serializables.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

SEVERITY_LABELS: tuple[int, ...] = (1, 2, 3)
DEFAULT_TOP_K = 5

#: Épsilon de desempate: menor que cualquier probabilidad representable, pero
#: suficiente para que un par válido con producto 0 gane a un par inválido.
_TIE_EPS = 1e-300

#: ``P2_fn(top_family_idx) -> P2`` con ``top_family_idx`` de forma ``(n, k)``
#: (índices de columna de ``P1``) y ``P2`` de forma ``(n, k, n_severities)``.
P2Function = Callable[[np.ndarray], np.ndarray]


def family_of(grd_codes: Sequence[str] | np.ndarray) -> np.ndarray:
    """Familia (5 primeros dígitos) de cada código GRD de 6 dígitos."""
    return np.array([str(code)[:5] for code in grd_codes], dtype=object)


def severity_of(grd_codes: Sequence[str] | np.ndarray) -> np.ndarray:
    """Severidad (último dígito, int) de cada código GRD de 6 dígitos."""
    severities = []
    for code in grd_codes:
        text = str(code)
        if len(text) != 6 or not text.isdigit():
            raise ValueError(f"código GRD inválido (se esperaban 6 dígitos): {code!r}")
        severities.append(int(text[5]))
    return np.array(severities, dtype=int)


def valid_pair_mask(
    families: Sequence[str],
    severities: Sequence[int],
    valid_pairs: Iterable[tuple[str, int]],
) -> np.ndarray:
    """Máscara booleana ``(n_families, n_severities)`` de pares observados."""
    pairs = {(str(f), int(s)) for f, s in valid_pairs}
    return np.array(
        [[(str(f), int(s)) in pairs for s in severities] for f in families], dtype=bool
    )


def rank_combined(
    P1: np.ndarray,
    families: Sequence[str],
    severities: Sequence[int],
    P2_fn: P2Function,
    valid_pairs: Iterable[tuple[str, int]],
    top_k: int = DEFAULT_TOP_K,
    top_n: int = 3,
) -> dict[str, np.ndarray]:
    """Puntúa los pares (familia, severidad) y devuelve el ranking por fila.

    Devuelve un diccionario con ``grd_top`` ``(n, top_n)``, ``score_top``
    ``(n, top_n)``, ``top_family_idx`` ``(n, k)``, ``scores`` ``(n, k, S)``
    (producto con la máscara de pares válidos aplicada), ``product``
    ``(n, k, S)`` (producto sin máscara) y ``P2`` ``(n, k, S)``.
    """
    P1 = np.asarray(P1, dtype=float)
    n, n_families = P1.shape
    if len(families) != n_families:
        raise ValueError(f"P1 tiene {n_families} columnas pero hay {len(families)} familias")
    k = int(min(top_k, n_families))
    if k < 1:
        raise ValueError("top_k debe ser >= 1")
    severities_arr = np.asarray(list(severities), dtype=int)
    n_sev = len(severities_arr)

    top_family_idx = np.argsort(-P1, axis=1, kind="stable")[:, :k]
    P2 = np.asarray(P2_fn(top_family_idx), dtype=float)
    if P2.shape != (n, k, n_sev):
        raise ValueError(f"P2_fn devolvió {P2.shape}, se esperaba {(n, k, n_sev)}")

    prior = np.take_along_axis(P1, top_family_idx, axis=1)  # (n, k)
    product = prior[:, :, None] * P2  # (n, k, S)
    mask = valid_pair_mask(families, severities, valid_pairs)[top_family_idx]  # (n, k, S)
    scores = np.where(mask, product, 0.0)  # los pares inválidos valen 0 (plan)

    # Clave de ordenación: un par válido con probabilidad 0 sigue por encima de
    # cualquier par inválido; entre válidos manda el producto.
    key = np.where(mask, product + _TIE_EPS, 0.0)

    # Degenerado (ningún par válido en el top-k): se ignora la máscara para no
    # devolver una predicción vacía. No ocurre con datos observados.
    degenerate = ~mask.any(axis=(1, 2))
    if degenerate.any():
        key[degenerate] = product[degenerate]

    flat_key = key.reshape(n, k * n_sev)
    flat_scores = scores.reshape(n, k * n_sev)
    order = np.argsort(-flat_key, axis=1, kind="stable")[:, : max(1, int(top_n))]
    score_top = np.take_along_axis(flat_scores, order, axis=1)
    fam_pos = order // n_sev
    sev_pos = order % n_sev
    fam_codes = np.asarray([str(f) for f in families], dtype=object)[top_family_idx]
    rows = np.arange(n)[:, None]
    families_top = fam_codes[rows, fam_pos]
    severities_top = severities_arr[sev_pos]
    grd_top = np.array(
        [[f"{f}{s}" for f, s in zip(row_f, row_s)] for row_f, row_s in zip(families_top, severities_top)],
        dtype=object,
    )
    return {
        "grd_top": grd_top,
        "score_top": score_top,
        "top_family_idx": top_family_idx,
        "scores": scores,
        "product": product,
        "P2": P2,
        "severities_top": severities_top,
        "families_top": families_top,
    }


def predict_combined(
    P1: np.ndarray,
    families: Sequence[str],
    severities: Sequence[int],
    P2_fn: P2Function,
    valid_pairs: Iterable[tuple[str, int]],
    top_k: int = DEFAULT_TOP_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predicción GRD por regla de producto sobre las top-K familias de ``P1``.

    Returns
    -------
    ``(grd_pred, family_pred, severity_pred, sev_marginal)`` donde
    ``grd_pred`` es un código de 6 dígitos (con cero inicial), ``family_pred``
    los 5 primeros dígitos, ``severity_pred`` el último dígito como ``int`` y
    ``sev_marginal = argmax_s Σ_{f∈top-K} P1(f)·P2(s|f)``.
    """
    ranked = rank_combined(P1, families, severities, P2_fn, valid_pairs, top_k=top_k, top_n=1)
    grd_pred = ranked["grd_top"][:, 0]
    family_pred = np.array([str(code)[:5] for code in grd_pred], dtype=object)
    severity_pred = severity_of(grd_pred)
    marginal = ranked["product"].sum(axis=1)  # (n, S)
    sev_marginal = np.asarray(list(severities), dtype=int)[np.argmax(marginal, axis=1)]
    return grd_pred, family_pred, severity_pred, sev_marginal


def _topk_hit(y_true: np.ndarray, top: np.ndarray | None) -> float | None:
    """Fracción de filas cuyo valor verdadero está en las ``top`` predicciones."""
    if top is None:
        return None
    top = np.asarray(top, dtype=object)
    if top.ndim == 1:
        top = top[:, None]
    hits = (top == np.asarray(y_true, dtype=object)[:, None]).any(axis=1)
    return float(hits.mean()) if len(hits) else float("nan")


def _severity_block(y_true: np.ndarray, y_pred: np.ndarray | None, detailed: bool) -> dict[str, Any] | None:
    if y_pred is None:
        return None
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    block: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(SEVERITY_LABELS), average="macro", zero_division=0)
        ),
        "labels": list(SEVERITY_LABELS),
    }
    if detailed:
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(SEVERITY_LABELS), average=None, zero_division=0
        )
        block["per_class"] = {
            str(label): {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for label, p, r, f, s in zip(SEVERITY_LABELS, precision, recall, f1, support)
        }
        block["confusion"] = confusion_matrix(y_true, y_pred, labels=list(SEVERITY_LABELS)).tolist()
    return block


def score(
    y_true: Sequence[str] | np.ndarray,
    grd_pred: Sequence[str] | np.ndarray,
    *,
    family_true: Sequence[str] | np.ndarray | None = None,
    family_pred: Sequence[str] | np.ndarray | None = None,
    family_top3: np.ndarray | None = None,
    family_top5: np.ndarray | None = None,
    severity_true: Sequence[int] | np.ndarray | None = None,
    severity_pred: Sequence[int] | np.ndarray | None = None,
    severity_cascade: Sequence[int] | np.ndarray | None = None,
    severity_oracle: Sequence[int] | np.ndarray | None = None,
    severity_marginal: Sequence[int] | np.ndarray | None = None,
    grd_top3: np.ndarray | None = None,
    weight_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Calcula todas las métricas del proyecto a partir de las predicciones.

    ``y_true`` y ``grd_pred`` son códigos GRD de 6 dígitos (con cero inicial).
    Los niveles no entregados se derivan del GRD predicho. Las métricas macro
    usan como etiquetas la unión de ``y_true`` y ``y_pred`` (clases presentes),
    salvo las de severidad, que usan siempre las tres clases 1/2/3.
    """
    y_true = np.array([str(code) for code in y_true], dtype=object)
    grd_pred = np.array([str(code) for code in grd_pred], dtype=object)
    if len(y_true) != len(grd_pred):
        raise ValueError(f"y_true ({len(y_true)}) y grd_pred ({len(grd_pred)}) tienen distinto largo")

    family_true = family_of(y_true) if family_true is None else np.array([str(f) for f in family_true], dtype=object)
    family_pred = family_of(grd_pred) if family_pred is None else np.array([str(f) for f in family_pred], dtype=object)
    severity_true = severity_of(y_true) if severity_true is None else np.asarray(severity_true, dtype=int)
    severity_pred = severity_of(grd_pred) if severity_pred is None else np.asarray(severity_pred, dtype=int)
    if severity_cascade is None:
        severity_cascade = severity_pred
    if severity_marginal is None:
        severity_marginal = severity_pred

    family_labels = sorted(set(family_true) | set(family_pred))
    combined_labels = sorted(set(y_true) | set(grd_pred))

    result: dict[str, Any] = {
        "n": int(len(y_true)),
        "family": {
            "accuracy": float(accuracy_score(family_true, family_pred)),
            "macro_f1": float(f1_score(family_true, family_pred, labels=family_labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(family_true, family_pred, labels=family_labels, average="weighted", zero_division=0)),
            "top3": _topk_hit(family_true, family_top3),
            "top5": _topk_hit(family_true, family_top5),
            "n_classes": int(len(family_labels)),
        },
        "severity_cascade": _severity_block(severity_true, severity_cascade, detailed=True),
        "severity_oracle": _severity_block(severity_true, severity_oracle, detailed=False),
        "severity_marginal": _severity_block(severity_true, severity_marginal, detailed=False),
        "combined": {
            "exact_accuracy": float(accuracy_score(y_true, grd_pred)),
            "macro_f1": float(f1_score(y_true, grd_pred, labels=combined_labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, grd_pred, labels=combined_labels, average="weighted", zero_division=0)),
            "top3": _topk_hit(y_true, grd_top3),
            "n_classes": int(len(combined_labels)),
        },
    }

    if weight_map is not None:
        missing = sorted((set(y_true) | set(grd_pred)) - set(weight_map))
        if missing:
            raise KeyError(f"códigos GRD sin peso v3.1: {missing[:5]}")
        w_true = np.array([float(weight_map[code]) for code in y_true])
        w_pred = np.array([float(weight_map[code]) for code in grd_pred])
        error = (y_true != grd_pred).astype(float)
        total = float(w_true.sum())
        result["weight_mae"] = float(np.abs(w_true - w_pred).mean())
        result["weight_error_rate"] = float((w_true * error).sum() / total) if total > 0 else float("nan")
    else:
        result["weight_mae"] = None
        result["weight_error_rate"] = None
    return result
