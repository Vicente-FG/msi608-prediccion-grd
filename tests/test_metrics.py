"""Pruebas de ``grd.metrics``: regla de producto, máscara de pares válidos y métricas."""

from __future__ import annotations

import numpy as np
import pytest

from grd import metrics

FAMILIES = ["04101", "04102", "14610"]
SEVERITIES = [1, 2, 3]
VALID_PAIRS = {
    ("04101", 1),
    ("04101", 2),
    ("04102", 3),
    ("14610", 1),
    ("14610", 2),
    ("14610", 3),
}


def _one_hot_p2(severity_index):
    """P2 determinista: siempre la misma severidad, para cualquier familia."""

    def p2(top_family_idx):
        out = np.zeros(top_family_idx.shape + (len(SEVERITIES),))
        out[..., severity_index] = 1.0
        return out

    return p2


def _table_p2(table):
    """P2 por familia: ``table[family_idx]`` es la fila de probabilidades."""

    def p2(top_family_idx):
        return np.asarray(table, dtype=float)[top_family_idx]

    return p2


# --------------------------------------------------------------------------- #
# Regla de decisión
# --------------------------------------------------------------------------- #
def test_product_rule_and_leading_zero():
    P1 = np.array([[0.6, 0.3, 0.1]])
    table = [
        [0.2, 0.7, 0.1],  # 04101: (04101, 3) no es un par válido
        [0.5, 0.3, 0.2],  # 04102: solo severidad 3
        [0.9, 0.05, 0.05],
    ]
    grd_pred, family_pred, severity_pred, sev_marginal = metrics.predict_combined(
        P1, FAMILIES, SEVERITIES, _table_p2(table), VALID_PAIRS
    )
    # 0.6*0.7 = 0.42 es el máximo entre los pares válidos (04101, 2).
    assert grd_pred.tolist() == ["041012"]
    assert grd_pred[0] == "041012" and len(grd_pred[0]) == 6
    assert family_pred.tolist() == ["04101"]
    assert severity_pred.tolist() == [2]
    # Marginal sin máscara: s=1 -> 0.21, s=2 -> 0.435, s=3 -> 0.065
    assert sev_marginal.tolist() == [2]


def test_mask_forces_valid_severity():
    # La familia 04102 solo tiene severidad 3 observada, aunque P2 prefiera la 1.
    P1 = np.array([[0.0, 1.0, 0.0]])
    grd_pred, _, severity_pred, sev_marginal = metrics.predict_combined(
        P1, FAMILIES, SEVERITIES, _one_hot_p2(0), VALID_PAIRS
    )
    assert grd_pred.tolist() == ["041023"]
    assert severity_pred.tolist() == [3]
    assert sev_marginal.tolist() == [1]  # la marginal se calcula sin máscara


def test_top_k_and_degenerate_fallback():
    families = [f"{i:05d}" for i in range(7)]
    P1 = np.array([[0.5, 0.2, 0.15, 0.1, 0.03, 0.015, 0.005]])
    pairs = {("00004", 1)}  # solo la quinta familia del ranking tiene par válido
    seen = {}

    def p2(top_family_idx):
        seen["shape"] = top_family_idx.shape
        out = np.zeros(top_family_idx.shape + (len(SEVERITIES),))
        out[..., 0] = 1.0
        return out

    grd_pred, _, _, _ = metrics.predict_combined(P1, families, SEVERITIES, p2, pairs, top_k=5)
    assert grd_pred.tolist() == ["000041"]
    assert seen["shape"] == (1, 5)

    # Con top_k=3 ningún par es válido: se documenta el respaldo sin máscara.
    grd_pred, _, _, _ = metrics.predict_combined(P1, families, SEVERITIES, p2, pairs, top_k=3)
    assert seen["shape"] == (1, 3)
    assert grd_pred.tolist() == ["000001"]


def test_top_k_larger_than_families():
    P1 = np.array([[0.7, 0.3]])
    grd_pred, _, _, _ = metrics.predict_combined(
        P1, FAMILIES[:2], SEVERITIES, _one_hot_p2(1), VALID_PAIRS, top_k=5
    )
    assert grd_pred.tolist() == ["041012"]


def test_p2_shape_is_validated():
    P1 = np.array([[0.6, 0.3, 0.1]])

    def bad_p2(top_family_idx):
        return np.zeros((len(top_family_idx), len(SEVERITIES)))

    with pytest.raises(ValueError, match="P2_fn"):
        metrics.predict_combined(P1, FAMILIES, SEVERITIES, bad_p2, VALID_PAIRS)


def test_rank_combined_orders_pairs():
    P1 = np.array([[0.6, 0.3, 0.1]])
    table = [[0.2, 0.7, 0.1], [0.5, 0.3, 0.2], [0.9, 0.05, 0.05]]
    ranked = metrics.rank_combined(P1, FAMILIES, SEVERITIES, _table_p2(table), VALID_PAIRS, top_n=3)
    assert ranked["grd_top"].shape == (1, 3)
    assert ranked["grd_top"][0].tolist() == ["041012", "041011", "146101"]
    assert ranked["score_top"][0].round(6).tolist() == [0.42, 0.12, 0.09]


def test_family_and_severity_helpers():
    assert metrics.family_of(["041013", "146102"]).tolist() == ["04101", "14610"]
    assert metrics.severity_of(["041013", "146102"]).tolist() == [3, 2]
    with pytest.raises(ValueError, match="6 dígitos"):
        metrics.severity_of(["41013"])


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def test_perfect_predictions_are_all_ones():
    y_true = ["041011", "041012", "041023", "146101", "146102", "146103"]
    top3 = [[code] * 3 for code in y_true]
    weight_map = {code: 1.0 + i for i, code in enumerate(y_true)}
    result = metrics.score(
        y_true,
        y_true,
        family_top3=[[code[:5]] * 3 for code in y_true],
        family_top5=[[code[:5]] * 5 for code in y_true],
        severity_cascade=[int(code[5]) for code in y_true],
        severity_oracle=[int(code[5]) for code in y_true],
        severity_marginal=[int(code[5]) for code in y_true],
        grd_top3=top3,
        weight_map=weight_map,
    )
    assert result["n"] == 6
    for key in ("accuracy", "macro_f1", "weighted_f1", "top3", "top5"):
        assert result["family"][key] == 1.0
    for level in ("severity_cascade", "severity_oracle", "severity_marginal"):
        assert result[level]["accuracy"] == 1.0
        assert result[level]["macro_f1"] == 1.0
    for key in ("exact_accuracy", "macro_f1", "weighted_f1", "top3"):
        assert result["combined"][key] == 1.0
    assert result["weight_mae"] == 0.0
    assert result["weight_error_rate"] == 0.0
    assert result["severity_cascade"]["confusion"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    for label in ("1", "2", "3"):
        assert result["severity_cascade"]["per_class"][label]["f1"] == 1.0


def test_score_known_values():
    y_true = ["041011", "041011", "041023", "146101"]
    grd_pred = ["041011", "041012", "041023", "146103"]
    weight_map = {"041011": 1.0, "041012": 2.0, "041023": 3.0, "146101": 4.0, "146103": 5.0}
    result = metrics.score(
        y_true,
        grd_pred,
        family_top3=[["04101"], ["04101"], ["04102"], ["14610"]],
        grd_top3=[
            ["041011", "041012", "041023"],
            ["041012", "041023", "146103"],  # falla: 041011 no está en su top-3
            ["041023", "041011", "146101"],
            ["146103", "146101", "041011"],
        ],
        weight_map=weight_map,
    )
    assert result["combined"]["exact_accuracy"] == 0.5
    assert result["combined"]["macro_f1"] == pytest.approx((2 / 3 + 0 + 1 + 0 + 0) / 5)
    assert result["combined"]["weighted_f1"] == pytest.approx((2 * (2 / 3) + 1) / 4)
    assert result["combined"]["top3"] == 0.75
    assert result["combined"]["n_classes"] == 5

    assert result["family"]["accuracy"] == 1.0
    assert result["family"]["macro_f1"] == 1.0
    assert result["family"]["top3"] == 1.0
    assert result["family"]["top5"] is None

    cascade = result["severity_cascade"]
    assert cascade["accuracy"] == 0.5
    assert cascade["macro_f1"] == pytest.approx((0.5 + 0 + 2 / 3) / 3)
    assert cascade["confusion"] == [[1, 1, 1], [0, 0, 0], [0, 0, 1]]
    assert cascade["per_class"]["1"] == {"precision": 1.0, "recall": pytest.approx(1 / 3), "f1": 0.5, "support": 3}
    assert cascade["per_class"]["2"]["support"] == 0

    assert result["severity_oracle"] is None
    assert result["weight_mae"] == pytest.approx(0.5)
    assert result["weight_error_rate"] == pytest.approx(5 / 9)


def test_score_requires_weights_for_every_code():
    with pytest.raises(KeyError, match="peso"):
        metrics.score(["041011"], ["041012"], weight_map={"041011": 1.0})


def test_score_without_weight_map():
    result = metrics.score(["041011", "041012"], ["041011", "041011"])
    assert result["weight_mae"] is None
    assert result["weight_error_rate"] is None
    assert result["combined"]["exact_accuracy"] == 0.5


def test_score_length_mismatch():
    with pytest.raises(ValueError, match="distinto largo"):
        metrics.score(["041011", "041012"], ["041011"])
