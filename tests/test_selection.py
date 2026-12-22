"""Pruebas de la selección del modelo final (ADR 0003).

La elección del modelo final debe apoyarse en las métricas de **validación
cruzada de los folds 1-4** (desarrollo) y **no** en el fold 0 (test), que se
usa una sola vez, al final, para reportar el desempeño del modelo ya elegido.
Las pruebas leen el artefacto publicado ``reports/results/metrics.json``: no
reentrenan nada y comprueban, a partir de las métricas ya guardadas, que el
ganador no cambia (M2) y que el ranking publicado es el de CV.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import pytest

from grd import train

METRICS_PATH = train.RESULTS_DIR / "metrics.json"


@pytest.fixture(scope="module")
def doc() -> Mapping[str, Any]:
    """Artefacto publicado de la corrida ``--cv`` (se omite si no está)."""
    if not METRICS_PATH.exists():
        pytest.skip(f"artefacto publicado ausente: {METRICS_PATH}")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _ranking_by_test(candidates: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ranking por el fold 0 (criterio antiguo), solo para comparar.

    No es el criterio del protocolo: sirve para comprobar que el ganador
    **no cambia** al pasar de fold 0 a validación cruzada.
    """
    rows: list[dict[str, Any]] = []
    for name, entry in candidates.items():
        test = entry.get("test")
        if not test:
            continue
        exact = float(test["combined"]["exact_accuracy"])
        combined = float(test["combined"]["macro_f1"])
        severity = float(test["severity_cascade"]["macro_f1"])
        rows.append(
            {
                "model": name,
                "exact_accuracy": exact,
                "combined_macro_f1": combined,
                "severity_macro_f1": severity,
                "selection_score": exact + combined + severity,
            }
        )
    rows.sort(key=lambda row: (-row["selection_score"], -row["exact_accuracy"], row["model"]))
    return rows


def test_ranking_is_computed_from_the_development_folds(doc):
    """Cada fila del ranking sale de las métricas de CV (folds 1-4)."""
    ranking = train.rank_candidates(doc["candidates"])
    assert ranking, "el ranking no puede estar vacío"

    for row in ranking:
        entry = doc["candidates"][row["model"]]
        mean = entry["cv"]["mean"]
        assert row["exact_accuracy"] == pytest.approx(mean["combined_exact_accuracy"])
        assert row["combined_macro_f1"] == pytest.approx(mean["combined_macro_f1"])
        assert row["severity_macro_f1"] == pytest.approx(mean["severity_cascade_macro_f1"])
        # El score NO puede venir del fold 0 (sería el mismo número por casualidad
        # solo si coincidieran, lo que no ocurre con las cifras publicadas).
        score_test = (
            float(entry["test"]["combined"]["exact_accuracy"])
            + float(entry["test"]["combined"]["macro_f1"])
            + float(entry["test"]["severity_cascade"]["macro_f1"])
        )
        assert row["selection_score"] != pytest.approx(score_test)
        assert row["selection_score"] == pytest.approx(
            row["exact_accuracy"] + row["combined_macro_f1"] + row["severity_macro_f1"]
        )


def test_candidate_without_cv_is_not_ranked(doc):
    """Un candidato sin métricas de CV no se puede ordenar con el protocolo."""
    candidates = dict(doc["candidates"])
    name = next(iter(candidates))
    candidates[name] = {**candidates[name], "cv": None}
    ranking = train.rank_candidates(candidates)
    assert name not in {row["model"] for row in ranking}
    assert len(ranking) == len(doc["candidates"]) - 1


def test_the_winner_does_not_change_and_is_m2(doc):
    """El ganador por CV y el ganador por test coinciden: M2."""
    cv_ranking = train.rank_candidates(doc["candidates"])
    test_ranking = _ranking_by_test(doc["candidates"])

    assert cv_ranking[0]["model"] == "M2"
    assert test_ranking[0]["model"] == "M2"
    assert [row["model"] for row in cv_ranking] == [row["model"] for row in test_ranking]
    assert doc["final_model"]["name"] == "M2"


def test_published_selection_matches_the_cv_ranking(doc):
    """El ranking publicado es el de CV (regenerado a posteriori)."""
    published = doc["selection"]["ranking"]
    computed = train.rank_candidates(doc["candidates"])
    assert doc["selection"].get("source") == train.SELECTION_SOURCE
    assert [row["model"] for row in published] == [row["model"] for row in computed]
    for row_published, row_computed in zip(published, computed):
        assert row_published["selection_score"] == pytest.approx(row_computed["selection_score"])
        assert row_published["exact_accuracy"] == pytest.approx(row_computed["exact_accuracy"])
    assert doc["final_model"]["selection_score"] == pytest.approx(computed[0]["selection_score"])
