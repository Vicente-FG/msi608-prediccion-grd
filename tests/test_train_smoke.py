"""Prueba de humo del entrenamiento jerárquico (M1) con ~300 filas.

Entrena, guarda el bundle, lo recarga y predice; verifica que el GRD predicho
sea siempre un par (familia, severidad) válido y que los códigos conserven el
cero inicial.
"""

from __future__ import annotations

import numpy as np
import pytest

from grd import models, train


@pytest.fixture(scope="module")
def dataset():
    return train.load_dataset()


@pytest.fixture(scope="module")
def small(dataset):
    families, counts = np.unique(dataset.family, return_counts=True)
    top = families[np.argsort(-counts)[:3]]
    idx = np.flatnonzero(np.isin(dataset.family, top))
    rng = np.random.RandomState(42)
    if len(idx) > 300:
        idx = np.sort(rng.choice(idx, size=300, replace=False))
    subset = train.subset_dataset(dataset, idx)
    assert len(subset) == len(idx)
    assert len(set(subset.family)) >= 3
    return subset


def _candidate(n_estimators: int = 15) -> train.Candidate:
    return train.Candidate(
        "M1",
        "hierarchical",
        "lgbm",
        "smoke",
        family_params={"n_estimators": n_estimators},
        severity_params={"n_estimators": n_estimators},
    )


def test_splits_are_deterministic_and_grouped(dataset):
    again = train.make_splits(dataset.family, dataset.groups)
    assert np.array_equal(again, dataset.folds)
    assert set(np.unique(again)) == {0, 1, 2, 3, 4}
    # Ningún grupo (vector crudo idéntico) puede repartirse entre folds.
    by_group = {}
    for group, fold in zip(dataset.groups, again):
        by_group.setdefault(group, set()).add(int(fold))
    assert all(len(folds) == 1 for folds in by_group.values())


def test_train_save_reload_predict(small, tmp_path):
    outcome = train.fit_candidate(_candidate(), small, np.arange(len(small)))
    assert outcome.n_features > 0
    # Sin validación no hay early stopping: la mejor iteración queda indeterminada.
    assert outcome.best_iterations["family"] is None

    path = models.save_bundle(tmp_path / "bundle.joblib", outcome.model, outcome.spec, {"smoke": True})
    payload = models.load_bundle(path)
    assert payload["families"] == outcome.model.families
    assert payload["severities"] == [1, 2, 3]

    rows = np.arange(12)
    X = payload["spec"].transform(small.inputs.iloc[rows])
    pred = payload["model"].predict_all(X, family_true_idx=small.family_idx[rows])

    pairs = {(str(f), int(s)) for f, s in payload["valid_pairs"]}
    assert len(pred["grd_pred"]) == len(rows)
    for code, family, severity in zip(pred["grd_pred"], pred["family_pred"], pred["severity_pred"]):
        assert len(code) == 6 and code.isdigit()
        assert code[:5] == family and code[5] == str(severity)
        assert (family, int(severity)) in pairs
    assert pred["sev_oracle"] is not None and len(pred["sev_oracle"]) == len(rows)
    assert pred["grd_top3"].shape == (len(rows), 3)
    assert (pred["family_prob"] >= 0).all() and (pred["family_prob"] <= 1).all()


def test_evaluate_model_returns_all_blocks(small):
    outcome = train.fit_candidate(_candidate(), small, np.arange(len(small)))
    block, _ = train.evaluate_model(outcome, small, np.arange(len(small)))
    for key in ("family", "severity_cascade", "severity_oracle", "severity_marginal", "combined"):
        assert key in block
    assert block["n"] == len(small)
    assert 0.0 <= block["combined"]["exact_accuracy"] <= 1.0
    assert block["weight_mae"] is not None
    assert len(block["severity_cascade"]["confusion"]) == 3


def test_early_stopping_with_validation(small):
    idx = np.arange(len(small))
    candidate = train.Candidate(
        "M1",
        "hierarchical",
        "lgbm",
        "smoke",
        family_params={"n_estimators": 40},
        severity_params={"n_estimators": 40},
        early_stopping_rounds=5,
    )
    outcome = train.fit_candidate(candidate, small, idx[:200], idx[200:])
    assert outcome.n_train == 200 and outcome.n_valid == len(small) - 200
    assert outcome.curves["family"]["valid"], "la curva de validación debe registrarse"
    assert outcome.macro_f1_curve


def test_flat_model_maps_columns_to_codes(small):
    """Con clases ausentes en train, la columna de ``predict_proba`` mapea vía ``classes_``."""
    idx = np.arange(len(small))
    codes, counts = np.unique(small.grd, return_counts=True)
    rare = codes[int(np.argmin(counts))]
    train_idx = idx[small.grd[idx] != rare]
    outcome = train.fit_candidate(train.Candidate("B2", "flat", "tree", "smoke plano"), small, train_idx)

    model = outcome.model
    classes = np.asarray(model.estimator.classes_, dtype=int)
    assert len(classes) < len(small.grd_codes), "el entrenamiento debe dejar alguna clase fuera"
    allowed = {small.grd_codes[int(c)] for c in classes}

    X = outcome.spec.transform(small.inputs.iloc[idx])
    pred = model.predict_all(X)
    proba = model.estimator.predict_proba(X)
    argmax_codes = [small.grd_codes[int(classes[j])] for j in np.argmax(proba, axis=1)]
    assert list(pred["grd_pred"]) == argmax_codes
    assert set(pred["grd_pred"]) <= allowed
    assert set(pred["grd_top3"].ravel()) <= allowed
