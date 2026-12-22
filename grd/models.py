"""Candidatos de modelamiento del proyecto «Predicción del GRD» (MSI608).

Jerarquía de dos niveles (modelo final **M1**):

* ``P(familia | x)`` — LightGBM multiclase sobre las features del ``FeatureSpec``;
* ``P(severidad | x, familia)`` — LightGBM multiclase de 3 clases sobre las
  mismas features **más el one-hot de la familia** (en entrenamiento se usa la
  familia verdadera; en inferencia la familia candidata).

La decisión conjunta la toma :func:`grd.metrics.predict_combined` (regla de
producto sobre las top-K familias, con máscara de pares válidos).

Candidatos de comparación:

* ``B0`` — Dummy: familia más frecuente y severidad prior global;
* ``B1`` — regresión logística multinomial dispersa (plana, clases GRD);
* ``B2`` — árbol de decisión (plano; replica el baseline del notebook);
* ``C1`` — LightGBM plano sobre las clases GRD.

Los candidatos neuronales (``M2`` — MLP jerárquico y ``M3`` — LSTM del curso
corregido) viven en :mod:`grd.nn` y exponen la misma interfaz jerárquica que
:class:`HierarchicalModel`.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import joblib
import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.tree import DecisionTreeClassifier

from . import metrics

#: Severidades posibles (último dígito del GRD).
SEVERITIES: tuple[int, ...] = (1, 2, 3)

#: Parámetros base de LightGBM (reproducibles y deterministas).
LGBM_BASE_PARAMS: dict[str, Any] = {
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "colsample_bytree": 0.3,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "random_state": 42,
    "verbose": -1,
}


def augment_with_family(X: sparse.csr_matrix, family_idx: np.ndarray, n_families: int) -> sparse.csr_matrix:
    """Añade a ``X`` el one-hot de la familia (una columna por familia, en orden)."""
    n = X.shape[0]
    family_idx = np.asarray(family_idx, dtype=np.int64)
    if len(family_idx) != n:
        raise ValueError(f"family_idx tiene {len(family_idx)} elementos y X {n} filas")
    onehot = sparse.csr_matrix(
        (np.ones(n, dtype=np.float32), (np.arange(n), family_idx)), shape=(n, n_families)
    )
    return sparse.hstack([X, onehot], format="csr", dtype=np.float32)


def lgbm_fit_kwargs(
    estimator: Any,
    X_val: sparse.csr_matrix | None,
    y_val: np.ndarray | None,
    early_stopping_rounds: int | None,
    X_train: sparse.csr_matrix | None = None,
    y_train: np.ndarray | None = None,
) -> dict[str, Any]:
    """``fit`` kwargs de LightGBM con early stopping (y curva de train opcional)."""
    if not isinstance(estimator, lgb.LGBMClassifier):
        return {}
    if X_val is None or y_val is None or early_stopping_rounds is None:
        return {}
    eval_set: list[tuple[Any, Any]] = []
    eval_names: list[str] = []
    if X_train is not None and y_train is not None:
        eval_set.append((X_train, y_train))
        eval_names.append("train")
    eval_set.append((X_val, y_val))
    eval_names.append("valid")
    return {
        "eval_set": eval_set,
        "eval_names": eval_names,
        "callbacks": [lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
    }


def drop_unseen_labels(
    X: sparse.csr_matrix | None,
    y: np.ndarray | None,
    known: np.ndarray,
) -> tuple[sparse.csr_matrix | None, np.ndarray | None, int]:
    """Quita del conjunto de validación las filas con etiquetas no vistas en train.

    El ``eval_set`` de LightGBM no admite etiquetas ausentes del entrenamiento
    (familias con un solo ejemplo que caen en el fold de validación). Esas filas
    se excluyen solo del early stopping; la evaluación usa el fold completo.
    """
    if X is None or y is None:
        return X, y, 0
    y_arr = np.asarray(y)
    mask = np.isin(y_arr, np.asarray(known))
    if mask.all():
        return X, y_arr, 0
    return X[mask], y_arr[mask], int((~mask).sum())


def _scattered_proba(estimator: Any, X: Any, n_classes: int) -> np.ndarray:
    """``predict_proba`` reubicado en un vector de ``n_classes`` columnas."""
    proba = np.asarray(estimator.predict_proba(X), dtype=float)
    classes = np.asarray(estimator.classes_, dtype=int)
    if proba.shape[1] == n_classes and len(classes) == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return proba
    out = np.zeros((proba.shape[0], n_classes), dtype=float)
    out[:, classes] = proba
    return out


def _best_iteration(estimator: Any) -> int | None:
    """``best_iteration_`` de LightGBM; ``None`` si no hubo early stopping."""
    value = getattr(estimator, "best_iteration_", None)
    return int(value) if value else None


class HierarchicalModel:
    """Modelo encadenado familia → severidad (M1 y B0).

    ``families`` es la lista global de familias; los índices de clase son su
    posición. ``valid_pairs`` son los pares (familia, severidad) observados.
    """

    def __init__(
        self,
        family_estimator: Any,
        severity_estimator: Any,
        families: Sequence[str],
        valid_pairs: Iterable[tuple[str, int]],
        top_k: int = metrics.DEFAULT_TOP_K,
        severities: Sequence[int] = SEVERITIES,
    ) -> None:
        self.family_estimator = family_estimator
        self.severity_estimator = severity_estimator
        self.families = [str(f) for f in families]
        self.valid_pairs = {(str(f), int(s)) for f, s in valid_pairs}
        self.top_k = int(top_k)
        self.severities = tuple(int(s) for s in severities)
        self.best_iterations_: dict[str, int | None] = {"family": None, "severity": None}
        self.family_curve_: dict[str, list[float]] = {}
        self.severity_curve_: dict[str, list[float]] = {}
        self.unseen_valid_rows_: dict[str, int] = {"family": 0, "severity": 0}

    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: sparse.csr_matrix,
        family_idx: np.ndarray,
        severity_idx: np.ndarray,
        X_val: sparse.csr_matrix | None = None,
        family_val: np.ndarray | None = None,
        severity_val: np.ndarray | None = None,
        early_stopping_rounds: int | None = None,
        record_train_curve: bool = False,
    ) -> "HierarchicalModel":
        """Entrena ambos niveles (con la familia verdadera como entrada del nivel 2)."""
        n_families = len(self.families)
        family_idx = np.asarray(family_idx)
        X_val_f, family_val_f, dropped_family = drop_unseen_labels(X_val, family_val, np.unique(family_idx))
        family_kwargs = lgbm_fit_kwargs(
            self.family_estimator,
            X_val_f,
            family_val_f,
            early_stopping_rounds,
            X if record_train_curve else None,
            family_idx if record_train_curve else None,
        )
        self.family_estimator.fit(X, family_idx, **family_kwargs)
        self.family_curve_ = dict(getattr(self.family_estimator, "evals_result_", {}) or {})

        severity_idx = np.asarray(severity_idx)
        X_sev = augment_with_family(X, family_idx, n_families)
        X_sev_val = (
            augment_with_family(X_val, family_val, n_families) if X_val is not None and family_val is not None else None
        )
        X_sev_val_f, severity_val_f, dropped_severity = drop_unseen_labels(
            X_sev_val, severity_val, np.unique(severity_idx)
        )
        severity_kwargs = lgbm_fit_kwargs(
            self.severity_estimator,
            X_sev_val_f,
            severity_val_f,
            early_stopping_rounds,
            X_sev if record_train_curve else None,
            severity_idx if record_train_curve else None,
        )
        self.severity_estimator.fit(X_sev, severity_idx, **severity_kwargs)
        self.severity_curve_ = dict(getattr(self.severity_estimator, "evals_result_", {}) or {})
        self.unseen_valid_rows_ = {"family": dropped_family, "severity": dropped_severity}

        self.best_iterations_ = {
            "family": _best_iteration(self.family_estimator),
            "severity": _best_iteration(self.severity_estimator),
        }
        return self

    # ------------------------------------------------------------------ #
    def predict_proba_family(self, X: sparse.csr_matrix) -> np.ndarray:
        """``P(familia | x)`` con una columna por familia global."""
        return _scattered_proba(self.family_estimator, X, len(self.families))

    def predict_proba_severity(self, X: sparse.csr_matrix, family_idx: np.ndarray) -> np.ndarray:
        """``P(severidad | x, familia)`` para una familia por fila."""
        X_sev = augment_with_family(X, family_idx, len(self.families))
        return _scattered_proba(self.severity_estimator, X_sev, len(self.severities))

    def predict_all(
        self,
        X: sparse.csr_matrix,
        family_true_idx: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Predicción completa: GRD, familia, severidades y probabilidades."""
        P1 = self.predict_proba_family(X)
        n, n_families = P1.shape
        n_sev = len(self.severities)

        def p2_fn(top_family_idx: np.ndarray) -> np.ndarray:
            rows = np.repeat(np.arange(n), top_family_idx.shape[1])
            probs = self.predict_proba_severity(X[rows], top_family_idx.ravel())
            return probs.reshape(n, top_family_idx.shape[1], n_sev)

        ranked = metrics.rank_combined(
            P1,
            self.families,
            self.severities,
            p2_fn,
            self.valid_pairs,
            top_k=self.top_k,
            top_n=3,
        )
        grd_pred = ranked["grd_top"][:, 0]
        family_pred = ranked["families_top"][:, 0]
        severity_pred = ranked["severities_top"][:, 0]
        severity_pos = np.array([self.severities.index(int(s)) for s in severity_pred])
        marginal = ranked["product"].sum(axis=1)
        sev_marginal = np.asarray(self.severities)[np.argmax(marginal, axis=1)]
        sev_cascade = np.asarray(self.severities)[np.argmax(ranked["P2"][:, 0, :], axis=1)]

        sev_oracle = None
        if family_true_idx is not None:
            oracle_proba = self.predict_proba_severity(X, np.asarray(family_true_idx))
            sev_oracle = np.asarray(self.severities)[np.argmax(oracle_proba, axis=1)]

        families_arr = np.asarray(self.families, dtype=object)
        order = np.argsort(-P1, axis=1, kind="stable")
        result: dict[str, Any] = {
            "grd_pred": grd_pred,
            "family_pred": family_pred,
            "severity_pred": severity_pred,
            "sev_marginal": sev_marginal,
            "sev_cascade": sev_cascade,
            "sev_oracle": sev_oracle,
            "family_prob": np.take_along_axis(P1, order[:, :1], axis=1).ravel(),
            "severity_prob": ranked["P2"][np.arange(n), 0, severity_pos],
            "grd_prob": ranked["score_top"][:, 0],
            "family_top3": families_arr[order[:, : min(3, n_families)]],
            "family_top5": families_arr[order[:, : min(5, n_families)]],
            "grd_top3": ranked["grd_top"],
        }
        return result


class FlatModel:
    """Modelo plano: predice directamente la clase GRD (B1, B2, C1).

    ``grd_codes`` son los códigos GRD alineados con el índice de clase. Las
    métricas de familia y severidad se derivan del GRD predicho; no hay oráculo
    de severidad porque el modelo no separa los dos niveles.
    """

    def __init__(
        self,
        estimator: Any,
        grd_codes: Sequence[str],
        top_k: int = metrics.DEFAULT_TOP_K,
        severities: Sequence[int] = SEVERITIES,
    ) -> None:
        self.estimator = estimator
        self.grd_codes = np.asarray([str(c) for c in grd_codes], dtype=object)
        self.top_k = int(top_k)
        self.severities = tuple(int(s) for s in severities)
        self.best_iterations_: dict[str, int | None] = {"flat": None}
        self.curve_: dict[str, list[float]] = {}
        self.unseen_valid_rows_: dict[str, int] = {"flat": 0}

    def fit(
        self,
        X: sparse.csr_matrix,
        grd_idx: np.ndarray,
        X_val: sparse.csr_matrix | None = None,
        grd_val: np.ndarray | None = None,
        early_stopping_rounds: int | None = None,
        record_train_curve: bool = False,
    ) -> "FlatModel":
        grd_idx = np.asarray(grd_idx)
        X_val_f, grd_val_f, dropped = drop_unseen_labels(X_val, grd_val, np.unique(grd_idx))
        kwargs = lgbm_fit_kwargs(
            self.estimator,
            X_val_f,
            grd_val_f,
            early_stopping_rounds,
            X if record_train_curve else None,
            grd_idx if record_train_curve else None,
        )
        self.estimator.fit(X, grd_idx, **kwargs)
        self.curve_ = dict(getattr(self.estimator, "evals_result_", {}) or {})
        self.unseen_valid_rows_ = {"flat": dropped}
        self.best_iterations_ = {"flat": _best_iteration(self.estimator)}
        return self

    def predict_all(self, X: sparse.csr_matrix, family_true_idx: np.ndarray | None = None) -> dict[str, Any]:
        proba = np.asarray(self.estimator.predict_proba(X), dtype=float)
        classes = np.asarray(self.estimator.classes_, dtype=int)
        if proba.shape[1] != len(classes):
            raise RuntimeError(
                f"predict_proba devolvió {proba.shape[1]} columnas y classes_ tiene {len(classes)}"
            )
        # Las columnas de predict_proba siguen el orden de classes_, que es un
        # subconjunto de los índices globales cuando alguna clase no está en train.
        codes = self.grd_codes[classes]
        n, n_classes = proba.shape
        k = min(self.top_k, n_classes)
        order = np.argsort(-proba, axis=1, kind="stable")[:, :k]
        top_codes = codes[order]
        grd_pred = top_codes[:, 0]
        family_top = np.array([[str(code)[:5] for code in row] for row in top_codes], dtype=object)
        severity_pred = np.array([int(str(code)[5]) for code in grd_pred], dtype=int)
        return {
            "grd_pred": grd_pred,
            "family_pred": family_top[:, 0],
            "severity_pred": severity_pred,
            "sev_marginal": severity_pred,
            "sev_cascade": severity_pred,
            "sev_oracle": None,
            "family_prob": np.take_along_axis(proba, order[:, :1], axis=1).ravel(),
            "severity_prob": None,
            "grd_prob": np.take_along_axis(proba, order[:, :1], axis=1).ravel(),
            "family_top3": family_top[:, : min(3, k)],
            "family_top5": family_top[:, : min(5, k)],
            "grd_top3": top_codes[:, : min(3, k)],
        }


# --------------------------------------------------------------------------- #
# Fábricas de candidatos
# --------------------------------------------------------------------------- #
def make_lgbm(n_estimators: int = 300, **overrides: Any) -> lgb.LGBMClassifier:
    """LightGBM con los parámetros base del proyecto y ``overrides`` encima."""
    params = dict(LGBM_BASE_PARAMS)
    params["n_estimators"] = int(n_estimators)
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def make_hierarchical_lgbm(
    families: Sequence[str],
    valid_pairs: Iterable[tuple[str, int]],
    family_params: dict[str, Any] | None = None,
    severity_params: dict[str, Any] | None = None,
    top_k: int = metrics.DEFAULT_TOP_K,
) -> HierarchicalModel:
    """M1: LightGBM encadenado familia (multiclase) + severidad (3 clases)."""
    return HierarchicalModel(
        make_lgbm(**(family_params or {})),
        make_lgbm(**(severity_params or {})),
        families,
        valid_pairs,
        top_k=top_k,
    )


def make_dummy(
    families: Sequence[str],
    valid_pairs: Iterable[tuple[str, int]],
    top_k: int = metrics.DEFAULT_TOP_K,
) -> HierarchicalModel:
    """B0: familia más frecuente y severidad prior global (vía DummyClassifier)."""
    return HierarchicalModel(
        DummyClassifier(strategy="most_frequent"),
        DummyClassifier(strategy="most_frequent"),
        families,
        valid_pairs,
        top_k=top_k,
    )


def make_logistic(
    grd_codes: Sequence[str],
    max_iter: int = 200,
    C: float = 1.0,
    **overrides: Any,
) -> FlatModel:
    """B1: regresión logística multinomial dispersa con clases balanceadas.

    Las features se escalan con ``MaxAbsScaler`` (sin centrar, conserva la
    dispersión): sin escalado ``lbfgs`` no converge en 200 iteraciones y la
    accuracy de validación cae de ~0,62 a ~0,56.
    """
    estimator = Pipeline(
        [
            ("scaler", MaxAbsScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=LGBM_BASE_PARAMS["random_state"],
                    # ``C`` está deprecado en scikit-learn 1.10: solo se pasa si difiere del valor por defecto.
                    **({"C": C} if C != 1.0 else {}),
                    **overrides,
                ),
            ),
        ]
    )
    return FlatModel(estimator, grd_codes)


def make_tree(grd_codes: Sequence[str], **overrides: Any) -> FlatModel:
    """B2: árbol de decisión (baseline del notebook de referencia)."""
    return FlatModel(DecisionTreeClassifier(random_state=LGBM_BASE_PARAMS["random_state"], **overrides), grd_codes)


def make_flat_lgbm(
    grd_codes: Sequence[str],
    n_estimators: int = 300,
    **overrides: Any,
) -> FlatModel:
    """C1: LightGBM plano sobre las clases GRD."""
    return FlatModel(make_lgbm(n_estimators=n_estimators, **overrides), grd_codes)


# --------------------------------------------------------------------------- #
# Persistencia del modelo final
# --------------------------------------------------------------------------- #
def save_bundle(path: Any, model: HierarchicalModel, spec: Any, metadata: dict[str, Any] | None = None) -> Any:
    """Guarda el bundle del modelo final (modelo, ``FeatureSpec`` y metadatos)."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "family_model": model.family_estimator,
        "severity_model": model.severity_estimator,
        "spec": spec,
        "families": list(model.families),
        "severities": list(model.severities),
        "valid_pairs": sorted(model.valid_pairs),
        "best_iterations": dict(model.best_iterations_),
        "top_k": model.top_k,
        "metadata": metadata or {},
    }
    joblib.dump(payload, target, compress=3)
    return target


def load_bundle(path: Any) -> dict[str, Any]:
    """Carga un bundle guardado con :func:`save_bundle` y valida su forma."""
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload or "spec" not in payload:
        raise ValueError(f"{path} no contiene un bundle de modelo válido")
    model = payload["model"]
    # Import local: torch solo hace falta si el bundle contiene un modelo neuronal.
    from .nn import NeuralHierarchicalModel

    if not isinstance(model, (HierarchicalModel, NeuralHierarchicalModel)):
        raise ValueError(f"{path} no contiene un HierarchicalModel sino {type(model).__name__}")
    return payload
