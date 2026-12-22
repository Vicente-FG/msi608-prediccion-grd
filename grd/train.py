"""Particiones, entrenamiento y orquestación de experimentos (MSI608).

Protocolo aprobado:

* partición ``StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)``
  sobre la familia, con ``groups`` = SHA-1 del vector crudo (edad, sexo, códigos
  de diagnóstico y de procedimiento en orden);
* **fold 0 = test** (no se usa para entrenar ni para ajustar hiperparámetros; alimenta la tabla comparativa, no la elección del modelo final); folds 1–4 = desarrollo;
* ``--quick``: entrena en los folds 1–3, valida en el 4 y evalúa en el 0;
* ``--cv``: búsqueda reducida en el split de desarrollo, CV de 4 folds (1–4)
  rotando, métricas OOF agrupadas y reentrenamiento final en 1–4 con
  ``best_iteration`` = mediana de los folds, evaluado en el fold 0.

Los logs son registros JSON con marca de tiempo (OBS-07) en
``reports/results/logs/`` y el manifiesto de corrida en
``reports/run_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config, data, evaluate, features, metrics, models, nn

SEED = config.SEED
N_SPLITS = 5
TEST_FOLD = 0
DEV_FOLDS = (1, 2, 3, 4)
QUICK_TRAIN_FOLDS = (1, 2, 3)
QUICK_VALID_FOLD = 4

RESULTS_DIR = config.REPORTS_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"
SPLITS_PATH = RESULTS_DIR / "splits.json"
LEARNING_CURVES_PATH = RESULTS_DIR / "learning_curves.json"
MANIFEST_PATH = config.REPORTS_DIR / "run_manifest.json"
FINAL_MODEL_DIR = config.MODEL_DIR / "final"
BUNDLE_PATH = FINAL_MODEL_DIR / "hierarchical_model.joblib"
METADATA_PATH = FINAL_MODEL_DIR / "metadata.json"
#: Artefacto conservado de M1 cuando el modelo final es uno neuronal.
LGBM_BUNDLE_PATH = FINAL_MODEL_DIR / "hierarchical_lgbm.joblib"
LGBM_METADATA_PATH = FINAL_MODEL_DIR / "metadata_lgbm.json"

#: Candidatos neuronales (dos cabezas: familia + severidad).
NN_KINDS: tuple[str, ...] = ("nn_mlp", "nn_lstm")

#: Candidatos con objetivo jerárquico (familia + severidad).
HIERARCHICAL_KINDS: tuple[str, ...] = ("hierarchical", *NN_KINDS)

#: Regla de selección del modelo final (ADR 0003).
SELECTION_RULE = (
    "exact-match del GRD + macro-F1 combinado + macro-F1 de severidad (cascada): "
    "suma de los tres (todos en [0,1]); desempate por exact-match y luego por nombre"
)

#: Fuente de las métricas del ranking: los folds 1-4 (desarrollo). El fold 0
#: (test) queda fuera de la decisión y se usa una sola vez, al final, para
#: reportar el desempeño del modelo ya elegido (ADR 0003).
SELECTION_SOURCE = "cv_folds_1_4"

GIT_EXE = r"C:\Program Files\Git\cmd\git.exe"

#: Grilla reducida de la familia (≤4) y de la severidad (≤3).
FAMILY_GRID: tuple[dict[str, Any], ...] = (
    {"num_leaves": 31, "learning_rate": 0.1, "colsample_bytree": 0.3, "min_child_samples": 20, "reg_lambda": 1.0},
    {"num_leaves": 63, "learning_rate": 0.1, "colsample_bytree": 0.3, "min_child_samples": 20, "reg_lambda": 1.0},
    {"num_leaves": 31, "learning_rate": 0.15, "colsample_bytree": 0.5, "min_child_samples": 10, "reg_lambda": 0.0},
    {"num_leaves": 15, "learning_rate": 0.1, "colsample_bytree": 0.3, "min_child_samples": 30, "reg_lambda": 5.0},
)
SEVERITY_GRID: tuple[dict[str, Any], ...] = (
    {"num_leaves": 31, "learning_rate": 0.1, "colsample_bytree": 0.3, "min_child_samples": 20, "reg_lambda": 1.0},
    {"num_leaves": 63, "learning_rate": 0.1, "colsample_bytree": 0.5, "min_child_samples": 10, "reg_lambda": 1.0},
    {"num_leaves": 15, "learning_rate": 0.15, "colsample_bytree": 0.3, "min_child_samples": 30, "reg_lambda": 5.0},
)
B1_MAX_ITER = 200

#: Hiperparámetros comunes de los candidatos neuronales (M2 y M3).
#: ``class_weight_sqrt`` está **desactivado por defecto**: el desbalance se mide
#: con macro-F1 y top-k, no se compensa a ciegas.
NN_TRAIN_PARAMS: dict[str, Any] = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 60,
    "patience": 12,
    "seed": SEED,
    "device": "auto",
    "class_weight_sqrt": False,
    "monitor": "combined_macro_f1",
}

#: M2: trunk denso 6.231 → 256 → 128 (ReLU, dropout 0,2).
MLP_PARAMS: dict[str, Any] = {
    **NN_TRAIN_PARAMS,
    "hidden_sizes": [256, 128],
    "severity_hidden": 64,
    "dropout": 0.2,
}

#: M3: Embedding(64) → LSTM(32) sobre los 65 códigos tokenizados.
LSTM_PARAMS: dict[str, Any] = {
    **NN_TRAIN_PARAMS,
    "embedding_dim": 64,
    "lstm_hidden": 32,
    "severity_hidden": 64,
    "dropout": 0.2,
}


# --------------------------------------------------------------------------- #
# Utilidades de salida y registro
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return target


def git_sha() -> str | None:
    """SHA del commit actual (o ``None`` si git no está disponible)."""
    exe = GIT_EXE if Path(GIT_EXE).exists() else "git"
    try:
        completed = subprocess.run(
            [exe, "rev-parse", "HEAD"],
            cwd=str(config.REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - entorno sin git
        return None
    return completed.stdout.strip() or None


def environment_info() -> dict[str, Any]:
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = manifest["files"][config.DATASET_CSV.name]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "seed": SEED,
        "git_sha": git_sha(),
        "dataset": {
            "file": config.DATASET_CSV.name,
            "sha256": entry["sha256"],
            "rows": entry["rows"],
            "columns": entry["columns"],
        },
    }


def update_manifest(section: str, payload: Mapping[str, Any]) -> Path:
    """Fusiona una sección en ``reports/run_manifest.json`` (lectura-modificación)."""
    doc: dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        try:
            doc = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:  # pragma: no cover - manifiesto corrupto
            doc = {}
    doc["project"] = "MSI608 Proyecto 1 — Predicción del GRD"
    doc["environment"] = environment_info()
    runs = doc.setdefault("runs", {})
    runs[section] = {**dict(payload), "recorded_at": now_iso()}
    return write_json(MANIFEST_PATH, doc)


class JsonFormatter(logging.Formatter):
    """Formatea cada registro como una línea JSON con marca de tiempo (OBS-07)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload["fields"] = fields
        return json.dumps(payload, ensure_ascii=False, default=_json_default)


def setup_logging(name: str, log_name: str) -> logging.Logger:
    """Logger con archivo JSON Lines y salida a consola."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    file_handler = logging.FileHandler(LOGS_DIR / f"{log_name}.jsonl", mode="a", encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(console)
    return logger


# --------------------------------------------------------------------------- #
# Particiones
# --------------------------------------------------------------------------- #
def group_hash(raw: pd.DataFrame) -> list[str]:
    """SHA-1 del vector crudo parseado (edad, sexo, diagnósticos y procedimientos)."""
    demo = data.parse_demographics(raw)
    diag = raw[data.DIAG_COLUMNS].apply(lambda column: column.map(data.split_code)).to_numpy(dtype=object)
    proced = raw[data.PROCED_COLUMNS].apply(lambda column: column.map(data.split_code)).to_numpy(dtype=object)
    age = demo["age"].astype(str).to_numpy()
    sex = demo["sex"].to_numpy()
    hashes: list[str] = []
    for i in range(len(raw)):
        payload = "|".join([age[i], sex[i], *diag[i], *proced[i]])
        hashes.append(hashlib.sha1(payload.encode("utf-8")).hexdigest())
    return hashes


def make_splits(
    family: Sequence[str],
    groups: Sequence[str],
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> np.ndarray:
    """Asigna un fold (0..n_splits-1) a cada fila con StratifiedGroupKFold."""
    family_arr = np.asarray(family, dtype=object)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(family_arr), -1, dtype=int)
    for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(len(family_arr)), family_arr, np.asarray(groups, dtype=object))):
        folds[valid_idx] = fold
    if (folds < 0).any():  # pragma: no cover - no debería ocurrir
        raise RuntimeError("StratifiedGroupKFold dejó filas sin fold")
    return folds


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    """Datos de entrada, objetivos, particiones y codificaciones de etiquetas."""

    inputs: pd.DataFrame
    grd: np.ndarray
    family: np.ndarray
    severity: np.ndarray
    folds: np.ndarray
    groups: np.ndarray
    families: list[str]
    grd_codes: list[str]
    family_idx: np.ndarray
    severity_idx: np.ndarray
    grd_idx: np.ndarray
    valid_pairs: set[tuple[str, int]]
    weight_map: dict[str, float]
    catalogs: dict[str, Any]

    def __len__(self) -> int:
        return len(self.grd)

    def fold_idx(self, *folds: int) -> np.ndarray:
        return np.flatnonzero(np.isin(self.folds, folds))


def _build_dataset(
    inputs: pd.DataFrame,
    grd: Sequence[str],
    folds: np.ndarray,
    groups: np.ndarray,
    catalogs: dict[str, Any],
) -> Dataset:
    grd_arr = np.array([str(code) for code in grd], dtype=object)
    family_arr = np.array([code[:5] for code in grd_arr], dtype=object)
    severity_arr = np.array([int(code[5]) for code in grd_arr], dtype=int)
    families = sorted(set(family_arr))
    grd_codes = sorted(set(grd_arr))
    family_map = {code: i for i, code in enumerate(families)}
    grd_map = {code: i for i, code in enumerate(grd_codes)}
    return Dataset(
        inputs=inputs.reset_index(drop=True),
        grd=grd_arr,
        family=family_arr,
        severity=severity_arr,
        folds=np.asarray(folds, dtype=int),
        groups=np.asarray(groups, dtype=object),
        families=families,
        grd_codes=grd_codes,
        family_idx=np.array([family_map[code] for code in family_arr], dtype=int),
        severity_idx=severity_arr - 1,
        grd_idx=np.array([grd_map[code] for code in grd_arr], dtype=int),
        valid_pairs={(str(f), int(s)) for f, s in zip(family_arr, severity_arr)},
        weight_map=catalogs["weight_map"],
        catalogs=catalogs,
    )


def load_dataset() -> Dataset:
    """Carga el CSV, los catálogos y las particiones deterministas."""
    raw = data.load_raw()
    targets = data.add_targets(raw)
    catalogs = data.load_catalogs()
    groups = np.array(group_hash(raw), dtype=object)
    folds = make_splits(targets["family"].to_numpy(), groups)
    return _build_dataset(features.drop_target(raw), targets["grd_code"].to_numpy(), folds, groups, catalogs)


def subset_dataset(ds: Dataset, idx: Sequence[int]) -> Dataset:
    """Subconjunto de filas con las codificaciones recalculadas (para pruebas)."""
    idx = np.asarray(idx, dtype=int)
    return _build_dataset(ds.inputs.iloc[idx], ds.grd[idx], ds.folds[idx], ds.groups[idx], ds.catalogs)


def save_splits(ds: Dataset) -> Path:
    """Guarda los índices por fold en ``reports/results/splits.json``."""
    doc = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "test_fold": TEST_FOLD,
        "dev_folds": list(DEV_FOLDS),
        "method": (
            "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) sobre family, "
            "groups = sha1(edad|sexo|códigos diag|códigos proced)"
        ),
        "n_rows": int(len(ds)),
        "n_groups": int(len(set(ds.groups))),
        "fold_sizes": {str(f): int((ds.folds == f).sum()) for f in range(N_SPLITS)},
        "families_per_fold": {str(f): int(len(set(ds.family[ds.folds == f]))) for f in range(N_SPLITS)},
        "indices": {str(f): np.flatnonzero(ds.folds == f).tolist() for f in range(N_SPLITS)},
    }
    return write_json(SPLITS_PATH, doc)


# --------------------------------------------------------------------------- #
# Candidatos
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Candidate:
    """Descripción de un candidato: tipo de modelo, parámetros y early stopping."""

    name: str
    kind: str  # "hierarchical" | "flat"
    estimator: str  # "lgbm" | "dummy" | "logistic" | "tree"
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    family_params: dict[str, Any] = field(default_factory=dict)
    severity_params: dict[str, Any] = field(default_factory=dict)
    early_stopping_rounds: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "estimator": self.estimator,
            "params": self.params,
            "family_params": self.family_params,
            "severity_params": self.severity_params,
            "early_stopping_rounds": self.early_stopping_rounds,
        }


def default_candidates(
    n_estimators: int = 300,
    early_stopping_rounds: int = 30,
    device: str = "auto",
) -> dict[str, Candidate]:
    """B0, B1, B2, C1, M1, M2 y M3 con la configuración por defecto del plan."""
    mlp_params = {**MLP_PARAMS, "device": device}
    lstm_params = {**LSTM_PARAMS, "device": device}
    return {
        "B0": Candidate(
            "B0",
            "hierarchical",
            "dummy",
            "Dummy: familia más frecuente + severidad prior global (DummyClassifier most_frequent)",
        ),
        "B1": Candidate(
            "B1",
            "flat",
            "logistic",
            "Regresión logística multinomial dispersa (526 clases GRD, class_weight='balanced', MaxAbsScaler)",
            params={"max_iter": B1_MAX_ITER},
        ),
        "B2": Candidate(
            "B2",
            "flat",
            "tree",
            "Árbol de decisión (baseline del notebook de referencia)",
        ),
        "C1": Candidate(
            "C1",
            "flat",
            "lgbm",
            "LightGBM plano sobre las 526 clases GRD",
            params={"n_estimators": n_estimators},
            early_stopping_rounds=early_stopping_rounds,
        ),
        "M1": Candidate(
            "M1",
            "hierarchical",
            "lgbm",
            "LightGBM jerárquico encadenado: familia (210) + severidad (3) con one-hot de familia",
            family_params={"n_estimators": n_estimators},
            severity_params={"n_estimators": n_estimators},
            early_stopping_rounds=early_stopping_rounds,
        ),
        "M2": Candidate(
            "M2",
            "nn_mlp",
            "nn_mlp",
            "MLP jerárquico en PyTorch: trunk denso (6.231→256→128, ReLU, dropout 0,2) + cabeza de familia (210) y de severidad (3) condicionada al one-hot de la familia",
            params=mlp_params,
        ),
        "M3": Candidate(
            "M3",
            "nn_lstm",
            "nn_lstm",
            "LSTM del curso corregido: Embedding(64)→LSTM(32) sobre los 65 códigos tokenizados (vocabulario solo-train) + cabeza de familia (210) y de severidad (3) condicionada",
            params=lstm_params,
        ),
    }


def candidate_from_config(
    name: str,
    config: Mapping[str, Any],
    description: str = "",
) -> Candidate:
    """Reconstruye un ``Candidate`` desde su configuración serializada.

    La configuración es la misma que ``Candidate.as_dict`` escribe en
    ``metrics.json`` (``config`` o ``final_config``), de modo que el candidato
    se puede reconstruir sin duplicar su definición.
    """
    return Candidate(
        name=name,
        kind=str(config.get("kind", "hierarchical")),
        estimator=str(config.get("estimator", "")),
        description=description,
        params=dict(config.get("params") or {}),
        family_params=dict(config.get("family_params") or {}),
        severity_params=dict(config.get("severity_params") or {}),
        early_stopping_rounds=config.get("early_stopping_rounds"),
    )


def winner_candidate(doc: Mapping[str, Any]) -> tuple[str, Candidate]:
    """Candidato ganador (ADR 0003) reconstruido desde ``metrics.json``.

    Devuelve el nombre y el ``Candidate`` del modelo final publicado: el mismo
    que ``run_cv`` usa para el reentrenamiento final. La ablación y cualquier
    análisis posterior siguen así al ganador, sin hardcodear su nombre ni
    duplicar la lógica de selección.
    """
    final = doc.get("final_model") or {}
    name = str(final.get("name") or "")
    if not name:
        ranking = (doc.get("selection") or {}).get("ranking") or []
        name = str(ranking[0]["model"]) if ranking else ""
    entry = (doc.get("candidates") or {}).get(name) or {}
    config = entry.get("final_config") or entry.get("config") or {}
    return name, candidate_from_config(name, config, str(entry.get("description", "")))


def build_model(
    candidate: Candidate,
    ds: Dataset,
    spec: features.FeatureSpec | None = None,
    input_spec: Any | None = None,
) -> Any:
    """Instancia el modelo de un candidato (sin entrenar)."""
    if candidate.kind == "nn_mlp":
        if spec is None:
            raise ValueError("M2 necesita el FeatureSpec ajustado (número de features)")
        return nn.make_hierarchical_mlp(
            ds.families,
            ds.valid_pairs,
            n_features=spec.n_features_out_,
            numeric_divisors_map=nn.numeric_divisors(spec.feature_names),
            **dict(candidate.params),
        )
    if candidate.kind == "nn_lstm":
        if input_spec is None:
            raise ValueError("M3 necesita el tokenizador ajustado (vocabulario)")
        return nn.make_course_lstm(
            ds.families,
            ds.valid_pairs,
            vocab_size=input_spec.vocab_size_,
            seq_len=input_spec.seq_len_,
            **dict(candidate.params),
        )
    if candidate.kind == "hierarchical":
        if candidate.estimator == "dummy":
            return models.make_dummy(ds.families, ds.valid_pairs)
        return models.make_hierarchical_lgbm(
            ds.families,
            ds.valid_pairs,
            family_params=candidate.family_params,
            severity_params=candidate.severity_params,
        )
    if candidate.estimator == "logistic":
        return models.make_logistic(ds.grd_codes, **candidate.params)
    if candidate.estimator == "tree":
        return models.make_tree(ds.grd_codes, **candidate.params)
    return models.make_flat_lgbm(ds.grd_codes, **candidate.params)


# --------------------------------------------------------------------------- #
# Entrenamiento y evaluación
# --------------------------------------------------------------------------- #
@dataclass
class TrainOutcome:
    """Resultado de entrenar un candidato: modelo, spec, tiempos y curvas."""

    name: str
    model: Any
    spec: features.FeatureSpec
    seconds: float
    best_iterations: dict[str, int | None]
    curves: dict[str, Any]
    macro_f1_curve: list[list[float]]
    n_features: int
    n_train: int
    n_valid: int
    unseen_valid_rows: dict[str, int] = field(default_factory=dict)
    #: Especificación de entrada del modelo (``FeatureSpec`` para todos los
    #: candidatos salvo M3, que usa el tokenizador de códigos).
    input_spec: Any = None

    def __post_init__(self) -> None:
        if self.input_spec is None:
            self.input_spec = self.spec


def _first_series(evals: Mapping[str, Any] | None, split: str) -> list[float]:
    series = (evals or {}).get(split) or {}
    if not series:
        return []
    values = next(iter(series.values()))
    return [float(v) for v in values]


def extract_curves(model: Any) -> dict[str, Any]:
    """Curvas de pérdida (train/valid) por nivel, en el formato de las figuras."""
    if isinstance(model, (models.HierarchicalModel, nn.NeuralHierarchicalModel)):
        return {
            "family": {
                "train": _first_series(model.family_curve_, "train"),
                "valid": _first_series(model.family_curve_, "valid"),
            },
            "severity": {
                "train": _first_series(model.severity_curve_, "train"),
                "valid": _first_series(model.severity_curve_, "valid"),
            },
        }
    if isinstance(model, models.FlatModel):
        return {
            "flat": {
                "train": _first_series(model.curve_, "train"),
                "valid": _first_series(model.curve_, "valid"),
            }
        }
    return {}


def macro_f1_checkpoints(
    model: models.HierarchicalModel,
    X_val: Any,
    y_val: np.ndarray,
    step: int = 10,
) -> list[list[float]]:
    """Macro-F1 de familia en validación en puntos de control de iteración."""
    estimator = model.family_estimator
    if not isinstance(estimator, lightgbm.LGBMClassifier) or X_val is None:
        return []
    best = int(getattr(estimator, "best_iteration_", 0) or estimator.n_estimators)
    iterations = sorted(set(list(range(step, best + 1, step)) + [best]))
    labels = sorted({int(v) for v in y_val})
    points: list[list[float]] = []
    for iteration in iterations:
        proba = estimator.predict_proba(X_val, num_iteration=iteration)
        pred = np.asarray(estimator.classes_, dtype=int)[np.argmax(proba, axis=1)]
        score = f1_score(y_val, pred, labels=labels, average="macro", zero_division=0)
        points.append([int(iteration), float(score)])
    return points


def fit_candidate(
    candidate: Candidate,
    ds: Dataset,
    train_idx: Sequence[int],
    valid_idx: Sequence[int] | None = None,
    record_train_curve: bool = False,
    macro_f1_step: int = 10,
    blocks: Iterable[str] = features.ALL_BLOCKS,
) -> TrainOutcome:
    """Ajusta el ``FeatureSpec`` y el modelo SOLO con las filas de entrenamiento."""
    train_idx = np.asarray(train_idx, dtype=int)
    valid_idx = np.asarray(valid_idx, dtype=int) if valid_idx is not None else np.empty(0, dtype=int)
    started = time.perf_counter()
    spec = features.FeatureSpec(blocks=tuple(blocks), catalogs=ds.catalogs).fit(ds.inputs.iloc[train_idx])
    has_valid = len(valid_idx) > 0
    if candidate.kind == "nn_lstm":
        # M3 no consume la matriz dispersa: tokeniza las 65 columnas de códigos
        # con un vocabulario ajustado solo con las filas de entrenamiento.
        input_spec: Any = nn.CodeTokenizer().fit(ds.inputs.iloc[train_idx])
        X_train = input_spec.transform(ds.inputs.iloc[train_idx])
        X_val = input_spec.transform(ds.inputs.iloc[valid_idx]) if has_valid else None
    else:
        input_spec = spec
        X_train = spec.transform(ds.inputs.iloc[train_idx])
        X_val = spec.transform(ds.inputs.iloc[valid_idx]) if has_valid else None

    model = build_model(candidate, ds, spec=spec, input_spec=input_spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if candidate.kind in HIERARCHICAL_KINDS:
            model.fit(
                X_train,
                ds.family_idx[train_idx],
                ds.severity_idx[train_idx],
                X_val=X_val,
                family_val=ds.family_idx[valid_idx] if has_valid else None,
                severity_val=ds.severity_idx[valid_idx] if has_valid else None,
                early_stopping_rounds=candidate.early_stopping_rounds,
                record_train_curve=record_train_curve,
            )
        else:
            model.fit(
                X_train,
                ds.grd_idx[train_idx],
                X_val=X_val,
                grd_val=ds.grd_idx[valid_idx] if has_valid else None,
                early_stopping_rounds=candidate.early_stopping_rounds,
                record_train_curve=record_train_curve,
            )
    seconds = time.perf_counter() - started
    macro_curve: list[list[float]] = []
    if has_valid and candidate.kind == "hierarchical" and candidate.estimator == "lgbm":
        macro_curve = macro_f1_checkpoints(model, X_val, ds.family_idx[valid_idx], step=macro_f1_step)
    elif has_valid and candidate.kind in NN_KINDS:
        macro_curve = [list(point) for point in (getattr(model, "macro_f1_curve_", []) or [])]
    return TrainOutcome(
        name=candidate.name,
        model=model,
        spec=spec,
        seconds=float(seconds),
        best_iterations=dict(model.best_iterations_),
        curves=extract_curves(model),
        macro_f1_curve=macro_curve,
        n_features=int(spec.n_features_out_),
        n_train=int(len(train_idx)),
        n_valid=int(len(valid_idx)),
        unseen_valid_rows=dict(getattr(model, "unseen_valid_rows_", {}) or {}),
        input_spec=input_spec,
    )


def evaluate_model(
    outcome: TrainOutcome,
    ds: Dataset,
    idx: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Métricas completas de un modelo entrenado sobre las filas ``idx``."""
    idx = np.asarray(idx, dtype=int)
    X = outcome.input_spec.transform(ds.inputs.iloc[idx])
    started = time.perf_counter()
    pred = outcome.model.predict_all(X, family_true_idx=ds.family_idx[idx])
    seconds = time.perf_counter() - started
    block = metrics.score(
        ds.grd[idx],
        pred["grd_pred"],
        family_true=ds.family[idx],
        family_pred=pred["family_pred"],
        family_top3=pred["family_top3"],
        family_top5=pred["family_top5"],
        severity_true=ds.severity[idx],
        severity_pred=pred["severity_pred"],
        severity_cascade=pred["sev_cascade"],
        severity_oracle=pred["sev_oracle"],
        severity_marginal=pred["sev_marginal"],
        grd_top3=pred["grd_top3"],
        weight_map=ds.weight_map,
    )
    block["predict_seconds"] = float(seconds)
    return block, pred


def merged_comparison_table(doc: Mapping[str, Any], splits: Sequence[str]) -> pd.DataFrame:
    """Tabla comparativa (una fila por modelo) con las métricas de varios splits."""
    table: pd.DataFrame | None = None
    for split in splits:
        part = evaluate.comparison_table(doc, split=split)
        if table is None:
            table = part
        else:
            table = table.merge(part.drop(columns=["description"]), on="model", how="outer")
    assert table is not None
    return table


def example_prediction(
    ds: Dataset,
    outcome: TrainOutcome,
    pred: Mapping[str, Any],
    idx: Sequence[int],
    position: int = 0,
) -> dict[str, Any]:
    """Una fila real de test: entrada resumida, verdad y predicción."""
    idx = np.asarray(idx, dtype=int)
    row = int(idx[position])
    inputs = ds.inputs.iloc[[row]]
    diag_codes = [c for c in (data.split_code(v) for v in inputs[data.DIAG_COLUMNS].iloc[0]) if c]
    proced_codes = [c for c in (data.split_code(v) for v in inputs[data.PROCED_COLUMNS].iloc[0]) if c]
    irgrd = ds.catalogs["irgrd"]
    true_grd = str(ds.grd[row])
    pred_grd = str(pred["grd_pred"][position])
    return {
        "row_index": row,
        "fold": int(ds.folds[row]),
        "input": {
            "age": int(data.parse_demographics(inputs)["age"].iat[0]),
            "sex": str(data.parse_demographics(inputs)["sex"].iat[0]),
            "n_diag": len(diag_codes),
            "diag_codes": diag_codes,
            "n_proced": len(proced_codes),
            "proced_codes": proced_codes,
        },
        "truth": {
            "grd": true_grd,
            "grd_desc": irgrd[true_grd]["descripcion"],
            "family": true_grd[:5],
            "severity": int(true_grd[5]),
        },
        "prediction": {
            "model": outcome.name,
            "family": str(pred["family_pred"][position]),
            "family_prob": float(pred["family_prob"][position]),
            "severity": int(pred["severity_pred"][position]),
            "severity_prob": float(pred["severity_prob"][position]),
            "grd": pred_grd,
            "grd_desc": irgrd[pred_grd]["descripcion"],
            "grd_prob": float(pred["grd_prob"][position]),
            "family_top5": [str(f) for f in pred["family_top5"][position]],
            "grd_top3": [str(g) for g in pred["grd_top3"][position]],
        },
    }


# --------------------------------------------------------------------------- #
# Modo --quick
# --------------------------------------------------------------------------- #
def _splits_summary(ds: Dataset, train_idx: np.ndarray, valid_idx: np.ndarray, test_idx: np.ndarray) -> dict[str, Any]:
    return {
        "train_folds": [int(f) for f in np.unique(ds.folds[train_idx])],
        "valid_folds": [int(f) for f in np.unique(ds.folds[valid_idx])],
        "test_folds": [int(f) for f in np.unique(ds.folds[test_idx])],
        "n_train": int(len(train_idx)),
        "n_valid": int(len(valid_idx)),
        "n_test": int(len(test_idx)),
    }


def _run_one(
    candidate: Candidate,
    ds: Dataset,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_idx: np.ndarray,
    record_train_curve: bool,
    logger: logging.Logger,
) -> tuple[TrainOutcome, dict[str, Any], dict[str, Any]]:
    outcome = fit_candidate(candidate, ds, train_idx, valid_idx, record_train_curve=record_train_curve)
    logger.info(
        f"{candidate.name}: entrenado en {outcome.seconds:.1f}s",
        extra={"fields": {"candidate": candidate.name, "seconds": round(outcome.seconds, 2), "best_iterations": outcome.best_iterations, "n_features": outcome.n_features, "unseen_valid_rows": outcome.unseen_valid_rows}},
    )
    valid_block, _ = evaluate_model(outcome, ds, valid_idx)
    test_block, test_pred = evaluate_model(outcome, ds, test_idx)
    logger.info(
        f"{candidate.name}: test fold 0",
        extra={
            "fields": {
                "candidate": candidate.name,
                "family_macro_f1": round(test_block["family"]["macro_f1"], 4),
                "severity_cascade_macro_f1": round(test_block["severity_cascade"]["macro_f1"], 4),
                "exact_accuracy": round(test_block["combined"]["exact_accuracy"], 4),
                "weight_mae": round(test_block["weight_mae"], 4),
            }
        },
    )
    return outcome, valid_block, {"test": test_block, "pred": test_pred}


def run_quick(
    n_estimators: int = 300,
    budget_minutes: float = 10.0,
    with_c1: str = "auto",
    device: str = "auto",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Entrena B0, B1, B2 y M1 (y C1 si cabe) y escribe los artefactos ``quick``.

    Los candidatos neuronales (M2, M3) **no** se entrenan en el modo ``--quick``:
    ese modo evalúa también el fold 0 de test, que el protocolo reserva para la
    evaluación de cierre de la corrida ``--cv`` (ADR 0002).
    """
    logger = logger or setup_logging("grd.train.quick", "02_train_quick")
    started = time.perf_counter()
    ds = load_dataset()
    save_splits(ds)
    train_idx = ds.fold_idx(*QUICK_TRAIN_FOLDS)
    valid_idx = ds.fold_idx(QUICK_VALID_FOLD)
    test_idx = ds.fold_idx(TEST_FOLD)
    logger.info(
        "particiones listas",
        extra={"fields": _splits_summary(ds, train_idx, valid_idx, test_idx)},
    )

    candidates = default_candidates(n_estimators, device=device)
    doc: dict[str, Any] = {
        "mode": "quick",
        "generated_at": now_iso(),
        "seed": SEED,
        "splits": _splits_summary(ds, train_idx, valid_idx, test_idx),
        "candidates": {},
        "notes": [],
    }
    outcomes: dict[str, TrainOutcome] = {}
    example: dict[str, Any] | None = None
    m1_test_pred: dict[str, Any] | None = None

    def register(name: str, outcome: TrainOutcome, valid_block: dict[str, Any], payload: dict[str, Any]) -> None:
        doc["candidates"][name] = {
            "description": candidates[name].description,
            "config": candidates[name].as_dict(),
            "n_features": outcome.n_features,
            "best_iterations": outcome.best_iterations,
            "unseen_valid_rows": outcome.unseen_valid_rows,
            "seconds": {
                "fit": outcome.seconds,
                "valid": valid_block["predict_seconds"],
                "test": payload["test"]["predict_seconds"],
            },
            "valid": valid_block,
            "test": payload["test"],
        }
        outcomes[name] = outcome

    for name in ("B0", "B1", "B2", "M1"):
        outcome, valid_block, payload = _run_one(
            candidates[name], ds, train_idx, valid_idx, test_idx, name == "M1", logger
        )
        register(name, outcome, valid_block, payload)
        if name == "M1":
            m1_test_pred = payload["pred"]
            example = example_prediction(ds, outcome, payload["pred"], test_idx, position=0)
        _write_quick_artifacts(doc, outcomes, example)

    elapsed = time.perf_counter() - started
    include_c1 = with_c1 == "yes" or (with_c1 == "auto" and elapsed < budget_minutes * 60 * 0.5)
    if include_c1:
        outcome, valid_block, payload = _run_one(
            candidates["C1"], ds, train_idx, valid_idx, test_idx, False, logger
        )
        register("C1", outcome, valid_block, payload)
    else:
        doc["notes"].append(
            f"C1 omitido en --quick por presupuesto ({elapsed/60:.1f} min transcurridos de {budget_minutes:.0f})."
        )
    doc["elapsed_seconds"] = float(time.perf_counter() - started)
    _write_quick_artifacts(doc, outcomes, example)
    update_manifest(
        "quick",
        {
            "command": "scripts/02_train.py --quick",
            "splits": doc["splits"],
            "candidates": {name: entry["config"] for name, entry in doc["candidates"].items()},
            "elapsed_seconds": doc["elapsed_seconds"],
            "test_exact_accuracy": {name: entry["test"]["combined"]["exact_accuracy"] for name, entry in doc["candidates"].items()},
            "budget_decisions": doc["notes"],
        },
    )
    logger.info("quick terminado", extra={"fields": {"elapsed_seconds": round(doc["elapsed_seconds"], 1), "candidates": list(doc["candidates"])}})
    return doc


def _write_quick_artifacts(
    doc: dict[str, Any],
    outcomes: Mapping[str, TrainOutcome],
    example: dict[str, Any] | None,
) -> None:
    """Escribe métricas, tabla, figuras y ejemplo de predicción del modo quick."""
    best = max(
        doc["candidates"],
        key=lambda name: (doc["candidates"][name]["test"]["combined"]["exact_accuracy"], name == "M1"),
    )
    doc["best_model"] = best
    write_json(RESULTS_DIR / "metrics_quick.json", doc)
    table = merged_comparison_table(doc, ("valid", "test"))
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "quick_model_comparison.csv", index=False)

    if "M1" in outcomes:
        run = dict(outcomes["M1"].curves)
        run["macro_f1_family_valid"] = outcomes["M1"].macro_f1_curve
        evaluate.plot_learning_curves(
            {"M1 (quick)": run},
            FIGURES_DIR / "learning_curves_quick.png",
            "Curvas de aprendizaje — M1 (quick: folds 1–3 → fold 4)",
        )
    confusion = doc["candidates"][best]["test"]["severity_cascade"]["confusion"]
    evaluate.plot_confusion_severity(
        confusion,
        FIGURES_DIR / "confusion_severity_quick.png",
        f"Matriz de confusión de severidad — {best} (test, fold 0)",
    )
    if example is not None:
        # Archivo propio de la corrida --quick: no debe sobrescribir el ejemplo del
        # modelo final (``example_prediction.json``), que produce la corrida --cv.
        write_json(RESULTS_DIR / "example_prediction_quick.json", example)


# --------------------------------------------------------------------------- #
# Modo --cv
# --------------------------------------------------------------------------- #
def timing_probe(
    ds: Dataset,
    train_idx: Sequence[int],
    valid_idx: Sequence[int],
    family_iterations: int = 10,
    flat_iterations: int = 3,
    logistic_max_iter: int = B1_MAX_ITER,
) -> dict[str, float]:
    """Mide el costo por iteración de los candidatos (10 iteraciones de la familia)."""
    train_idx = np.asarray(train_idx, dtype=int)
    valid_idx = np.asarray(valid_idx, dtype=int)
    spec = features.FeatureSpec(catalogs=ds.catalogs).fit(ds.inputs.iloc[train_idx])
    X = spec.transform(ds.inputs.iloc[train_idx])

    started = time.perf_counter()
    family = models.make_lgbm(n_estimators=family_iterations)
    family.fit(X, ds.family_idx[train_idx])
    family_spi = (time.perf_counter() - started) / family_iterations

    started = time.perf_counter()
    flat = models.make_lgbm(n_estimators=flat_iterations)
    flat.fit(X, ds.grd_idx[train_idx])
    flat_spi = (time.perf_counter() - started) / flat_iterations

    started = time.perf_counter()
    logistic = models.make_logistic(ds.grd_codes, max_iter=logistic_max_iter)
    logistic.fit(X, ds.grd_idx[train_idx])
    logistic_seconds = time.perf_counter() - started

    started = time.perf_counter()
    severity = models.make_lgbm(n_estimators=family_iterations)
    severity.fit(
        models.augment_with_family(X, ds.family_idx[train_idx], len(ds.families)),
        ds.severity_idx[train_idx],
    )
    severity_spi = (time.perf_counter() - started) / family_iterations
    return {
        "family_seconds_per_iter": float(family_spi),
        "flat_seconds_per_iter": float(flat_spi),
        "severity_seconds_per_iter": float(severity_spi),
        "logistic_seconds_per_fit": float(logistic_seconds),
        "n_features": float(spec.n_features_out_),
        "n_train": float(len(train_idx)),
    }


def plan_budget(
    probe: Mapping[str, float],
    n_estimators: int,
    budget_seconds: float,
) -> dict[str, Any]:
    """Estima el costo total y decide recortes si no cabe en el presupuesto."""
    overhead = 25.0
    fam = probe["family_seconds_per_iter"] * n_estimators + overhead
    sev = probe["severity_seconds_per_iter"] * n_estimators + overhead
    flat = probe["flat_seconds_per_iter"] * n_estimators + overhead
    b1 = probe["logistic_seconds_per_fit"] + overhead
    decisions: list[str] = []
    plan = {
        "n_estimators": int(n_estimators),
        "learning_rate": None,
        "include_c1_cv": True,
        "include_b1_cv": True,
    }

    def total() -> float:
        search = len(FAMILY_GRID) * fam + len(SEVERITY_GRID) * sev
        m1_cv = len(DEV_FOLDS) * fam
        c1_cv = len(DEV_FOLDS) * flat if plan["include_c1_cv"] else 0.0
        b1_cv = len(DEV_FOLDS) * b1 if plan["include_b1_cv"] else 0.0
        finals = fam + sev + flat + b1 + overhead
        return float(search + m1_cv + c1_cv + b1_cv + finals)

    estimated = total()
    if estimated > budget_seconds:
        plan["include_c1_cv"] = False
        decisions.append(
            f"C1 sin CV de 4 folds: la estimación ({estimated/60:.1f} min) excede el presupuesto "
            f"({budget_seconds/60:.0f} min); C1 se evalúa solo en el reentrenamiento final."
        )
        estimated = total()
    if estimated > budget_seconds:
        scale = max(0.3, budget_seconds / estimated * 0.9)
        plan["n_estimators"] = max(100, int(n_estimators * scale))
        plan["learning_rate"] = 0.2
        fam = probe["family_seconds_per_iter"] * plan["n_estimators"] + overhead
        sev = probe["severity_seconds_per_iter"] * plan["n_estimators"] + overhead
        flat = probe["flat_seconds_per_iter"] * plan["n_estimators"] + overhead
        decisions.append(
            f"n_estimators reducido a {plan['n_estimators']} y learning_rate subido a 0.2 "
            f"(estimación {estimated/60:.1f} min > {budget_seconds/60:.0f} min)."
        )
        estimated = total()
    if estimated > budget_seconds:
        plan["include_b1_cv"] = False
        decisions.append("B1 sin CV de 4 folds por presupuesto; se evalúa solo en el reentrenamiento final.")
        estimated = total()
    plan["estimated_seconds"] = estimated
    plan["budget_seconds"] = float(budget_seconds)
    plan["decisions"] = decisions
    return plan


def fit_severity_only(
    ds: Dataset,
    spec: features.FeatureSpec,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    severity_params: Mapping[str, Any],
    early_stopping_rounds: int,
) -> dict[str, Any]:
    """Entrena solo el nivel de severidad (para la búsqueda de su configuración)."""
    X_train = spec.transform(ds.inputs.iloc[train_idx])
    X_val = spec.transform(ds.inputs.iloc[valid_idx])
    n_families = len(ds.families)
    X_sev = models.augment_with_family(X_train, ds.family_idx[train_idx], n_families)
    X_sev_val = models.augment_with_family(X_val, ds.family_idx[valid_idx], n_families)
    X_sev_eval, severity_eval, _ = models.drop_unseen_labels(
        X_sev_val, ds.severity_idx[valid_idx], np.unique(ds.severity_idx[train_idx])
    )
    estimator = models.make_lgbm(**dict(severity_params))
    started = time.perf_counter()
    estimator.fit(
        X_sev,
        ds.severity_idx[train_idx],
        **models.lgbm_fit_kwargs(estimator, X_sev_eval, severity_eval, early_stopping_rounds),
    )
    seconds = time.perf_counter() - started
    pred = estimator.predict(X_sev_val)
    evals = getattr(estimator, "evals_result_", {}) or {}
    logloss = _first_series(evals, "valid")
    return {
        "severity_macro_f1": float(
            f1_score(ds.severity_idx[valid_idx], pred, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "valid_logloss": float(min(logloss)) if logloss else float("nan"),
        "best_iteration": int(getattr(estimator, "best_iteration_", 0) or estimator.n_estimators),
        "seconds": float(seconds),
    }


def _choose(rows: list[dict[str, Any]], f1_key: str) -> dict[str, Any]:
    """Mejor configuración: macro-F1 de validación y, en empate, menor logloss."""
    return max(rows, key=lambda row: (round(row[f1_key], 6), -row["valid_logloss"]))


def summarize_cv(folds_metrics: Sequence[Mapping[str, Any]], oof_block: Mapping[str, Any]) -> dict[str, Any]:
    """Media ± sd por fold de las métricas clave y bloque OOF agrupado."""
    paths = (
        ("family", "accuracy"),
        ("family", "macro_f1"),
        ("severity_cascade", "macro_f1"),
        ("combined", "exact_accuracy"),
        ("combined", "macro_f1"),
    )
    mean: dict[str, float] = {}
    sd: dict[str, float] = {}
    for level, key in paths:
        values = [float(block[level][key]) for block in folds_metrics]
        mean[f"{level}_{key}"] = float(np.mean(values))
        sd[f"{level}_{key}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {
        "folds": [dict(block) for block in folds_metrics],
        "mean": mean,
        "sd": sd,
        "oof": dict(oof_block),
        "n_folds": len(folds_metrics),
    }


def _oof_score(ds: Dataset, dev_idx: np.ndarray, pooled: Mapping[str, Any]) -> dict[str, Any]:
    return metrics.score(
        ds.grd[dev_idx],
        pooled["grd_pred"],
        family_true=ds.family[dev_idx],
        family_pred=pooled["family_pred"],
        family_top3=pooled["family_top3"],
        family_top5=pooled["family_top5"],
        severity_true=ds.severity[dev_idx],
        severity_pred=pooled["severity_pred"],
        severity_cascade=pooled["sev_cascade"],
        severity_oracle=pooled["sev_oracle"],
        severity_marginal=pooled["sev_marginal"],
        grd_top3=pooled["grd_top3"],
        weight_map=ds.weight_map,
    )


def rank_candidates(candidates: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ranking de candidatos por el criterio del ADR 0003 sobre los folds 1-4.

    El ranking se calcula con las métricas de **validación cruzada del
    desarrollo** (media de los folds 1–4): el fold 0 (test) no interviene en
    la elección del modelo final. El fold 0 se usa una sola vez, al final,
    para reportar el desempeño del modelo ya elegido.

    Cada candidato se ordena por la suma de exact-match del GRD, macro-F1
    combinado y macro-F1 de severidad (cascada). Los tres términos están en
    [0, 1], de modo que la suma es comparable entre candidatos; el desempate
    es el exact-match y, a igualdad, el nombre del modelo. Un candidato sin
    métricas de CV no se puede ordenar con el protocolo y queda fuera del
    ranking.
    """
    rows: list[dict[str, Any]] = []
    for name, entry in candidates.items():
        mean = ((entry.get("cv") or {}).get("mean") or {})
        if not mean:
            continue
        exact = float(mean["combined_exact_accuracy"])
        combined = float(mean["combined_macro_f1"])
        severity = float(mean["severity_cascade_macro_f1"])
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


def build_final_metadata(
    outcome: TrainOutcome,
    final_candidate: Candidate,
    candidate: Candidate,
    ds: Dataset,
    test_block: Mapping[str, Any],
    tracked: Mapping[str, Any],
    chosen_family_params: Mapping[str, Any],
    chosen_severity_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Metadatos del bundle publicado (misma forma para M1 y para los neuronales)."""
    feature_names = list(outcome.input_spec.feature_names)
    is_nn = isinstance(outcome.model, nn.NeuralHierarchicalModel)
    features_block: dict[str, Any] = {
        "blocks": list(outcome.spec.blocks),
        "n_features": outcome.n_features,
        "feature_names_sha1": hashlib.sha1("\n".join(feature_names).encode("utf-8")).hexdigest(),
    }
    if final_candidate.kind == "nn_lstm":
        features_block["blocks"] = "tokens:Diag01..35+Proced01..30"
        features_block["tokenizer"] = "grd.nn.CodeTokenizer (vocabulario ajustado solo con train)"
    model_block: dict[str, Any] = {
        "name": final_candidate.name,
        "description": candidate.description,
        "kind": final_candidate.kind,
        "top_k": outcome.model.top_k,
        "n_families": len(outcome.model.families),
        "severities": list(outcome.model.severities),
        "n_valid_pairs": len(outcome.model.valid_pairs),
    }
    if is_nn:
        model_block["params"] = dict(final_candidate.params)
        model_block["architecture"] = outcome.model.describe()
    else:
        model_block["family_params"] = dict(chosen_family_params)
        model_block["severity_params"] = dict(chosen_severity_params)
        model_block["family_n_estimators"] = final_candidate.family_params.get("n_estimators")
        model_block["severity_n_estimators"] = final_candidate.severity_params.get("n_estimators")
    return {
        "project": "MSI608 Proyecto 1 — Predicción del GRD",
        "created_at": now_iso(),
        "environment": environment_info(),
        "splits": {
            "method": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) sobre family",
            "train_folds": list(DEV_FOLDS),
            "test_fold": TEST_FOLD,
            "n_train": int(len(ds.fold_idx(*DEV_FOLDS))),
            "n_test": int(len(ds.fold_idx(TEST_FOLD))),
            "splits_file": str(SPLITS_PATH.relative_to(config.REPO_ROOT)),
        },
        "features": features_block,
        "model": model_block,
        "best_iterations": {
            "family": outcome.best_iterations["family"],
            "severity": outcome.best_iterations["severity"],
            "cv_family_folds": tracked.get("family"),
            "cv_severity_folds": tracked.get("severity"),
        },
        "test_metrics": dict(test_block),
        "reproduce": [
            "python scripts/02_train.py --cv",
            "python scripts/03_evaluate.py",
            "python scripts/04_figures.py",
        ],
    }


def _write_nn_learning_figures(nn_curves_by_fold: Mapping[str, Any], logger: logging.Logger) -> list[str]:
    """Figuras de curvas de entrenamiento de los candidatos neuronales (M2 y M3)."""
    written: list[str] = []
    titles = {
        "M2": "Curvas de entrenamiento — M2 (MLP jerárquico, CV de 4 folds; eje x = época)",
        "M3": "Curvas de entrenamiento — M3 (LSTM del curso corregido, CV de 4 folds; eje x = época)",
    }
    for name, runs in nn_curves_by_fold.items():
        if not runs:
            continue
        path = FIGURES_DIR / f"learning_curves_{name.lower()}.png"
        evaluate.plot_learning_curves(
            {f"fold {fold}": run for fold, run in runs.items()},
            path,
            titles.get(name, f"Curvas de entrenamiento — {name}"),
        )
        written.append(str(path))
        logger.info("curvas neuronales", extra={"fields": {"candidate": name, "path": str(path)}})
    return written


def run_cv(
    n_estimators: int = 300,
    budget_minutes: float = 90.0,
    early_stopping_rounds: int = 30,
    refit_full: bool = False,
    device: str = "auto",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Búsqueda reducida + CV de 4 folds + reentrenamiento final y evaluación en test."""
    logger = logger or setup_logging("grd.train.cv", "02_train_cv")
    started = time.perf_counter()
    budget_seconds = budget_minutes * 60.0
    ds = load_dataset()
    save_splits(ds)
    dev_idx = ds.fold_idx(*DEV_FOLDS)
    test_idx = ds.fold_idx(TEST_FOLD)
    search_train = ds.fold_idx(*QUICK_TRAIN_FOLDS)
    search_valid = ds.fold_idx(QUICK_VALID_FOLD)

    probe = timing_probe(ds, search_train, search_valid)
    logger.info("sondeo de costo", extra={"fields": {k: round(v, 4) for k, v in probe.items()}})
    plan = plan_budget(probe, n_estimators, budget_seconds)
    logger.info("plan de presupuesto", extra={"fields": {"estimated_minutes": round(plan["estimated_seconds"] / 60, 1), "decisions": plan["decisions"], "n_estimators": plan["n_estimators"]}})

    n_est = plan["n_estimators"]
    lr_override = {"learning_rate": plan["learning_rate"]} if plan["learning_rate"] else {}
    candidates = default_candidates(n_est, early_stopping_rounds, device=device)

    # --- búsqueda reducida (solo desarrollo: folds 1-3 → fold 4) ---------------- #
    family_rows: list[dict[str, Any]] = []
    for cfg in FAMILY_GRID:
        params = {"n_estimators": n_est, **lr_override, **cfg}
        candidate = Candidate("M1-familia", "hierarchical", "lgbm", "búsqueda de familia", family_params=params, severity_params={"n_estimators": n_est}, early_stopping_rounds=early_stopping_rounds)
        outcome = fit_candidate(candidate, ds, search_train, search_valid, record_train_curve=False)
        block, _ = evaluate_model(outcome, ds, search_valid)
        logloss = outcome.curves["family"]["valid"]
        row = {
            "config": cfg,
            "family_macro_f1": float(block["family"]["macro_f1"]),
            "valid_logloss": float(min(logloss)) if logloss else float("nan"),
            "best_iteration": outcome.best_iterations["family"],
            "seconds": outcome.seconds,
        }
        family_rows.append(row)
        logger.info("búsqueda familia", extra={"fields": row})
    best_family = _choose(family_rows, "family_macro_f1")

    search_spec = features.FeatureSpec(catalogs=ds.catalogs).fit(ds.inputs.iloc[search_train])
    severity_rows: list[dict[str, Any]] = []
    for cfg in SEVERITY_GRID:
        params = {"n_estimators": n_est, **lr_override, **cfg}
        row = {"config": cfg, **fit_severity_only(ds, search_spec, search_train, search_valid, params, early_stopping_rounds)}
        severity_rows.append(row)
        logger.info("búsqueda severidad", extra={"fields": row})
    best_severity = _choose(severity_rows, "severity_macro_f1")

    chosen_family_params = {"n_estimators": n_est, **lr_override, **best_family["config"]}
    chosen_severity_params = {"n_estimators": n_est, **lr_override, **best_severity["config"]}
    candidates["M1"] = Candidate(
        "M1",
        "hierarchical",
        "lgbm",
        "LightGBM jerárquico encadenado: familia (210) + severidad (3) con one-hot de familia",
        family_params=chosen_family_params,
        severity_params=chosen_severity_params,
        early_stopping_rounds=early_stopping_rounds,
    )

    # --- CV de 4 folds (1-4) con la configuración elegida ----------------------- #
    doc: dict[str, Any] = {
        "mode": "cv",
        "generated_at": now_iso(),
        "seed": SEED,
        "splits": _splits_summary(ds, dev_idx, np.empty(0, dtype=int), test_idx),
        "protocol": {
            "search": "folds 1-3 → fold 4 (solo desarrollo); macro-F1 de validación, desempate logloss",
            "cv": "4 folds rotando sobre los folds 1-4; métricas OOF agrupadas",
            "test": "reentrenamiento en folds 1-4 con best_iteration = mediana de los folds; evaluación en fold 0",
            "early_stopping_rounds": early_stopping_rounds,
        },
        "probe": probe,
        "budget": plan,
        "search": {
            "family": family_rows,
            "severity": severity_rows,
            "chosen": {"family": best_family, "severity": best_severity},
        },
        "candidates": {},
        "notes": list(plan["decisions"]),
    }
    curves_by_fold: dict[str, Any] = {}
    nn_curves_by_fold: dict[str, Any] = {}
    # M1 primero: es el modelo de referencia y no debe perderse si el presupuesto
    # se agota; después, los candidatos neuronales (M2 y M3).
    cv_order = ["M1", "M2", "M3"]
    if plan["include_b1_cv"]:
        cv_order.append("B1")
    if plan["include_c1_cv"]:
        cv_order.append("C1")
    cv_order += ["B0", "B2"]

    best_iterations: dict[str, dict[str, list[int | None]]] = {}
    for name in cv_order:
        candidate = candidates[name]
        folds_metrics: list[dict[str, Any]] = []
        pooled: dict[str, list[Any]] = {}
        order: list[np.ndarray] = []
        iterations: dict[str, list[int | None]] = {"family": [], "severity": [], "flat": []}
        fit_seconds = 0.0
        for valid_fold in DEV_FOLDS:
            remaining = budget_seconds - (time.perf_counter() - started)
            if name != "M1" and remaining < 120:
                doc["notes"].append(f"{name}: CV interrumpida por presupuesto antes del fold {valid_fold}.")
                logger.warning("presupuesto agotado", extra={"fields": {"candidate": name, "fold": valid_fold}})
                break
            train_idx = ds.fold_idx(*[f for f in DEV_FOLDS if f != valid_fold])
            valid_idx = ds.fold_idx(valid_fold)
            outcome = fit_candidate(candidate, ds, train_idx, valid_idx, record_train_curve=False)
            block, pred = evaluate_model(outcome, ds, valid_idx)
            block["fold"] = int(valid_fold)
            folds_metrics.append(block)
            order.append(valid_idx)
            fit_seconds += outcome.seconds
            for level in ("family", "severity", "flat"):
                iterations[level].append(outcome.best_iterations.get(level))
            for key, value in pred.items():
                if value is None:
                    continue
                pooled.setdefault(key, []).append(np.asarray(value, dtype=object))
            if name == "M1":
                run = dict(outcome.curves)
                run["macro_f1_family_valid"] = outcome.macro_f1_curve
                run["best_iterations"] = outcome.best_iterations
                curves_by_fold[str(valid_fold)] = run
            elif candidate.kind in NN_KINDS:
                run = dict(outcome.curves)
                run["macro_f1_family_valid"] = outcome.macro_f1_curve
                run["best_iterations"] = outcome.best_iterations
                run["device"] = str(getattr(outcome.model, "device_", "cpu"))
                nn_curves_by_fold.setdefault(name, {})[str(valid_fold)] = run
            logger.info(
                f"{name} fold {valid_fold}",
                extra={
                    "fields": {
                        "candidate": name,
                        "fold": valid_fold,
                        "seconds": round(outcome.seconds, 1),
                        "exact_accuracy": round(block["combined"]["exact_accuracy"], 4),
                        "family_macro_f1": round(block["family"]["macro_f1"], 4),
                        "device": str(getattr(outcome.model, "device_", "")) or None,
                        "best_epochs": outcome.best_iterations.get("family"),
                    }
                },
            )
        best_iterations[name] = iterations
        if not folds_metrics:
            continue
        idx_concat = np.concatenate(order)
        pooled_arrays = {key: np.concatenate(values) for key, values in pooled.items()}
        pooled_arrays["sev_oracle"] = (
            np.concatenate(pooled["sev_oracle"]) if pooled.get("sev_oracle") else None
        )
        oof_block = _oof_score(ds, idx_concat, pooled_arrays)
        doc["candidates"][name] = {
            "description": candidate.description,
            "config": candidate.as_dict(),
            "best_iterations": iterations,
            "seconds": {"cv_fit": float(fit_seconds)},
            "cv": summarize_cv(folds_metrics, oof_block),
        }
        logger.info(
            f"{name} OOF",
            extra={"fields": {"candidate": name, "oof_family_macro_f1": round(oof_block["family"]["macro_f1"], 4), "oof_exact_accuracy": round(oof_block["combined"]["exact_accuracy"], 4)}},
        )

    # --- selección del modelo final (criterio del ADR 0003, folds 1-4) --------- #
    # La decisión se toma ANTES de tocar el fold 0: el ranking usa las métricas
    # de validación cruzada del desarrollo (folds 1-4). El fold 0 (test) se usa
    # una sola vez, al final, para reportar el desempeño del modelo ya elegido.
    ranking = rank_candidates(doc["candidates"])
    doc["selection"] = {"rule": SELECTION_RULE, "source": SELECTION_SOURCE, "ranking": ranking}
    winner = ranking[0]["model"] if ranking else "M1"
    logger.info(
        "selección del modelo final",
        extra={"fields": {"winner": winner, "source": SELECTION_SOURCE, "ranking": [{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in ranking]}},
    )

    # --- reentrenamiento final en folds 1-4 y evaluación en test (fold 0) ------- #
    # Los bloques de test de cada candidato alimentan la tabla comparativa
    # publicada: son **informe**, no criterio (la elección ya se hizo arriba).
    final_candidates: dict[str, Candidate] = {}
    final_names = list(doc["candidates"]) + [n for n in ("C1", "B1") if n not in doc["candidates"]]
    for name in final_names:
        candidate = candidates[name]
        tracked = best_iterations.get(name, {})
        family_iter = [int(i) for i in tracked.get("family", []) if i]
        severity_iter = [int(i) for i in tracked.get("severity", []) if i]
        flat_iter = [int(i) for i in tracked.get("flat", []) if i]
        if name == "M1" and family_iter and severity_iter:
            final = Candidate(
                name,
                candidate.kind,
                candidate.estimator,
                candidate.description,
                family_params={**candidate.family_params, "n_estimators": int(np.median(family_iter))},
                severity_params={**candidate.severity_params, "n_estimators": int(np.median(severity_iter))},
                early_stopping_rounds=None,
            )
        elif name == "C1" and flat_iter:
            final = Candidate(
                name,
                candidate.kind,
                candidate.estimator,
                candidate.description,
                params={**candidate.params, "n_estimators": int(np.median(flat_iter))},
                early_stopping_rounds=None,
            )
        elif candidate.kind in NN_KINDS and family_iter:
            # Análogo neuronal de la mediana de mejores iteraciones de M1: el
            # reentrenamiento final usa la mediana de las épocas seleccionadas
            # por early stopping en los folds de desarrollo (sin early stopping).
            final = Candidate(
                name,
                candidate.kind,
                candidate.estimator,
                candidate.description,
                params={**candidate.params, "max_epochs": int(np.median(family_iter))},
                early_stopping_rounds=None,
            )
        else:
            final = Candidate(
                name,
                candidate.kind,
                candidate.estimator,
                candidate.description,
                params=candidate.params,
                family_params=candidate.family_params,
                severity_params=candidate.severity_params,
                early_stopping_rounds=None,
            )
        final_candidates[name] = final
        if name not in doc["candidates"]:
            doc["candidates"][name] = {
                "description": candidate.description,
                "config": candidate.as_dict(),
                "best_iterations": tracked,
                "seconds": {},
                "cv": None,
                "note": "sin CV de 4 folds por presupuesto; solo reentrenamiento final",
            }

    final_outcomes: dict[str, TrainOutcome] = {}
    final_preds: dict[str, dict[str, Any]] = {}
    for name, candidate in final_candidates.items():
        if name != "M1" and (time.perf_counter() - started) > budget_seconds:
            doc["notes"].append(f"{name}: sin reentrenamiento final por presupuesto.")
            continue
        outcome = fit_candidate(candidate, ds, dev_idx, record_train_curve=False)
        test_block, test_pred = evaluate_model(outcome, ds, test_idx)
        doc["candidates"][name]["final_config"] = candidate.as_dict()
        doc["candidates"][name]["best_iterations_final"] = outcome.best_iterations
        doc["candidates"][name]["seconds"]["final_fit"] = outcome.seconds
        doc["candidates"][name]["test"] = test_block
        logger.info(
            f"{name} test (fold 0)",
            extra={"fields": {"candidate": name, "seconds": round(outcome.seconds, 1), "family_macro_f1": round(test_block["family"]["macro_f1"], 4), "severity_cascade_macro_f1": round(test_block["severity_cascade"]["macro_f1"], 4), "exact_accuracy": round(test_block["combined"]["exact_accuracy"], 4), "combined_macro_f1": round(test_block["combined"]["macro_f1"], 4), "weight_mae": round(test_block["weight_mae"], 4), "device": str(getattr(outcome.model, "device_", "")) or None}},
        )
        final_outcomes[name] = outcome
        final_preds[name] = test_pred

    # --- publicación del modelo final (ya elegido por el ranking de CV) ------- #
    final_outcome: TrainOutcome | None = final_outcomes.get(winner)
    final_test_block: dict[str, Any] | None = doc["candidates"].get(winner, {}).get("test")
    if final_outcome is not None and final_test_block is not None:
        metadata = build_final_metadata(
            final_outcome,
            final_candidates[winner],
            candidates[winner],
            ds,
            final_test_block,
            best_iterations.get(winner, {}),
            chosen_family_params,
            chosen_severity_params,
        )
        bundle_spec = final_outcome.input_spec if final_candidates[winner].kind in NN_KINDS else final_outcome.spec
        models.save_bundle(BUNDLE_PATH, final_outcome.model, bundle_spec, metadata)
        write_json(METADATA_PATH, metadata)
        # Si el ganador no es M1, el artefacto de M1 se conserva (no se borra)
        # con otro nombre para que siga siendo reproducible y auditable.
        if winner != "M1" and "M1" in final_outcomes:
            m1_outcome = final_outcomes["M1"]
            m1_metadata = build_final_metadata(
                m1_outcome,
                final_candidates["M1"],
                candidates["M1"],
                ds,
                doc["candidates"]["M1"]["test"],
                best_iterations.get("M1", {}),
                chosen_family_params,
                chosen_severity_params,
            )
            models.save_bundle(LGBM_BUNDLE_PATH, m1_outcome.model, m1_outcome.spec, m1_metadata)
            write_json(LGBM_METADATA_PATH, m1_metadata)
            doc["notes"].append(
                f"M1 conservado en {LGBM_BUNDLE_PATH.name}; el modelo final es {winner}."
            )
        doc["final_model"] = {
            "name": winner,
            "bundle": str(BUNDLE_PATH.relative_to(config.REPO_ROOT)),
            "metadata": str(METADATA_PATH.relative_to(config.REPO_ROOT)),
            "best_iterations": final_outcome.best_iterations,
            "test": final_test_block,
            "selection_score": ranking[0]["selection_score"] if ranking else None,
            "retained_lgbm_bundle": str(LGBM_BUNDLE_PATH.relative_to(config.REPO_ROOT)) if winner != "M1" else None,
        }
        doc["example_prediction"] = example_prediction(ds, final_outcome, final_preds[winner], test_idx, position=0)
        write_json(LEARNING_CURVES_PATH, {"model": winner, "runs": curves_by_fold, "nn_runs": nn_curves_by_fold})
        write_json(RESULTS_DIR / "example_prediction.json", doc["example_prediction"])
        _write_nn_learning_figures(nn_curves_by_fold, logger)

    doc["elapsed_seconds"] = float(time.perf_counter() - started)
    write_json(RESULTS_DIR / "metrics.json", doc)
    update_manifest(
        "cv",
        {
            "command": "scripts/02_train.py --cv",
            "probe": probe,
            "budget": plan,
            "elapsed_seconds": doc["elapsed_seconds"],
            "device": device,
            "chosen": {"family": best_family["config"], "severity": best_severity["config"]},
            "selection": doc["selection"],
            "final_model": winner,
            "test_exact_accuracy": {name: entry["test"]["combined"]["exact_accuracy"] for name, entry in doc["candidates"].items() if "test" in entry},
            "budget_decisions": doc["notes"],
        },
    )
    logger.info("cv terminado", extra={"fields": {"elapsed_minutes": round(doc["elapsed_seconds"] / 60, 1)}})

    if refit_full and final_outcome is not None:
        refit_all(ds, final_candidates[winner], logger)
    return doc


def refit_all(ds: Dataset, candidate: Candidate, logger: logging.Logger) -> Path:
    """Reentrena M1 en el 100 % de las filas (despliegue; sin evaluación)."""
    outcome = fit_candidate(candidate, ds, np.arange(len(ds)), record_train_curve=False)
    path = FINAL_MODEL_DIR / "hierarchical_model_full.joblib"
    metadata = {
        "project": "MSI608 Proyecto 1 — Predicción del GRD",
        "created_at": now_iso(),
        "environment": environment_info(),
        "note": "Reentrenado en el 100 % de las filas (sin fold de test): solo para despliegue.",
        "n_train": int(len(ds)),
        "features": {"blocks": list(outcome.spec.blocks), "n_features": outcome.n_features},
        "model": {"family_params": candidate.family_params, "severity_params": candidate.severity_params, "top_k": outcome.model.top_k},
        "best_iterations": outcome.best_iterations,
    }
    models.save_bundle(path, outcome.model, outcome.spec, metadata)
    write_json(FINAL_MODEL_DIR / "metadata_full.json", metadata)
    logger.info("refit-full terminado", extra={"fields": {"path": str(path), "seconds": round(outcome.seconds, 1)}})
    return path
