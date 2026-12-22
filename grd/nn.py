"""Modelos neuronales del proyecto «Predicción del GRD» (MSI608).

Dos candidatos neuronales evaluados **con el mismo protocolo** que B0, B1, B2,
C1 y M1 (ADR 0002 y ADR 0003):

* **M2 — :class:`HierarchicalMLP`**: perceptrón multicapa jerárquico en PyTorch.
  Entrada: la misma matriz dispersa del ``FeatureSpec`` (~6.231 columnas)
  del proyecto, convertida a tensor disperso de torch. Trunk denso
  ``6.231 → 256 → 128`` (ReLU, dropout 0,2) y dos cabezas: familia (210 clases)
  y severidad (3 clases). La cabeza de severidad recibe el vector del trunk
  concatenado con el one-hot de la familia: la familia **verdadera** en
  entrenamiento y la familia **candidata** en inferencia, igual que M1.
* **M3 — :class:`CourseLSTM`**: arquitectura del notebook del curso
  (``dataset/analisis_base.ipynb``, celdas 13–23: ``Embedding`` → ``LSTM(32)``
  → ``Dense``), pero **corregida**: tokenización de las 65 columnas de códigos
  (``Diag01..35`` + ``Proced01..30``) con vocabulario ajustado **solo con
  train** (sin fuga), con el split del proyecto, con el objetivo jerárquico
  (familia 210 + severidad 3) y con la misma regla de producto.

Ambos modelos exponen la misma interfaz que :class:`grd.models.HierarchicalModel`
(``fit``, ``predict_all``, ``families``, ``valid_pairs``, ``top_k``,
``severities``, ``best_iterations_``, ``family_curve_``, ``severity_curve_``),
de modo que :func:`grd.metrics.rank_combined` y
:func:`grd.train.evaluate_model` funcionan sin cambios.

Determinismo: se fijan las semillas de ``random``, ``numpy`` y ``torch`` y se
activa ``torch.use_deterministic_algorithms(True, warn_only=True)``. La siembra
se aplica **antes de construir el modelo**: la inicialización de ``nn.Linear``,
``nn.Embedding`` y ``nn.LSTM`` consume la RNG global de torch, de modo que una
semilla fijada más tarde (al inicio de ``fit()``) llegaría demasiado tarde y dos
procesos con la misma semilla arrancarían con pesos distintos. Por eso el
constructor siembra la RNG **acotada a la inicialización** (el estado global de
la RNG se restaura al salir, para no alterar el resto del proceso) y ``fit()``
vuelve a sembrar antes de entrenar. En CPU la reproducibilidad es **exacta**
(misma semilla → mismos pesos y mismas predicciones); en GPU es **hasta
precisión numérica** (las reducciones de cuantización y los algoritmos no
deterministas de CUDA pueden alterar los últimos dígitos).
"""

from __future__ import annotations

import contextlib
import random
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch
from torch import nn
from torch.nn import functional as F

from . import data, features, metrics

#: Semilla por defecto (misma que ``grd.config.SEED``).
DEFAULT_SEED = 42

#: Severidades posibles (último dígito del GRD).
SEVERITIES: tuple[int, ...] = (1, 2, 3)

#: Divisores fijos de las columnas numéricas del ``FeatureSpec`` (``num__*``).
#: Son constantes del dominio, no parámetros aprendidos: no introducen fuga y
#: evitan que la edad (0–100) domine la primera capa densa frente a las
#~ 6.200 features binarias de los bloques ``diag``/``proced``.
NUMERIC_DIVISORS: dict[str, float] = {"age": 100.0, "n_diag": 35.0, "n_proced": 30.0}

#: Métricas de validación que pueden vigilarse para el early stopping.
MONITOR_KEYS: dict[str, tuple[str, ...]] = {
    "combined_macro_f1": ("combined", "macro_f1"),
    "exact_accuracy": ("combined", "exact_accuracy"),
    "family_macro_f1": ("family", "macro_f1"),
    "severity_macro_f1": ("severity_cascade", "macro_f1"),
}


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fija las semillas de ``random``, ``numpy`` y ``torch`` y activa el modo determinista."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def seeded_rng(seed: int = DEFAULT_SEED) -> Iterator[None]:
    """Siembra la RNG de torch **dentro** del bloque y restaura el estado global.

    La inicialización de los pesos (``nn.Linear``, ``nn.Embedding``, ``nn.LSTM``)
    consume la RNG global de torch. Sembrarla de forma acotada —en lugar de
    dejar que la RNG global avance— garantiza que la inicialización dependa
    solo de la semilla del modelo y que el resto del proceso (candidatos de
    árboles, que usan su propio ``random_state``) no cambie de comportamiento.
    """
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def resolve_device(device: str = "auto") -> torch.device:
    """Resuelve el flag ``device`` (``auto|cpu|cuda``) a un ``torch.device``.

    ``auto`` usa CUDA si ``torch.cuda.is_available()``; ``cuda`` explícito
    falla con un mensaje claro si no hay GPU (para no degradar en silencio).
    """
    choice = str(device).strip().lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "se pidió device='cuda' pero torch.cuda.is_available() es False; "
                "use device='auto' o 'cpu'"
            )
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"device inválido: {device!r} (valores admitidos: auto, cpu, cuda)")


def numeric_divisors(feature_names: Sequence[str]) -> dict[int, float]:
    """Índices de las columnas numéricas del ``FeatureSpec`` y su divisor fijo."""
    out: dict[int, float] = {}
    for i, name in enumerate(feature_names):
        if not name.startswith("num__"):
            continue
        key = name[len("num__") :]
        if key in NUMERIC_DIVISORS:
            out[i] = float(NUMERIC_DIVISORS[key])
    return out


def _codes_of(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Códigos de las columnas indicadas (misma regla que ``grd.data.split_code``)."""
    return frame.loc[:, list(columns)].apply(lambda column: column.map(data.split_code))


def _sqrt_inverse_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Pesos de muestra ∝ 1/√frecuencia, normalizados a media 1 (flag opcional)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float32)
    seen = counts > 0
    weights[seen] = 1.0 / np.sqrt(counts[seen])
    mean = float(weights[seen].mean()) if seen.any() else 1.0
    if mean > 0:
        weights[seen] /= mean
    return torch.from_numpy(weights)


def _metric_value(block: dict[str, Any], path: Sequence[str]) -> float:
    node: Any = block
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return float("nan") if node is None else float(node)


class FeatureImportanceAdapter:
    """Adaptador con la interfaz de LightGBM para la tabla de importancia.

    :func:`grd.evaluate.feature_importance_table` espera
    ``model.family_estimator.booster_.feature_importance(...)``. Para los
    modelos neuronales la importancia de entrada es la magnitud L1 de cada
    columna de la primera capa densa (M2) o la caída de ``P(familia)`` al
    enmascarar la columna (M3, oclusión). ``split`` no tiene equivalente en
    redes neuronales y se reporta como ceros.
    """

    def __init__(self, model: "NeuralHierarchicalModel") -> None:
        self.model = model

    @property
    def booster_(self) -> "FeatureImportanceAdapter":
        return self

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        gains = self.model.feature_importance_.get("gain")
        if gains is None:
            return np.zeros(self.model.n_importance_features, dtype=float)
        if importance_type == "split":
            split = self.model.feature_importance_.get("split")
            return np.asarray(split if split is not None else np.zeros_like(gains), dtype=float)
        return np.asarray(gains, dtype=float)


# --------------------------------------------------------------------------- #
# Tokenizador (M3)
# --------------------------------------------------------------------------- #
class CodeTokenizer:
    """Tokeniza las 65 columnas de códigos (``Diag01..35`` + ``Proced01..30``).

    Corrección respecto del notebook del curso: el **vocabulario se ajusta solo
    con las filas de entrenamiento** (ADR 0002). El token 0 es PAD/UNK: los
    códigos que no aparecieron en ``fit`` y las celdas vacías se mapean a 0.
    El orden de la secuencia es el del curso: primero los 35 diagnósticos y
    después los 30 procedimientos.
    """

    def __init__(
        self,
        diag_columns: Sequence[str] | None = None,
        proced_columns: Sequence[str] | None = None,
    ) -> None:
        self.diag_columns = list(diag_columns) if diag_columns is not None else list(data.DIAG_COLUMNS)
        self.proced_columns = list(proced_columns) if proced_columns is not None else list(data.PROCED_COLUMNS)
        self.columns: list[str] = self.diag_columns + self.proced_columns
        self.is_fitted_: bool = False

    # ------------------------------------------------------------------ #
    def fit(self, frame: pd.DataFrame) -> "CodeTokenizer":
        """Aprende el vocabulario de códigos **solo** con las filas de entrenamiento."""
        features.FeatureSpec.validate_frame(frame)
        diag = _codes_of(frame, self.diag_columns)
        proced = _codes_of(frame, self.proced_columns)
        diag_tokens = sorted(set(diag.stack()) - {""})
        self.diag_vocab_: dict[str, int] = {code: i + 1 for i, code in enumerate(diag_tokens)}
        offset = len(self.diag_vocab_)
        proced_tokens = sorted(set(proced.stack()) - {""})
        self.proced_vocab_: dict[str, int] = {code: i + 1 + offset for i, code in enumerate(proced_tokens)}
        self.vocab_size_: int = 1 + offset + len(self.proced_vocab_)  # el 0 es PAD/UNK
        self.seq_len_: int = len(self.columns)
        self.is_fitted_ = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Devuelve la matriz de tokens ``(n, 65)`` de tipo ``int64``."""
        if not self.is_fitted_:
            raise RuntimeError("el tokenizador no está ajustado: llame a fit() primero")
        features.FeatureSpec.validate_frame(frame)
        out = np.zeros((len(frame), self.seq_len_), dtype=np.int64)
        diag = _codes_of(frame, self.diag_columns)
        proced = _codes_of(frame, self.proced_columns)
        for j, column in enumerate(self.diag_columns):
            out[:, j] = diag[column].map(self.diag_vocab_).fillna(0).to_numpy(dtype=np.int64)
        offset = len(self.diag_columns)
        for j, column in enumerate(self.proced_columns):
            out[:, offset + j] = proced[column].map(self.proced_vocab_).fillna(0).to_numpy(dtype=np.int64)
        return out

    @property
    def feature_names(self) -> list[str]:
        """Nombres de las 65 columnas tokenizadas (interfaz de ``FeatureSpec``)."""
        return list(self.columns)

    def __repr__(self) -> str:  # pragma: no cover - solo depuración
        state = "ajustado" if self.is_fitted_ else "sin ajustar"
        return f"CodeTokenizer(vocab={getattr(self, 'vocab_size_', 0)}, {state})"


# --------------------------------------------------------------------------- #
# Base de los modelos neuronales jerárquicos
# --------------------------------------------------------------------------- #
class NeuralHierarchicalModel(nn.Module):
    """Base de M2 y M3: dos cabezas (familia + severidad) y regla de producto.

    La cabeza de familia predice ``P(familia | x)`` (210 clases globales) y la
    de severidad ``P(severidad | x, familia)`` (3 clases). En entrenamiento la
    cabeza de severidad recibe el one-hot de la familia **verdadera**
    (*teacher forcing*); en inferencia recibe el de la familia **candidata**,
    igual que hace M1. La decisión conjunta la toma
    :func:`grd.metrics.rank_combined` (producto sobre las top-K familias con la
    máscara de pares válidos), sin cambios en ``grd/metrics.py``.
    """

    def __init__(
        self,
        families: Sequence[str],
        valid_pairs: Iterable[tuple[str, int]],
        *,
        top_k: int = metrics.DEFAULT_TOP_K,
        severities: Sequence[int] = SEVERITIES,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        max_epochs: int = 60,
        patience: int = 12,
        seed: int = DEFAULT_SEED,
        device: str = "auto",
        class_weight_sqrt: bool = False,
        monitor: str = "combined_macro_f1",
        eval_batch_size: int = 1024,
    ) -> None:
        super().__init__()
        if monitor not in MONITOR_KEYS:
            raise ValueError(f"monitor inválido: {monitor!r} (válidos: {sorted(MONITOR_KEYS)})")
        self.families = [str(f) for f in families]
        self.valid_pairs = {(str(f), int(s)) for f, s in valid_pairs}
        self.top_k = int(top_k)
        self.severities = tuple(int(s) for s in severities)
        self.n_families = len(self.families)
        self.n_severities = len(self.severities)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = str(device)
        self.class_weight_sqrt = bool(class_weight_sqrt)
        self.monitor = str(monitor)
        self.eval_batch_size = int(eval_batch_size)
        # Atributos con la misma forma que los de ``grd.models.HierarchicalModel``.
        self.best_iterations_: dict[str, int | None] = {"family": None, "severity": None}
        self.family_curve_: dict[str, Any] = {}
        self.severity_curve_: dict[str, Any] = {}
        self.unseen_valid_rows_: dict[str, int] = {"family": 0, "severity": 0}
        self.history_: list[dict[str, Any]] = []
        self.macro_f1_curve_: list[list[float]] = []
        self.feature_importance_: dict[str, np.ndarray] = {}
        self.device_: torch.device = torch.device("cpu")

    # ------------------------------------------------------------------ #
    # Ganchos que implementan las subclases
    # ------------------------------------------------------------------ #
    @contextlib.contextmanager
    def _seeded_init(self) -> Iterator[None]:
        """Inicialización determinista de los pesos (semilla acotada al bloque).

        Las subclases construyen sus capas dentro de este bloque: la
        inicialización aleatoria de torch queda determinada por ``self.seed``
        y no por el estado de la RNG del proceso.
        """
        with seeded_rng(self.seed):
            yield

    def _prepare(self, X: Any) -> Any:  # pragma: no cover - interfaz
        raise NotImplementedError

    def _batch(self, prepared: Any, idx: np.ndarray) -> Any:  # pragma: no cover - interfaz
        raise NotImplementedError

    def _trunk(self, batch: Any) -> torch.Tensor:  # pragma: no cover - interfaz
        raise NotImplementedError

    def _family_logits(self, trunk: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interfaz
        raise NotImplementedError

    def _severity_logits(self, trunk: torch.Tensor, family_idx: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interfaz
        raise NotImplementedError

    def _compute_feature_importance(self, prepared: Any, labels: np.ndarray) -> None:
        """Importancia por feature (para la tabla de importancia de la evaluación)."""
        return None

    # ------------------------------------------------------------------ #
    # Entrenamiento
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: Any,
        family_idx: np.ndarray,
        severity_idx: np.ndarray,
        X_val: Any | None = None,
        family_val: np.ndarray | None = None,
        severity_val: np.ndarray | None = None,
        early_stopping_rounds: int | None = None,
        record_train_curve: bool = False,
    ) -> "NeuralHierarchicalModel":
        """Entrena las dos cabezas con AdamW y early stopping sobre el macro-F1 de validación.

        ``early_stopping_rounds`` se acepta por compatibilidad con
        ``grd.models.HierarchicalModel`` pero no se usa: la paciencia la fija el
        parámetro ``patience`` (12 épocas) del candidato.
        """
        set_seed(self.seed)
        device = resolve_device(self.device)
        self.device_ = device
        self.to(device)

        family_idx = np.asarray(family_idx, dtype=np.int64)
        severity_idx = np.asarray(severity_idx, dtype=np.int64)
        if family_idx.size == 0:
            raise ValueError("no hay filas de entrenamiento")
        if family_idx.min() < 0 or family_idx.max() >= self.n_families:
            raise ValueError("los índices de familia están fuera del rango global")
        if severity_idx.min() < 0 or severity_idx.max() >= self.n_severities:
            raise ValueError("los índices de severidad están fuera de rango")

        y_family = torch.as_tensor(family_idx, dtype=torch.long, device=device)
        y_sev = torch.as_tensor(severity_idx, dtype=torch.long, device=device)

        train_input = self._prepare(X)
        fam_weight, sev_weight = self._class_weights(family_idx, severity_idx)
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.seed)

        n = int(len(family_idx))
        has_valid = X_val is not None and family_val is not None and len(family_val) > 0
        best_metric = -np.inf
        best_epoch: int | None = None
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0
        history: list[dict[str, Any]] = []
        fam_train_curve: list[float] = []
        sev_train_curve: list[float] = []
        fam_valid_curve: list[float] = []
        sev_valid_curve: list[float] = []
        macro_curve: list[list[float]] = []
        epochs_run = 0

        for epoch in range(1, self.max_epochs + 1):
            self.train()
            perm = rng.permutation(n)
            fam_sum = 0.0
            sev_sum = 0.0
            seen = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
                batch = self._batch(train_input, idx)
                trunk = self._trunk(batch)
                loss_family = F.cross_entropy(
                    self._family_logits(trunk), y_family[idx_t], weight=fam_weight
                )
                loss_severity = F.cross_entropy(
                    self._severity_logits(trunk, y_family[idx_t]), y_sev[idx_t], weight=sev_weight
                )
                loss = loss_family + loss_severity
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                size = int(len(idx))
                fam_sum += float(loss_family.detach()) * size
                sev_sum += float(loss_severity.detach()) * size
                seen += size
            epochs_run = epoch
            fam_train_curve.append(fam_sum / max(seen, 1))
            sev_train_curve.append(sev_sum / max(seen, 1))
            row: dict[str, Any] = {
                "epoch": epoch,
                "train_family_ce": fam_train_curve[-1],
                "train_severity_ce": sev_train_curve[-1],
            }
            if has_valid:
                block, fam_ce, sev_ce = self._evaluate(
                    X_val, np.asarray(family_val, dtype=np.int64), np.asarray(severity_val, dtype=np.int64)
                )
                fam_valid_curve.append(fam_ce)
                sev_valid_curve.append(sev_ce)
                metric = _metric_value(block, MONITOR_KEYS[self.monitor])
                row.update(
                    {
                        "valid_family_ce": fam_ce,
                        "valid_severity_ce": sev_ce,
                        "valid_family_macro_f1": float(block["family"]["macro_f1"]),
                        "valid_severity_macro_f1": float(block["severity_cascade"]["macro_f1"]),
                        "valid_exact_accuracy": float(block["combined"]["exact_accuracy"]),
                        "valid_combined_macro_f1": float(block["combined"]["macro_f1"]),
                        "monitor": metric,
                    }
                )
                macro_curve.append([int(epoch), float(block["family"]["macro_f1"])])
                if metric > best_metric + 1e-6:
                    best_metric = metric
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
            history.append(row)
            if has_valid and patience_counter >= self.patience:
                break

        if best_state is not None:
            self.load_state_dict(best_state)
        self.best_iterations_ = {
            "family": int(best_epoch if best_epoch is not None else epochs_run),
            "severity": int(best_epoch if best_epoch is not None else epochs_run),
        }
        self.family_curve_ = {
            "train": {"cross_entropy": fam_train_curve},
            "valid": {"cross_entropy": fam_valid_curve},
        }
        self.severity_curve_ = {
            "train": {"cross_entropy": sev_train_curve},
            "valid": {"cross_entropy": sev_valid_curve},
        }
        self.unseen_valid_rows_ = {"family": 0, "severity": 0}
        self.history_ = history
        self.macro_f1_curve_ = macro_curve
        self._compute_feature_importance(train_input, family_idx)
        return self

    def _class_weights(
        self, family_idx: np.ndarray, severity_idx: np.ndarray
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Pesos de muestra opcionales ∝ 1/√frecuencia (desactivados por defecto)."""
        if not self.class_weight_sqrt:
            return None, None
        fam = _sqrt_inverse_weights(family_idx, self.n_families).to(self.device_)
        sev = _sqrt_inverse_weights(severity_idx, self.n_severities).to(self.device_)
        return fam, sev

    def _evaluate(
        self, X: Any, family_true: np.ndarray, severity_true: np.ndarray
    ) -> tuple[dict[str, Any], float, float]:
        """Métricas de validación de una época (con la regla de producto de despliegue)."""
        self.eval()
        n = int(len(family_true))
        fam_ce = 0.0
        sev_ce = 0.0
        prepared = self._prepare(X)
        with torch.no_grad():
            for start in range(0, n, self.eval_batch_size):
                idx = np.arange(start, min(start + self.eval_batch_size, n))
                batch = self._batch(prepared, idx)
                trunk = self._trunk(batch)
                f_t = torch.as_tensor(family_true[idx], dtype=torch.long, device=self.device_)
                s_t = torch.as_tensor(severity_true[idx], dtype=torch.long, device=self.device_)
                fam_ce += float(F.cross_entropy(self._family_logits(trunk), f_t, reduction="sum"))
                sev_ce += float(
                    F.cross_entropy(self._severity_logits(trunk, f_t), s_t, reduction="sum")
                )
        pred = self.predict_all(X, family_true_idx=family_true)
        # ``family_true``/``severity_true`` son índices internos (familia 0..n-1 y
        # severidad 0..2); las métricas del proyecto usan códigos de familia
        # (5 dígitos) y severidades 1/2/3.
        family_idx_true = np.asarray(family_true, dtype=np.int64)
        family_codes = np.asarray(self.families, dtype=object)[family_idx_true]
        severity_codes = np.asarray(severity_true, dtype=np.int64) + 1
        y_true = np.array([f"{f}{s}" for f, s in zip(family_codes, severity_codes)], dtype=object)
        block = metrics.score(
            y_true,
            pred["grd_pred"],
            family_true=family_codes,
            family_pred=pred["family_pred"],
            family_top3=pred["family_top3"],
            family_top5=pred["family_top5"],
            severity_true=severity_codes,
            severity_pred=pred["severity_pred"],
            severity_cascade=pred["sev_cascade"],
            severity_oracle=pred["sev_oracle"],
            severity_marginal=pred["sev_marginal"],
            grd_top3=pred["grd_top3"],
        )
        return block, fam_ce / max(n, 1), sev_ce / max(n, 1)

    # ------------------------------------------------------------------ #
    # Inferencia
    # ------------------------------------------------------------------ #
    def _trunk_all(self, X: Any) -> torch.Tensor:
        """Vector del trunk para todas las filas (evaluación por lotes)."""
        prepared = self._prepare(X)
        n = int(prepared.shape[0])
        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, n, self.eval_batch_size):
                idx = np.arange(start, min(start + self.eval_batch_size, n))
                chunks.append(self._trunk(self._batch(prepared, idx)))
        return torch.cat(chunks, dim=0).detach()

    def predict_proba_family(self, X: Any) -> np.ndarray:
        """``P(familia | x)`` con una columna por familia global."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            trunk = self._trunk_all(X)
            probs = torch.softmax(self._family_logits(trunk), dim=1).cpu().numpy()
        if was_training:
            self.train()
        return probs.astype(float)

    def predict_proba_severity(self, X: Any, family_idx: np.ndarray) -> np.ndarray:
        """``P(severidad | x, familia)`` para una familia por fila."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            trunk = self._trunk_all(X)
            fam = torch.as_tensor(np.asarray(family_idx, dtype=np.int64), dtype=torch.long, device=self.device_)
            probs = torch.softmax(self._severity_logits(trunk, fam), dim=1).cpu().numpy()
        if was_training:
            self.train()
        return probs.astype(float)

    def predict_all(self, X: Any, family_true_idx: np.ndarray | None = None) -> dict[str, Any]:
        """Predicción completa: GRD, familia, severidades y probabilidades.

        Misma forma de salida que ``grd.models.HierarchicalModel.predict_all``:
        la decisión conjunta usa la regla de producto sobre las top-K familias
        con la máscara de los pares (familia, severidad) observados.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            trunk = self._trunk_all(X)
            result = self._predict_from_trunk(trunk, family_true_idx)
        if was_training:
            self.train()
        return result

    def _predict_from_trunk(self, trunk: torch.Tensor, family_true_idx: np.ndarray | None) -> dict[str, Any]:
        n = int(trunk.shape[0])
        P1 = torch.softmax(self._family_logits(trunk), dim=1).cpu().numpy().astype(float)

        def p2_fn(top_family_idx: np.ndarray) -> np.ndarray:
            k = int(top_family_idx.shape[1])
            rows = np.repeat(np.arange(n), k)
            rows_t = torch.as_tensor(rows, dtype=torch.long, device=trunk.device)
            fam_t = torch.as_tensor(
                np.asarray(top_family_idx).ravel(), dtype=torch.long, device=trunk.device
            )
            probs = torch.softmax(self._severity_logits(trunk.index_select(0, rows_t), fam_t), dim=1)
            return probs.cpu().numpy().astype(float).reshape(n, k, self.n_severities)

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
            fam_t = torch.as_tensor(
                np.asarray(family_true_idx, dtype=np.int64), dtype=torch.long, device=trunk.device
            )
            oracle_proba = torch.softmax(self._severity_logits(trunk, fam_t), dim=1).cpu().numpy()
            sev_oracle = np.asarray(self.severities)[np.argmax(oracle_proba, axis=1)]

        families_arr = np.asarray(self.families, dtype=object)
        order = np.argsort(-P1, axis=1, kind="stable")
        return {
            "grd_pred": grd_pred,
            "family_pred": family_pred,
            "severity_pred": severity_pred,
            "sev_marginal": sev_marginal,
            "sev_cascade": sev_cascade,
            "sev_oracle": sev_oracle,
            "family_prob": np.take_along_axis(P1, order[:, :1], axis=1).ravel(),
            "severity_prob": ranked["P2"][np.arange(n), 0, severity_pos],
            "grd_prob": ranked["score_top"][:, 0],
            "family_top3": families_arr[order[:, : min(3, self.n_families)]],
            "family_top5": families_arr[order[:, : min(5, self.n_families)]],
            "grd_top3": ranked["grd_top"],
        }

    # ------------------------------------------------------------------ #
    # Adaptadores de la interfaz de LightGBM (tabla de importancia)
    # ------------------------------------------------------------------ #
    @property
    def n_importance_features(self) -> int:
        """Número de features de entrada (para la tabla de importancia)."""
        raise NotImplementedError  # pragma: no cover - interfaz

    @property
    def family_estimator(self) -> FeatureImportanceAdapter:
        """Adaptador ``booster_``-compatible (usado por la tabla de importancia)."""
        return FeatureImportanceAdapter(self)

    @property
    def severity_estimator(self) -> nn.Module:
        """Módulo de la cabeza de severidad (compatibilidad con el bundle de M1)."""
        return self.severity_head

    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, Any]:
        """Resumen de la configuración efectiva del modelo (para el manifiesto y el model card)."""
        return {
            "class": type(self).__name__,
            "n_families": self.n_families,
            "n_severities": self.n_severities,
            "top_k": self.top_k,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "device": self.device,
            "class_weight_sqrt": self.class_weight_sqrt,
            "monitor": self.monitor,
            "best_iterations": dict(self.best_iterations_),
        }


# --------------------------------------------------------------------------- #
# M2 — MLP jerárquico
# --------------------------------------------------------------------------- #
class HierarchicalMLP(NeuralHierarchicalModel):
    """M2: MLP jerárquico en PyTorch sobre la matriz dispersa del ``FeatureSpec``.

    Arquitectura::

        entrada (csr ~6.231) --dropout--> Linear(6.231 → 256) → ReLU → Dropout(0,2)
                                  → Linear(256 → 128) → ReLU → Dropout(0,2)   [trunk]
        cabeza de familia:   Linear(128 → 210)
        cabeza de severidad: Linear(128 + 210 → 64) → ReLU → Dropout(0,2) → Linear(64 → 3)
    """

    def __init__(
        self,
        families: Sequence[str],
        valid_pairs: Iterable[tuple[str, int]],
        *,
        n_features: int,
        hidden_sizes: Sequence[int] = (256, 128),
        severity_hidden: int = 64,
        dropout: float = 0.2,
        numeric_divisors_map: dict[int, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(families, valid_pairs, **kwargs)
        self.n_features = int(n_features)
        h0 = int(hidden_sizes[0])
        h1 = int(hidden_sizes[1])
        self.hidden_sizes = (h0, h1)
        # La siembra va ANTES de crear las capas: su inicialización consume la
        # RNG global de torch (si se sembrara después, dos procesos con la
        # misma semilla arrancarían con pesos distintos).
        with self._seeded_init():
            self.input_layer = nn.Linear(self.n_features, h0)
            self.hidden = nn.Linear(h0, h1)
            self.act = nn.ReLU()
            self.drop = nn.Dropout(float(dropout))
            self.family_head = nn.Linear(h1, self.n_families)
            self.severity_head = nn.Sequential(
                nn.Linear(h1 + self.n_families, int(severity_hidden)),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(severity_hidden), self.n_severities),
            )
        # Escala fija del bloque numérico plegada en la primera capa: la edad
        # (0–100) no debe dominar el inicio del entrenamiento.
        scale = np.ones(self.n_features, dtype=np.float32)
        for column, divisor in (numeric_divisors_map or {}).items():
            scale[int(column)] = float(divisor)
        with torch.no_grad():
            self.input_layer.weight.div_(torch.from_numpy(scale).unsqueeze(0))
        self.register_buffer("input_scale_", torch.from_numpy(scale))

    # ------------------------------------------------------------------ #
    def _prepare(self, X: Any) -> sparse.csr_matrix:
        if not sparse.issparse(X):
            X = sparse.csr_matrix(np.asarray(X))
        return X.tocsr()

    def _batch(self, prepared: sparse.csr_matrix, idx: np.ndarray) -> torch.Tensor:
        block = prepared[idx]
        coo = block.tocoo()
        indices = torch.from_numpy(
            np.vstack([coo.row, coo.col]).astype(np.int64, copy=False)
        )
        values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
        return torch.sparse_coo_tensor(indices, values, size=block.shape).to(self.device_)

    def _trunk(self, batch: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(batch, self.input_layer.weight.t()) + self.input_layer.bias
        h = self.drop(self.act(h))
        h = self.drop(self.act(self.hidden(h)))
        return h

    def _family_logits(self, trunk: torch.Tensor) -> torch.Tensor:
        return self.family_head(trunk)

    def _severity_logits(self, trunk: torch.Tensor, family_idx: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(family_idx, num_classes=self.n_families).to(trunk.dtype)
        return self.severity_head(torch.cat([trunk, onehot], dim=1))

    def _compute_feature_importance(self, prepared: Any, labels: np.ndarray) -> None:
        """Importancia de entrada: magnitud L1 de cada columna de la primera capa."""
        with torch.no_grad():
            weights = self.input_layer.weight.detach().cpu().numpy()
        gain = np.abs(weights).sum(axis=0).astype(float)
        self.feature_importance_ = {"gain": gain, "split": np.zeros_like(gain)}

    @property
    def n_importance_features(self) -> int:
        return self.n_features

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "architecture": "Linear(n_features → 256) → ReLU → Dropout → Linear(256 → 128) → ReLU → Dropout",
                "hidden_sizes": list(self.hidden_sizes),
                "n_features": self.n_features,
                "family_head": f"Linear({self.hidden_sizes[1]} → {self.n_families})",
                "severity_head": f"Linear({self.hidden_sizes[1]} + {self.n_families} → 64) → ReLU → Dropout → Linear(64 → {self.n_severities})",
            }
        )
        return info


# --------------------------------------------------------------------------- #
# M3 — LSTM del curso (corregido)
# --------------------------------------------------------------------------- #
class CourseLSTM(NeuralHierarchicalModel):
    """M3: LSTM del notebook del curso, corregido (sin fuga, objetivo jerárquico).

    Arquitectura del curso (``analisis_base.ipynb``, celdas 21–23)::

        Embedding(vocabulario, 64) → LSTM(32) → Dense(3, softmax)

    Correcciones aplicadas: vocabulario ajustado **solo con train**, secuencia de
    65 posiciones (``Diag01..35`` + ``Proced01..30``) con token 0 = PAD/UNK,
    split del proyecto (fold 0 = test, sin uso para entrenar ni para ajustar
    hiperparámetros; la elección del modelo final se hace con la CV de los
    folds 1–4), objetivo jerárquico (cabeza de
    familia de 210 clases y cabeza de severidad de 3 clases condicionada al
    one-hot de la familia) y la misma regla de producto de ``grd/metrics.py``.
    """

    def __init__(
        self,
        families: Sequence[str],
        valid_pairs: Iterable[tuple[str, int]],
        *,
        vocab_size: int,
        seq_len: int = 65,
        embedding_dim: int = 64,
        lstm_hidden: int = 32,
        severity_hidden: int = 64,
        dropout: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(families, valid_pairs, **kwargs)
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        # La siembra va ANTES de crear las capas (embedding y LSTM): su
        # inicialización consume la RNG global de torch.
        with self._seeded_init():
            self.embedding = nn.Embedding(self.vocab_size, int(embedding_dim), padding_idx=0)
            self.emb_dropout = nn.Dropout(float(dropout))
            self.lstm = nn.LSTM(int(embedding_dim), int(lstm_hidden), batch_first=True)
            self.family_head = nn.Linear(int(lstm_hidden), self.n_families)
            self.severity_head = nn.Sequential(
                nn.Linear(int(lstm_hidden) + self.n_families, int(severity_hidden)),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(severity_hidden), self.n_severities),
            )

    # ------------------------------------------------------------------ #
    def _prepare(self, X: Any) -> torch.Tensor:
        tokens = np.asarray(X, dtype=np.int64)
        return torch.from_numpy(tokens).to(self.device_)

    def _batch(self, prepared: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        index = torch.as_tensor(np.asarray(idx, dtype=np.int64), dtype=torch.long, device=prepared.device)
        return prepared.index_select(0, index)

    def _trunk(self, batch: torch.Tensor) -> torch.Tensor:
        emb = self.emb_dropout(self.embedding(batch))
        out, _ = self.lstm(emb)
        return out[:, -1, :]

    def _family_logits(self, trunk: torch.Tensor) -> torch.Tensor:
        return self.family_head(trunk)

    def _severity_logits(self, trunk: torch.Tensor, family_idx: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(family_idx, num_classes=self.n_families).to(trunk.dtype)
        return self.severity_head(torch.cat([trunk, onehot], dim=1))

    def _compute_feature_importance(self, prepared: Any, labels: np.ndarray, max_rows: int = 2000) -> None:
        """Importancia por columna de la secuencia: oclusión del token y caída de P(familia)."""
        tokens = prepared.detach().cpu().numpy()
        n = int(len(tokens))
        rows = np.arange(min(n, int(max_rows)))
        true_family = torch.as_tensor(
            np.asarray(labels, dtype=np.int64)[rows], dtype=torch.long, device=self.device_
        )
        gains = np.zeros(self.seq_len, dtype=float)
        with torch.no_grad():
            base = torch.softmax(self._family_logits(self._trunk(self._batch(prepared, rows))), dim=1)
            p_true = base.gather(1, true_family.unsqueeze(1)).squeeze(1)
            for column in range(self.seq_len):
                masked = tokens[rows].copy()
                masked[:, column] = 0
                masked_t = torch.from_numpy(masked).to(self.device_)
                probs = torch.softmax(self._family_logits(self._trunk(masked_t)), dim=1)
                p_masked = probs.gather(1, true_family.unsqueeze(1)).squeeze(1)
                gains[column] = float(torch.clamp(p_true - p_masked, min=0.0).mean())
        self.feature_importance_ = {"gain": gains, "split": np.zeros_like(gains)}

    @property
    def n_importance_features(self) -> int:
        return self.seq_len

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "architecture": "Embedding(vocab, 64) → Dropout → LSTM(32) → estado final",
                "vocab_size": self.vocab_size,
                "seq_len": self.seq_len,
                "embedding_dim": 64,
                "lstm_hidden": 32,
                "family_head": f"Linear(32 → {self.n_families})",
                "severity_head": f"Linear(32 + {self.n_families} → 64) → ReLU → Dropout → Linear(64 → {self.n_severities})",
            }
        )
        return info


# --------------------------------------------------------------------------- #
# Fábricas
# --------------------------------------------------------------------------- #
def make_hierarchical_mlp(
    families: Sequence[str],
    valid_pairs: Iterable[tuple[str, int]],
    *,
    n_features: int,
    numeric_divisors_map: dict[int, float] | None = None,
    **kwargs: Any,
) -> HierarchicalMLP:
    """M2: MLP jerárquico (trunk denso + dos cabezas)."""
    return HierarchicalMLP(
        families,
        valid_pairs,
        n_features=n_features,
        numeric_divisors_map=numeric_divisors_map,
        **kwargs,
    )


def make_course_lstm(
    families: Sequence[str],
    valid_pairs: Iterable[tuple[str, int]],
    *,
    vocab_size: int,
    seq_len: int = 65,
    **kwargs: Any,
) -> CourseLSTM:
    """M3: LSTM del curso corregido (embedding + LSTM + dos cabezas)."""
    return CourseLSTM(families, valid_pairs, vocab_size=vocab_size, seq_len=seq_len, **kwargs)
