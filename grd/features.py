"""Ingeniería de features del proyecto «Predicción del GRD» (MSI608).

``FeatureSpec`` convierte el DataFrame **crudo** de entrada (las 67 columnas del
CSV sin el objetivo) en una matriz dispersa apta para LightGBM y para los
modelos lineales.

Regla dura de fuga: el ``FeatureSpec`` nunca ve el objetivo. Si el DataFrame
contiene ``GRD``, ``grd_code``, ``grd_desc``, ``family`` o ``severity`` se lanza
``ValueError``; si trae columnas fuera de la allowlist de entrada, también. Los
códigos que no aparecieron en ``fit`` se ignoran en ``transform`` (no rompen).

Bloques (D3):

1. ``numeric``   — edad, indicadores de edad, sexo y conteos de diagnósticos y
   procedimientos (8 columnas).
2. ``diag``      — multi-hot de los códigos CIE-10 de las 35 columnas ``Diag``.
3. ``proced``    — multi-hot de los códigos CIE-9 de las 30 columnas ``Proced``.
4. ``principal`` — one-hot del ``Diag 01`` y del ``Proced 01`` principales.
5. ``chapters``  — conteos por capítulo CIE-10 y por capítulo y categoría CIE-9
   (vocabularios tomados del catálogo, no de los datos).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from . import data

# --------------------------------------------------------------------------- #
# Allowlist de entrada y columnas prohibidas
# --------------------------------------------------------------------------- #
#: Columnas de entrada: las 68 del CSV menos el objetivo ``GRD``.
INPUT_COLUMNS: list[str] = [c for c in data.RAW_COLUMNS if c != data.GRD_COLUMN]

#: Columnas que delatan el objetivo (directa o indirectamente) y nunca son features.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {data.GRD_COLUMN, "grd_code", "grd_desc", "family", "severity"}
)

BLOCK_NUMERIC = "numeric"
BLOCK_DIAG = "diag"
BLOCK_PROCED = "proced"
BLOCK_PRINCIPAL = "principal"
BLOCK_CHAPTERS = "chapters"

#: Bloques en orden canónico (el orden fija el orden de las columnas).
ALL_BLOCKS: tuple[str, ...] = (
    BLOCK_NUMERIC,
    BLOCK_DIAG,
    BLOCK_PROCED,
    BLOCK_PRINCIPAL,
    BLOCK_CHAPTERS,
)

NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "age_zero",
    "age_gt100",
    "sex_hombre",
    "n_diag",
    "n_proced",
    "proc_trunc",
    "diag_trunc",
)

#: Máximo de diagnósticos y procedimientos que admite el CSV (truncamiento).
MAX_DIAG = len(data.DIAG_COLUMNS)  # 35
MAX_PROCED = len(data.PROCED_COLUMNS)  # 30

_SEX_VALUES = ("Hombre", "Mujer")


def drop_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Devuelve solo las columnas de entrada (quita ``GRD`` si está presente)."""
    return frame.drop(columns=[c for c in frame.columns if c in FORBIDDEN_COLUMNS])


def _codes(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """DataFrame de códigos (misma forma que ``columns``) usando ``data.split_code``."""
    return frame.loc[:, list(columns)].apply(lambda column: column.map(data.split_code))


def _lookup(codes: pd.DataFrame, mapping: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Índices de fila y de columna de las celdas cuyo código está en ``mapping``."""
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for column in codes.columns:
        idx = codes[column].map(mapping)
        mask = idx.notna().to_numpy()
        rows.append(np.flatnonzero(mask))
        cols.append(idx.to_numpy()[mask].astype(np.int32, copy=False))
    if not rows:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    return np.concatenate(rows), np.concatenate(cols)


def _multi_hot(codes: pd.DataFrame, vocab: dict[str, int]) -> sparse.csr_matrix:
    """Multi-hot binario (una celda por código presente, sin duplicados)."""
    n = len(codes)
    rows, cols = _lookup(codes, vocab)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(vocab))
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def _counts(codes: pd.DataFrame, mapping: dict[str, int], n_buckets: int) -> sparse.csr_matrix:
    """Conteo de códigos por bucket (capítulo o categoría)."""
    n = len(codes)
    rows, cols = _lookup(codes, mapping)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n_buckets)
    )
    matrix.sum_duplicates()
    return matrix


class FeatureSpec:
    """Especificación de features: ``fit`` aprende vocabularios, ``transform`` los aplica.

    Parameters
    ----------
    blocks:
        Subconjunto de :data:`ALL_BLOCKS` (para ablaciones). El orden de las
        columnas sigue siempre :data:`ALL_BLOCKS`.
    catalogs:
        Catálogos de :func:`grd.data.load_catalogs`. Si es ``None`` se cargan en
        ``fit`` (solo se conservan los capítulos y categorías necesarios).
    """

    def __init__(
        self,
        blocks: Iterable[str] = ALL_BLOCKS,
        catalogs: dict[str, Any] | None = None,
    ) -> None:
        blocks = tuple(blocks)
        unknown = [b for b in blocks if b not in ALL_BLOCKS]
        if unknown:
            raise ValueError(f"bloques desconocidos: {unknown}; válidos: {list(ALL_BLOCKS)}")
        self.blocks: tuple[str, ...] = tuple(b for b in ALL_BLOCKS if b in blocks)
        self._catalogs = catalogs
        self.is_fitted_: bool = False

    # ------------------------------------------------------------------ #
    # Validación
    # ------------------------------------------------------------------ #
    @staticmethod
    def validate_frame(frame: pd.DataFrame) -> None:
        """Valida la allowlist de entrada y la ausencia de columnas del objetivo."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"se esperaba un DataFrame, se recibió {type(frame).__name__}")
        leaked = [c for c in frame.columns if c in FORBIDDEN_COLUMNS]
        if leaked:
            raise ValueError(
                "fuga de objetivo: el FeatureSpec no puede recibir "
                f"{sorted(leaked)}; use grd.features.drop_target() antes de transformar"
            )
        missing = [c for c in INPUT_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"faltan columnas de entrada: {missing[:5]}")
        extra = [c for c in frame.columns if c not in INPUT_COLUMNS]
        if extra:
            raise ValueError(f"columnas fuera de la allowlist de entrada: {extra[:5]}")

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("el FeatureSpec no está ajustado: llame a fit() primero")

    # ------------------------------------------------------------------ #
    # Ajuste
    # ------------------------------------------------------------------ #
    def fit(self, frame: pd.DataFrame) -> "FeatureSpec":
        """Aprende los vocabularios de códigos del frame de entrenamiento."""
        self.validate_frame(frame)
        catalogs = self._catalogs if self._catalogs is not None else data.load_catalogs()
        cie10: dict[str, dict[str, str]] = catalogs["cie10"]
        cie9: dict[str, dict[str, str]] = catalogs["cie9"]

        diag_codes = _codes(frame, data.DIAG_COLUMNS)
        proced_codes = _codes(frame, data.PROCED_COLUMNS)

        diag_vocab = {code: i for i, code in enumerate(sorted(set(diag_codes.stack()) - {""}))}
        proced_vocab = {code: i for i, code in enumerate(sorted(set(proced_codes.stack()) - {""}))}
        diag_principal = {
            code: i for i, code in enumerate(sorted(set(diag_codes.iloc[:, 0]) - {""}))
        }
        proced_principal = {
            code: i for i, code in enumerate(sorted(set(proced_codes.iloc[:, 0]) - {""}))
        }

        cie10_chapters = {name: i for i, name in enumerate(sorted({v["chapter"] for v in cie10.values() if v["chapter"]}))}
        cie9_chapters = {name: i for i, name in enumerate(sorted({v["chapter"] for v in cie9.values() if v["chapter"]}))}
        cie9_categories = {name: i for i, name in enumerate(sorted({v["category"] for v in cie9.values() if v["category"]}))}

        # Solo se guarda el mapa código → bucket de los códigos conocidos: los
        # códigos no vistos en fit se ignoran en transform.
        self.diag_to_chapter_ = {
            code: cie10_chapters[cie10[code]["chapter"]]
            for code in diag_vocab
            if code in cie10 and cie10[code]["chapter"] in cie10_chapters
        }
        self.proced_to_chapter_ = {
            code: cie9_chapters[cie9[code]["chapter"]]
            for code in proced_vocab
            if code in cie9 and cie9[code]["chapter"] in cie9_chapters
        }
        self.proced_to_category_ = {
            code: cie9_categories[cie9[code]["category"]]
            for code in proced_vocab
            if code in cie9 and cie9[code]["category"] in cie9_categories
        }

        self.diag_vocab_ = diag_vocab
        self.proced_vocab_ = proced_vocab
        self.diag_principal_vocab_ = diag_principal
        self.proced_principal_vocab_ = proced_principal
        self.cie10_chapter_vocab_ = cie10_chapters
        self.cie9_chapter_vocab_ = cie9_chapters
        self.cie9_category_vocab_ = cie9_categories

        names: list[str] = []
        if BLOCK_NUMERIC in self.blocks:
            names += [f"num__{name}" for name in NUMERIC_FEATURE_NAMES]
        if BLOCK_DIAG in self.blocks:
            names += [f"diag__{code}" for code in diag_vocab]
        if BLOCK_PROCED in self.blocks:
            names += [f"proced__{code}" for code in proced_vocab]
        if BLOCK_PRINCIPAL in self.blocks:
            names += [f"diag01__{code}" for code in diag_principal]
            names += [f"proced01__{code}" for code in proced_principal]
        if BLOCK_CHAPTERS in self.blocks:
            names += [f"cie10_chapter__{name}" for name in cie10_chapters]
            names += [f"cie9_chapter__{name}" for name in cie9_chapters]
            names += [f"cie9_category__{name}" for name in cie9_categories]

        self.feature_names_: list[str] = names
        self.n_features_out_ = len(names)
        self.is_fitted_ = True
        # Los catálogos completos no se serializan: el spec guarda solo lo necesario.
        self._catalogs = None
        return self

    # ------------------------------------------------------------------ #
    # Transformación
    # ------------------------------------------------------------------ #
    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        """Aplica la especificación y devuelve una matriz ``csr`` ``float32``."""
        self._check_fitted()
        self.validate_frame(frame)
        n = len(frame)
        parts: list[sparse.csr_matrix] = []

        needs_diag = any(
            b in self.blocks for b in (BLOCK_DIAG, BLOCK_PRINCIPAL, BLOCK_CHAPTERS, BLOCK_NUMERIC)
        )
        needs_proced = any(
            b in self.blocks for b in (BLOCK_PROCED, BLOCK_PRINCIPAL, BLOCK_CHAPTERS, BLOCK_NUMERIC)
        )
        diag_codes = _codes(frame, data.DIAG_COLUMNS) if needs_diag else None
        proced_codes = _codes(frame, data.PROCED_COLUMNS) if needs_proced else None

        if BLOCK_NUMERIC in self.blocks:
            age = pd.to_numeric(frame[data.AGE_COLUMN], errors="coerce")
            if age.isna().any():
                bad = frame.loc[age.isna(), data.AGE_COLUMN].unique()[:5]
                raise ValueError(f"edad no numérica en {len(age) - int(age.notna().sum())} filas: {list(bad)}")
            age_values = age.to_numpy(dtype=np.float32)
            sex = frame[data.SEX_COLUMN].astype(str).str.strip()
            invalid = sorted(set(sex.unique()) - set(_SEX_VALUES))
            if invalid:
                raise ValueError(f"valores de sexo inesperados: {invalid}")
            n_diag = (diag_codes != "").sum(axis=1).to_numpy(dtype=np.float32)
            n_proced = (proced_codes != "").sum(axis=1).to_numpy(dtype=np.float32)
            dense = np.column_stack(
                [
                    age_values,
                    (age_values == 0).astype(np.float32),
                    (age_values > 100).astype(np.float32),
                    (sex == "Hombre").to_numpy(dtype=np.float32),
                    n_diag,
                    n_proced,
                    (n_proced == MAX_PROCED).astype(np.float32),
                    (n_diag == MAX_DIAG).astype(np.float32),
                ]
            ).astype(np.float32, copy=False)
            parts.append(sparse.csr_matrix(dense))

        if BLOCK_DIAG in self.blocks:
            parts.append(_multi_hot(diag_codes, self.diag_vocab_))
        if BLOCK_PROCED in self.blocks:
            parts.append(_multi_hot(proced_codes, self.proced_vocab_))
        if BLOCK_PRINCIPAL in self.blocks:
            parts.append(_multi_hot(diag_codes.iloc[:, :1], self.diag_principal_vocab_))
            parts.append(_multi_hot(proced_codes.iloc[:, :1], self.proced_principal_vocab_))
        if BLOCK_CHAPTERS in self.blocks:
            parts.append(_counts(diag_codes, self.diag_to_chapter_, len(self.cie10_chapter_vocab_)))
            parts.append(_counts(proced_codes, self.proced_to_chapter_, len(self.cie9_chapter_vocab_)))
            parts.append(_counts(proced_codes, self.proced_to_category_, len(self.cie9_category_vocab_)))

        matrix = sparse.hstack(parts, format="csr", dtype=np.float32)
        if matrix.shape != (n, self.n_features_out_):
            raise RuntimeError(
                f"forma inesperada {matrix.shape}, se esperaba {(n, self.n_features_out_)}"
            )
        return matrix

    def fit_transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        return self.fit(frame).transform(frame)

    # ------------------------------------------------------------------ #
    # Persistencia
    # ------------------------------------------------------------------ #
    @property
    def feature_names(self) -> list[str]:
        self._check_fitted()
        return list(self.feature_names_)

    def save(self, path: str | Path) -> Path:
        """Guarda la especificación ajustada con joblib."""
        self._check_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSpec":
        """Carga una especificación guardada con :meth:`save`."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"{path} no contiene un FeatureSpec sino {type(obj).__name__}")
        obj._check_fitted()
        return obj

    def __repr__(self) -> str:  # pragma: no cover - solo depuración
        state = "ajustado" if self.is_fitted_ else "sin ajustar"
        return f"FeatureSpec(blocks={list(self.blocks)}, {state})"
