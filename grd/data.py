"""Acceso a datos y catálogos del proyecto «Predicción del GRD» (MSI608).

Este módulo es la única puerta de entrada a ``dataset/`` y **nunca escribe** en
ese directorio: el CSV se valida contra ``data_manifest.json`` (SHA-256) en cada
lectura y los catálogos Excel se leen en memoria.

Contrato de API (consumido por el modelamiento):

* ``RAW_COLUMNS``        — las 68 columnas exactas del CSV, en orden.
* ``load_raw``           — CSV completo como ``DataFrame`` de cadenas.
* ``split_code``         — código antes de ``" - "`` (``"-"``/vacío → ``""``).
* ``add_targets``        — ``grd_code``, ``grd_desc``, ``family``, ``severity``.
* ``parse_demographics`` — ``age`` (int) y ``sex`` ('Hombre'/'Mujer').
* ``load_catalogs``      — diccionarios CIE-10, CIE-9, IR-GRD v3.1, pares
  válidos y mapa de pesos.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import config

# --------------------------------------------------------------------------- #
# Columnas del CSV (se generan aquí, no se leen del archivo, para poder validar)
# --------------------------------------------------------------------------- #
DIAG_COLUMNS: list[str] = ["Diag 01 Principal (cod+des)"] + [
    f"Diag {i:02d} Secundario (cod+des)" for i in range(2, 36)
]
PROCED_COLUMNS: list[str] = ["Proced 01 Principal (cod+des)"] + [
    f"Proced {i:02d} Secundario (cod+des)" for i in range(2, 31)
]
AGE_COLUMN = "Edad en años"
SEX_COLUMN = "Sexo (Desc)"
GRD_COLUMN = "GRD"

RAW_COLUMNS: list[str] = DIAG_COLUMNS + PROCED_COLUMNS + [AGE_COLUMN, SEX_COLUMN, GRD_COLUMN]
EXPECTED_SHAPE: tuple[int, int] = (14561, 68)

#: Códigos CIE-10 ausentes del catálogo oficial; se les asigna el capítulo 'U'.
CIE10_CHAPTER_FALLBACK: dict[str, str] = {"U08.9": "U", "U09.9": "U"}

#: Hojas de los catálogos Excel.
CIE10_SHEET = "CIE 10"
CIE9_SHEET = "CIE 9"
IRGRD_SHEET = "IR-GRD v3.1"


# --------------------------------------------------------------------------- #
# Utilidades internas
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean(value: Any) -> str:
    """Texto limpio de una celda de catálogo (NaN/None → cadena vacía)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _grd_key(value: Any) -> str:
    """Normaliza un código GRD a 6 dígitos preservando el cero inicial."""
    text = _clean(value)
    if text.endswith(".0"):
        text = text[:-2]
    key = text.zfill(6)
    if len(key) != 6 or not key.isdigit():
        raise ValueError(f"código GRD inválido en el catálogo: {value!r}")
    return key


def _read_sheet(path: Path, sheet: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"no existe el catálogo {path}")
    return pd.read_excel(path, sheet_name=sheet, dtype=object)


# --------------------------------------------------------------------------- #
# Lectura del CSV
# --------------------------------------------------------------------------- #
def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Lee ``dataset/dataset_elpino.csv`` como cadenas y valida su integridad.

    Valida, en este orden: columnas exactas, forma (14561, 68) y SHA-256 contra
    ``data_manifest.json``. Lanza ``ValueError`` si algo no coincide.
    """
    csv_path = Path(path) if path is not None else config.DATASET_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"no existe el archivo de datos {csv_path}")

    frame = pd.read_csv(
        csv_path,
        sep=";",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
    )

    unknown = [c for c in frame.columns if c not in RAW_COLUMNS]
    missing = [c for c in RAW_COLUMNS if c not in frame.columns]
    if unknown or missing:
        raise ValueError(
            "columnas inesperadas en el CSV: "
            f"desconocidas={unknown} faltantes={missing}"
        )
    if tuple(frame.shape) != EXPECTED_SHAPE:
        raise ValueError(f"forma inesperada {frame.shape}, se esperaba {EXPECTED_SHAPE}")

    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = manifest["files"].get(csv_path.name)
    if entry is None:
        raise ValueError(f"{csv_path.name} no está registrado en {config.MANIFEST_PATH.name}")
    digest = _sha256(csv_path)
    if digest != entry["sha256"]:
        raise ValueError(
            f"SHA-256 de {csv_path.name} no coincide con el manifiesto: "
            f"{digest} != {entry['sha256']}"
        )
    return frame


def split_code(cell: Any) -> str:
    """Devuelve el código antes de ``" - "``; ``"-"`` o vacío → ``""``."""
    text = "" if cell is None else str(cell).strip()
    if not text or text == "-":
        return ""
    head, sep, _ = text.partition(" - ")
    return head.strip() if sep else text


def _split_desc(cell: Any) -> str:
    """Devuelve la descripción después de ``" - "`` (vacío si no existe)."""
    text = "" if cell is None else str(cell).strip()
    if not text or text == "-":
        return ""
    _, sep, tail = text.partition(" - ")
    return tail.strip() if sep else ""


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Añade ``grd_code``, ``grd_desc``, ``family`` y ``severity`` (copia)."""
    if GRD_COLUMN not in df.columns:
        raise KeyError(f"falta la columna {GRD_COLUMN!r}")
    out = df.copy()
    grd = out[GRD_COLUMN].astype(str)
    out["grd_code"] = grd.map(split_code)
    out["grd_desc"] = grd.map(_split_desc)

    bad = out.loc[~out["grd_code"].str.fullmatch(r"\d{6}"), "grd_code"].unique()
    if len(bad):
        raise ValueError(f"códigos GRD distintos de 6 dígitos: {sorted(bad)[:5]}")

    out["family"] = out["grd_code"].str[:5]
    out["severity"] = out["grd_code"].str[-1].astype(int)
    return out


def parse_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Añade ``age`` (int) y ``sex`` ('Hombre'/'Mujer') a una copia del frame."""
    for column in (AGE_COLUMN, SEX_COLUMN):
        if column not in df.columns:
            raise KeyError(f"falta la columna {column!r}")
    out = df.copy()
    out["age"] = pd.to_numeric(out[AGE_COLUMN], errors="raise").astype(int)

    sex = out[SEX_COLUMN].astype(str).str.strip()
    invalid = sorted(set(sex.unique()) - {"Hombre", "Mujer"})
    if invalid:
        raise ValueError(f"valores de sexo inesperados: {invalid}")
    out["sex"] = sex
    return out


# --------------------------------------------------------------------------- #
# Catálogos
# --------------------------------------------------------------------------- #
def _load_cie10() -> dict[str, dict[str, str]]:
    frame = _read_sheet(config.CIE10_XLSX, CIE10_SHEET)
    catalog: dict[str, dict[str, str]] = {}
    for code, desc, cat, sec, chap in zip(
        frame["Código"],
        frame["Descripción"],
        frame["Categoría"],
        frame["Sección"],
        frame["Capítulo"],
    ):
        key = _clean(code)
        if not key:
            continue
        catalog[key] = {
            "description": _clean(desc),
            "category": _clean(cat),
            "section": _clean(sec),
            "chapter": _clean(chap),
        }
    for code, chapter in CIE10_CHAPTER_FALLBACK.items():
        catalog.setdefault(
            code,
            {"description": "", "category": "", "section": "", "chapter": chapter},
        )
    return catalog


def _load_cie9() -> dict[str, dict[str, str]]:
    frame = _read_sheet(config.CIE9_XLSX, CIE9_SHEET)
    catalog: dict[str, dict[str, str]] = {}
    for code, desc, cat, sec, chap in zip(
        frame["Código"],
        frame["Descripción"],
        frame["Categoría"],
        frame["Sección"],
        frame["Capítulo"],
    ):
        key = _clean(code)
        if not key:
            continue
        catalog[key] = {
            "description": _clean(desc),
            "category": _clean(cat),
            "section": _clean(sec),
            "chapter": _clean(chap),
        }
    return catalog


def _load_irgrd() -> dict[str, dict[str, Any]]:
    frame = _read_sheet(config.IRGRD_XLSX, IRGRD_SHEET)
    catalog: dict[str, dict[str, Any]] = {}
    for code, name, weight, cdm_cod, cdm_desc, tipo_cod, tipo_grd in zip(
        frame["IR-GRD CÓDIGO"],
        frame["NOMBRE DEL GRUPO GRD"],
        frame["Peso v31"],
        frame["CDM_COD"],
        frame["CATEGORÍA DIAGNÓSTICA MAYOR CDM"],
        frame["TIPO_COD"],
        frame["TIPO GRD"],
    ):
        key = _grd_key(code)
        catalog[key] = {
            "peso_v31": float(weight),
            "tipo_cod": _clean(tipo_cod),
            "cdm_cod": _clean(cdm_cod),
            "descripcion": _clean(name),
            "cdm_descripcion": _clean(cdm_desc),
            "tipo_grd": _clean(tipo_grd),
        }
    return catalog


def load_catalogs() -> dict[str, Any]:
    """Carga los catálogos y los pares (familia, severidad) observados.

    Devuelve un diccionario con las claves ``cie10``, ``cie9``, ``irgrd``,
    ``valid_pairs`` (set de tuplas ``(family, severity)``) y ``weight_map``
    (``grd_code`` → ``Peso v31``).
    """
    cie10 = _load_cie10()
    cie9 = _load_cie9()
    irgrd = _load_irgrd()

    targets = add_targets(load_raw())
    valid_pairs = set(zip(targets["family"], targets["severity"]))

    return {
        "cie10": cie10,
        "cie9": cie9,
        "irgrd": irgrd,
        "valid_pairs": valid_pairs,
        "weight_map": {code: entry["peso_v31"] for code, entry in irgrd.items()},
    }
