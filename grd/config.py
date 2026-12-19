"""Configuración central del proyecto «Predicción del GRD» (MSI608).

Las rutas y la semilla se leen de variables de entorno con un valor por
defecto reproducible, de modo que el repositorio no necesita ningún archivo
de configuración con valores de entorno (12F-CFG). No contiene secretos.
"""

from __future__ import annotations

import os
from pathlib import Path

# Raíz del repositorio: este módulo vive en <raíz>/grd/config.py
REPO_ROOT = Path(__file__).resolve().parent.parent

# Semilla por defecto (reproducibilidad de particiones y modelos)
DEFAULT_SEED = 42


def _env_path(name: str, default: Path) -> Path:
    """Devuelve la ruta de la variable de entorno `name` o `default`."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser().resolve()


def _env_seed(name: str, default: int) -> int:
    """Devuelve la semilla entera de la variable `name` o `default`."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:  # pragma: no cover - error de configuración
        raise ValueError(f"{name} debe ser un entero, se recibió {raw!r}") from exc


# Directorios principales (sobrescribibles por entorno)
DATA_DIR = _env_path("GRD_DATA_DIR", REPO_ROOT / "dataset")
MODEL_DIR = _env_path("GRD_MODEL_DIR", REPO_ROOT / "models")
REPORTS_DIR = _env_path("GRD_REPORTS_DIR", REPO_ROOT / "reports")

# Semilla efectiva
SEED = _env_seed("GRD_SEED", DEFAULT_SEED)

# Archivos de datos (solo lectura: nunca se escriben en dataset/)
DATASET_CSV = DATA_DIR / "dataset_elpino.csv"
CIE10_XLSX = DATA_DIR / "CIE-10.xlsx"
CIE9_XLSX = DATA_DIR / "CIE-9.xlsx"
IRGRD_XLSX = DATA_DIR / "IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx"
MAESTRAS_XLSX = DATA_DIR / "Tablas maestras bases GRD.xlsx"

# Manifiesto de integridad (SHA-256) versionado en la raíz del repositorio
MANIFEST_PATH = REPO_ROOT / "data_manifest.json"

# Versiones mínimas de las dependencias del proyecto
MIN_VERSIONS = {
    "numpy": "1.26",
    "pandas": "2.1",
    "matplotlib": "3.8",
    "openpyxl": "3.1",
    "scikit-learn": "1.3",
    "lightgbm": "4.0",
    "joblib": "1.3",
    "scipy": "1.11",
    "pytest": "7.4",
    "python-pptx": "0.6.23",
    "ipykernel": "6.27",
    "nbclient": "0.9",
    "nbconvert": "7.14",
}
