"""Predicción por lotes con el modelo final (MSI608).

Uso::

    python scripts/predict.py --input dataset/dataset_elpino.csv \
        --output reports/results/predictions_sample.csv

El CSV de entrada debe traer exactamente las 68 columnas crudas del dataset
(contrato de :data:`grd.data.RAW_COLUMNS`); la columna ``GRD`` se valida pero
**nunca** se usa como feature. La salida contiene
``family_pred, family_prob, severity_pred, severity_prob, grd_pred, grd_desc_pred``.
Los códigos se escriben como texto con cero inicial: al releer el CSV use
``dtype={"family_pred": str, "grd_pred": str}``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from . import config, data, features, models

DEFAULT_BUNDLE = config.MODEL_DIR / "final" / "hierarchical_model.joblib"
OUTPUT_COLUMNS = [
    "family_pred",
    "family_prob",
    "severity_pred",
    "severity_prob",
    "grd_pred",
    "grd_desc_pred",
]


def read_input(path: str | Path) -> pd.DataFrame:
    """Lee el CSV de entrada como cadenas (detecta ``;`` o ``,`` como separador)."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"no existe el archivo de entrada {csv_path}")
    with csv_path.open("r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(csv_path, sep=sep, encoding="utf-8", dtype=str, keep_default_na=False)


def validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Valida la allowlist de 68 columnas crudas y devuelve las columnas de entrada."""
    unknown = [c for c in frame.columns if c not in data.RAW_COLUMNS]
    missing = [c for c in data.RAW_COLUMNS if c not in frame.columns]
    if unknown or missing:
        raise ValueError(
            "el input no cumple el contrato de columnas: "
            f"desconocidas={unknown[:5]} faltantes={missing[:5]}"
        )
    return frame.loc[:, features.INPUT_COLUMNS].copy()


def predict_frame(bundle: dict[str, Any], inputs: pd.DataFrame, irgrd: dict[str, Any]) -> pd.DataFrame:
    """Predice sobre un DataFrame ya validado y devuelve el DataFrame de salida."""
    X = bundle["spec"].transform(inputs)
    pred = bundle["model"].predict_all(X)
    return pd.DataFrame(
        {
            "family_pred": [str(v) for v in pred["family_pred"]],
            "family_prob": [float(v) for v in pred["family_prob"]],
            "severity_pred": [int(v) for v in pred["severity_pred"]],
            "severity_prob": [float(v) for v in pred["severity_prob"]],
            "grd_pred": [str(v) for v in pred["grd_pred"]],
            "grd_desc_pred": [irgrd.get(str(code), {}).get("descripcion", "") for code in pred["grd_pred"]],
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="CSV con las 68 columnas crudas")
    parser.add_argument("--output", required=True, help="CSV de salida con las predicciones")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE), help="bundle del modelo final")
    parser.add_argument("--rows", type=int, default=None, help="limita la predicción a las primeras N filas")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bundle = models.load_bundle(args.bundle)
    frame = read_input(args.input)
    if args.rows is not None:
        frame = frame.head(int(args.rows))
    inputs = validate_input(frame)
    irgrd = data.load_catalogs()["irgrd"]
    result = predict_frame(bundle, inputs, irgrd)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    print(f"{len(result)} filas predichas → {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - entrada CLI
    sys.exit(main())
