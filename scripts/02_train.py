"""Entrenamiento del proyecto «Predicción del GRD» (MSI608).

Uso:

* ``python scripts/02_train.py --quick`` — resultados preliminares (B0, B1, B2,
  M1 y C1 si cabe) y artefactos ``*_quick`` para la presentación;
* ``python scripts/02_train.py --cv`` — búsqueda reducida, CV de 4 folds sobre
  el desarrollo, reentrenamiento final y evaluación en el fold 0;
* ``python scripts/02_train.py --cv --refit-full`` — además reentrena en el
  100 % de las filas para despliegue (sin evaluación).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grd import train  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="resultados preliminares (≤ ~10 min)")
    mode.add_argument("--cv", action="store_true", help="protocolo completo con CV y test (≤ 90 min)")
    parser.add_argument("--refit-full", action="store_true", help="reentrena M1 en el 100 %% de las filas (solo con --cv)")
    parser.add_argument("--n-estimators", type=int, default=300, help="máximo de iteraciones de LightGBM")
    parser.add_argument("--budget-minutes", type=float, default=None, help="presupuesto de cómputo (por defecto 10 en quick, 90 en cv)")
    parser.add_argument("--c1", choices=("auto", "yes", "no"), default="auto", help="incluir C1 en --quick si cabe en el presupuesto")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="dispositivo de los candidatos neuronales M2 y M3 (auto = CUDA si está disponible)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        budget = args.budget_minutes if args.budget_minutes is not None else 10.0
        logger = train.setup_logging("grd.train.quick", "02_train_quick")
        train.run_quick(
            n_estimators=args.n_estimators,
            budget_minutes=budget,
            with_c1=args.c1,
            device=args.device,
            logger=logger,
        )
        return 0

    budget = args.budget_minutes if args.budget_minutes is not None else 90.0
    logger = train.setup_logging("grd.train.cv", "02_train_cv")
    train.run_cv(
        n_estimators=args.n_estimators,
        budget_minutes=budget,
        refit_full=args.refit_full,
        device=args.device,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
