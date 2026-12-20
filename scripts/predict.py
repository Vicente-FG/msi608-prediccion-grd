"""Wrapper CLI de predicción: ``python scripts/predict.py --input <csv> --output <csv>``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grd.predict import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
