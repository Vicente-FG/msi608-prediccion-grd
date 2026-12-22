"""Figuras finales del proyecto «Predicción del GRD» (MSI608).

Todas las figuras son PNG de fondo blanco a 300 dpi en
``reports/results/figures/``. Requiere los artefactos de ``02_train.py --cv`` y
las tablas de ``03_evaluate.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from grd import evaluate, train  # noqa: E402


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"falta {path}; ejecute antes: python scripts/03_evaluate.py")
    return pd.read_csv(path)


def main() -> int:
    logger = train.setup_logging("grd.figures", "04_figures")
    started = time.perf_counter()
    figures = train.FIGURES_DIR
    tables = train.TABLES_DIR
    metrics_path = train.RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"falta {metrics_path}; ejecute antes: python scripts/02_train.py --cv")
    doc = json.loads(metrics_path.read_text(encoding="utf-8"))
    final_name = doc.get("final_model", {}).get("name", "M1")

    written: list[str] = []
    metadata_path = train.METADATA_PATH
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    written.append(
        str(
            evaluate.plot_architecture(
                figures / "architecture.png",
                n_features=metadata.get("features", {}).get("n_features"),
                n_families=metadata.get("model", {}).get("n_families"),
            )
        )
    )

    curves_path = train.LEARNING_CURVES_PATH
    if curves_path.exists():
        curves = json.loads(curves_path.read_text(encoding="utf-8"))
        # Las curvas del modelo final pueden ser de una red neuronal (``nn_runs``);
        # las curvas de boosting de LightGBM viven en ``runs``.
        nn_runs = curves.get("nn_runs") or {}
        if final_name in nn_runs:
            runs = nn_runs[final_name]
            x_label = "época"
            detail = "MLP jerárquico, épocas de entrenamiento"
        else:
            runs = curves.get("runs") or {}
            x_label = "iteración"
            detail = "LightGBM, iteraciones del booster"
        written.append(
            str(
                evaluate.plot_learning_curves(
                    {f"fold {k}": v for k, v in runs.items()},
                    figures / "learning_curves.png",
                    f"Curvas de entrenamiento — {final_name} (CV 4 folds sobre el desarrollo; {detail})",
                    x_label=x_label,
                )
            )
        )
    else:  # pragma: no cover - solo si no se corrió --cv
        logger.warning("sin learning_curves.json: se omite learning_curves.png")

    test_table = evaluate.comparison_table(doc, split="test")
    written.append(str(evaluate.plot_model_comparison(test_table, figures / "model_comparison.png", split="test")))

    final_test = doc.get("final_model", {}).get("test") or doc["candidates"]["M1"]["test"]
    written.append(
        str(
            evaluate.plot_confusion_severity(
                final_test["severity_cascade"]["confusion"],
                figures / "confusion_severity.png",
                f"Matriz de confusión de severidad — {final_name} (test, fold 0)",
            )
        )
    )

    confusions = _read_csv(tables / "confusion_family_top.csv")
    pairs = [(row.true_family, row.pred_family, int(row.count)) for row in confusions.itertuples()]
    written.append(str(evaluate.plot_confusion_family_top(pairs, figures / "confusion_family_top.png")))

    written.append(str(evaluate.plot_error_by_rarity(_read_csv(tables / "error_by_rarity.csv"), figures / "error_by_rarity.png")))
    written.append(str(evaluate.plot_ablation(_read_csv(tables / "results_ablation.csv"), figures / "ablation.png")))
    written.append(
        str(evaluate.plot_feature_importance(_read_csv(tables / "feature_importance.csv"), figures / "feature_importance.png"))
    )

    elapsed = time.perf_counter() - started
    train.update_manifest(
        "figures",
        {
            "command": "scripts/04_figures.py",
            "figures": [str(Path(p).relative_to(train.config.REPO_ROOT)) for p in written],
            "dpi": evaluate.DPI,
            "background": evaluate.BACKGROUND,
            "elapsed_seconds": elapsed,
        },
    )
    logger.info("figuras generadas", extra={"fields": {"count": len(written), "elapsed_seconds": round(elapsed, 1)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
