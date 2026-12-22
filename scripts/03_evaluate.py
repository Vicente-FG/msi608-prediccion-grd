"""Evaluación del modelo final (MSI608): tablas comparativas, por clase, rareza, ablación e importancia.

Requiere ``reports/results/metrics.json`` y el bundle
``models/final/hierarchical_model.joblib`` generados por ``scripts/02_train.py --cv``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from grd import evaluate, features, models, train  # noqa: E402

#: Bloques de la ablación (D3): demográficas → +diag+proced → +principal → completo.
ABLATION_BLOCKS: dict[str, tuple[str, ...]] = {
    "F0": (features.BLOCK_NUMERIC,),
    "F2": (features.BLOCK_NUMERIC, features.BLOCK_DIAG, features.BLOCK_PROCED),
    "F3": (features.BLOCK_NUMERIC, features.BLOCK_DIAG, features.BLOCK_PROCED, features.BLOCK_PRINCIPAL),
    "F4": features.ALL_BLOCKS,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-ablation", action="store_true", help="omite la ablación de bloques (ahorra ~6 min)")
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = train.setup_logging("grd.evaluate", "03_evaluate")
    started = time.perf_counter()
    metrics_path = train.RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"falta {metrics_path}; ejecute antes: python scripts/02_train.py --cv"
        )
    doc = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = models.load_bundle(train.BUNDLE_PATH)
    ds = train.load_dataset()
    test_idx = ds.fold_idx(train.TEST_FOLD)
    dev_idx = ds.fold_idx(*train.DEV_FOLDS)
    tables = train.TABLES_DIR
    tables.mkdir(parents=True, exist_ok=True)

    # --- predicciones del modelo final sobre el fold de test -------------------- #
    X_test = bundle["spec"].transform(ds.inputs.iloc[test_idx])
    # El oráculo de severidad requiere que el modelo cubra todas las familias verdaderas.
    bundle_families = {str(code): i for i, code in enumerate(bundle["families"])}
    true_families = [str(f) for f in ds.family[test_idx]]
    family_true_idx = (
        np.array([bundle_families[f] for f in true_families], dtype=int)
        if set(true_families) <= set(bundle_families)
        else None
    )
    if family_true_idx is None:
        logger.warning("el modelo no cubre todas las familias del fold de test: sin oráculo de severidad")
    pred = bundle["model"].predict_all(X_test, family_true_idx=family_true_idx)
    y_true = ds.grd[test_idx]
    y_pred = pred["grd_pred"]

    # --- tabla comparativa (CV + test) ------------------------------------------ #
    cv_table = evaluate.cv_table(doc)
    test_table = evaluate.comparison_table(doc, split="test")
    comparison = test_table.merge(cv_table.drop(columns=["description"]), on="model", how="outer")
    comparison.to_csv(tables / "model_comparison.csv", index=False)

    # --- métricas por clase GRD ------------------------------------------------- #
    per_class = evaluate.per_class_table(y_true, y_pred)
    per_class.to_csv(tables / "per_class_metrics.csv", index=False)

    # --- error por rareza de la familia (soporte en entrenamiento) --------------- #
    families, counts = np.unique(ds.family[dev_idx], return_counts=True)
    family_support = {str(f): int(c) for f, c in zip(families, counts)}
    rarity = evaluate.error_by_rarity_table(y_true, y_pred, family_support)
    rarity.to_csv(tables / "error_by_rarity.csv", index=False)

    # --- top confusiones de familia ---------------------------------------------- #
    confusions = evaluate.top_family_confusions(y_true, y_pred, top_n=20)
    pd.DataFrame(confusions, columns=["true_family", "pred_family", "count"]).to_csv(
        tables / "confusion_family_top.csv", index=False
    )

    # --- importancia nativa de LightGBM (gain) ----------------------------------- #
    importance = evaluate.feature_importance_table(bundle["model"], bundle["spec"].feature_names, top_n=20)
    importance.to_csv(tables / "feature_importance.csv", index=False)

    # --- ablación de bloques sobre el split de desarrollo ------------------------ #
    # La ablación se calcula sobre el **candidato ganador** (ADR 0003), con el
    # mismo ``Candidate`` que ``grd/train.py`` usa para el reentrenamiento final
    # (reconstruido desde ``metrics.json``): si cambia el ganador, la ablación
    # lo sigue sin tocar este script.
    ablation_rows: list[dict[str, object]] = []
    ablation_model = ""
    if not args.skip_ablation:
        ablation_model, winner = train.winner_candidate(doc)
        if not ablation_model:
            raise RuntimeError("metrics.json no declara el modelo final ganador")
        logger.info(
            "ablación sobre el candidato ganador",
            extra={"fields": {"winner": ablation_model, "kind": winner.kind, "estimator": winner.estimator}},
        )
        candidate = dataclasses.replace(
            winner,
            description=f"ablación de bloques sobre {ablation_model}",
            # El early stopping de sklearn no aplica a los candidatos neuronales
            # (la paciencia la fija el propio candidato).
            early_stopping_rounds=None if winner.kind in train.NN_KINDS else args.early_stopping_rounds,
        )
        train_idx = ds.fold_idx(*train.QUICK_TRAIN_FOLDS)
        valid_idx = ds.fold_idx(train.QUICK_VALID_FOLD)
        for name, blocks in ABLATION_BLOCKS.items():
            outcome = train.fit_candidate(candidate, ds, train_idx, valid_idx, blocks=blocks)
            block, _ = train.evaluate_model(outcome, ds, valid_idx)
            row = evaluate.ablation_row(name, blocks, block, outcome.seconds)
            row["n_features"] = outcome.n_features
            ablation_rows.append(row)
            logger.info("ablación", extra={"fields": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}})
        pd.DataFrame(ablation_rows).to_csv(tables / "results_ablation.csv", index=False)

    elapsed = time.perf_counter() - started
    train.update_manifest(
        "evaluate",
        {
            "command": "scripts/03_evaluate.py",
            "tables": sorted(p.name for p in tables.glob("*.csv")),
            "ablation_model": ablation_model,
            "ablation": ablation_rows,
            "elapsed_seconds": elapsed,
        },
    )
    logger.info(
        "evaluación terminada",
        extra={"fields": {"elapsed_seconds": round(elapsed, 1), "tables": sorted(p.name for p in tables.glob("*.csv"))}},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
