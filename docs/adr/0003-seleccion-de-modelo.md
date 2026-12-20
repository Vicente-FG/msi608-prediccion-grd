# ADR 0003 — Selección del modelo final (M1)

- **Estado:** aceptada
- **Fecha:** 2026-12-20
- **Implementación:** `grd/train.py` (`default_candidates`, `run_cv`), `grd/models.py`, `models/final/metadata.json`, `reports/results/tables/model_comparison.csv`
- **ADRs relacionadas:** ADR 0001 (target jerárquico), ADR 0002 (fuga y validación)

## Contexto

Se evaluaron cinco candidatos con el mismo `FeatureSpec`, las mismas particiones y el mismo protocolo (`scripts/02_train.py --cv`). Las descripciones son las de `reports/results/tables/model_comparison.csv`; las métricas son del fold 0 (test, n = 2.910):

| Candidato | Descripción | Exact-match GRD | Macro-F1 familia | Macro-F1 severidad (cascada) | Macro-F1 combinado | MAE Peso v31 |
|---|---|---|---|---|---|---|
| B0 | Dummy: familia más frecuente + severidad prior global (`DummyClassifier most_frequent`) | 0,0540 | 0,0009 | 0,2226 | 0,0003 | 0,5123 |
| B1 | Regresión logística multinomial dispersa (526 clases GRD, `class_weight='balanced'`, `MaxAbsScaler`) | 0,6691 | 0,5392 | 0,7621 | 0,3680 | 0,1341 |
| B2 | Árbol de decisión (baseline del notebook de referencia) | 0,6316 | 0,4155 | 0,7281 | 0,2722 | 0,1740 |
| C1 | LightGBM plano sobre las 526 clases GRD | 0,6698 | 0,4264 | 0,7661 | 0,3004 | 0,1350 |
| **M1** | **LightGBM jerárquico encadenado: familia (210) + severidad (3) con one-hot de familia** | **0,7818** | 0,4644 | **0,9096** | **0,4503** | **0,0885** |

En la CV de 4 folds sobre el desarrollo, M1 obtiene macro-F1 de familia 0,4388 ± 0,0083 y exact-match 0,7517 ± 0,0065; las métricas OOF agrupadas son 0,3949 y 0,7517 respectivamente.

## Decisión

**Regla de selección:** desempeño end-to-end del GRD, es decir exact-match del GRD + macro-F1 combinado + consistencia jerárquica (el GRD predicho siempre es un par familia-severidad válido). El fold 0 se usa una sola vez, al cierre; toda la iteración ocurre en los folds 1–4.

**Modelo final: M1**, el LightGBM jerárquico encadenado de ADR 0001, con la configuración elegida por la búsqueda reducida:

| Nivel | `num_leaves` | `learning_rate` | `colsample_bytree` | `min_child_samples` | `reg_lambda` | `n_estimators` |
|---|---|---|---|---|---|---|
| Familia (210 clases) | 31 | 0,1 | 0,3 | 20 | 1,0 | 119 |
| Severidad (3 clases) | 63 | 0,1 | 0,5 | 10 | 1,0 | 133 |

Parámetros base comunes (`grd/models.py::LGBM_BASE_PARAMS`): `subsample` 0,8, `subsample_freq` 1, `deterministic=True`, `force_col_wise=True`, `num_threads=4`, `random_state=42`. `n_estimators` del modelo final es la mediana de las mejores iteraciones de los 4 folds de desarrollo (familia: 104, 114, 124, 137; severidad: 120, 163, 113, 146). Inferencia con `top_k = 5` familias y 6.231 features (vocabularios ajustados en los folds 1–4).

## Trade-off honesto: B1 frente a M1

B1 **gana** el macro-F1 de familia (0,5392 frente a 0,4644 de M1; en CV 0,5073 frente a 0,4388) porque usa `class_weight='balanced'`, lo que favorece a las clases raras a costa de la clase mayoritaria. M1 **gana** todo lo demás: exact-match del GRD (0,7818 frente a 0,6691), macro-F1 combinado (0,4503 frente a 0,3680), macro-F1 de severidad (0,9096 frente a 0,7621), top-3 combinado (0,8990 frente a 0,8625) y MAE del Peso v31 (0,0885 frente a 0,1341). Se elige M1 porque el objetivo del proyecto es asignar el GRD completo, no clasificar la familia aislada; el costo es un macro-F1 de familia menor, que se reporta explícitamente en el paper y en la presentación.

## Alternativas descartadas como modelo final

| Candidato | Motivo |
|---|---|
| B0 (dummy) | Línea base de referencia; sin capacidad predictiva (exact-match 0,0540). |
| B1 (regresión logística) | Mejor macro-F1 de familia, pero pierde en el objetivo end-to-end y no separa los dos niveles de la jerarquía (sin oráculo de severidad). |
| B2 (árbol de decisión) | Baseline del notebook de referencia; exact-match 0,6316 y sin control de la cola larga. |
| C1 (LightGBM plano) | Mismo modelo que M1 sin la descomposición jerárquica: pierde 11 puntos de exact-match y 15 puntos de macro-F1 combinado. |

## Limitaciones de la selección

- **Sin tuning extensivo:** la búsqueda es una grilla reducida de 4 configuraciones de familia y 3 de severidad (`FAMILY_GRID`, `SEVERITY_GRID` en `grd/train.py`), no una búsqueda exhaustiva.
- **Búsqueda en un solo split:** las configuraciones se comparan en folds 1–3 → fold 4; la CV de 4 folds solo evalúa la configuración ya elegida.
- **Presupuesto de cómputo:** la corrida `--cv` registrada duró 876,8 s (14,6 min) con presupuesto declarado de 90 min y sin recortes (`budget.decisions` vacío en `reports/run_manifest.json`).
- **`--refit-full` no se ejecutó:** el bundle publicado (`models/final/hierarchical_model.joblib`) se entrenó en los folds 1–4, no en el 100 % de las filas.
- **Sin pérdida cost-sensitive:** la severidad se modela como clasificación de 3 clases, no como variable ordinal, y el Peso v31 entra solo como métrica.
