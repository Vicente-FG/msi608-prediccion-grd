# Model card — M1: LightGBM jerárquico encadenado (familia + severidad)

- **Proyecto:** MSI608 — Proyecto 1: Predicción del GRD (UNAB)
- **Versión del artefacto:** `models/final/hierarchical_model.joblib` (13,4 MB) con `models/final/metadata.json`
- **Fecha del entrenamiento:** 2026-12-20 (commit `ab24955` según `metadata.json`)
- **Última verificación:** 2026-12-20

## 1. Detalles del modelo

| Aspecto | Valor |
|---|---|
| Arquitectura | Dos LightGBM encadenados: `P1(familia | x)` multiclase de 210 clases y `P2(severidad | x, familia)` multiclase de 3 clases con one-hot de la familia |
| Decisión | Regla de producto sobre las top-5 familias de `P1`, con máscara de los 526 pares (familia, severidad) observados; GRD = familia ⊕ severidad |
| Features | 6.231 columnas dispersas (`csr`, `float32`) en el modelo final; 6.720 si el `FeatureSpec` se ajusta con el dataset completo |
| Hiperparámetros familia | `num_leaves` 31, `learning_rate` 0,1, `colsample_bytree` 0,3, `min_child_samples` 20, `reg_lambda` 1,0, `n_estimators` 119 |
| Hiperparámetros severidad | `num_leaves` 63, `learning_rate` 0,1, `colsample_bytree` 0,5, `min_child_samples` 10, `reg_lambda` 1,0, `n_estimators` 133 |
| Parámetros comunes | `subsample` 0,8, `subsample_freq` 1, `deterministic=True`, `force_col_wise=True`, `num_threads=4`, `random_state=42` |
| Inferencia | `top_k = 5` familias candidatas; 2,01 s para las 2.910 filas de test |
| Implementación | `grd/models.py::HierarchicalModel`, `grd/metrics.py::rank_combined`, `grd/predict.py` |

## 2. Uso previsto y fuera de alcance

**Previsto**

- Investigación académica: reproducir y auditar la asignación de GRD a partir de datos codificados de egreso.
- Docencia: comparar formulación jerárquica frente a clasificación plana sobre datos administrativos dispersos.

**Fuera de alcance**

- **No es predicción al ingreso.** El GRD se deriva de las mismas variables de entrada (diagnósticos, procedimientos, edad y sexo): el modelo reproduce el agrupador IR-GRD, no anticipa el GRD de un paciente que aún no egresó.
- **No es uso clínico ni administrativo real:** no debe usarse para asignar GRD a egresos reales, facturar ni auditar casos sin validación externa y sin revisión humana.
- No debe usarse fuera del case-mix del dataset: no hay validación externa.

## 3. Datos de entrenamiento y protocolo

- **Datos:** `dataset/dataset_elpino.csv`, 14.561 egresos × 68 columnas, sin PII (ver `docs/data_card.md`).
- **Partición:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sobre la familia, con `groups` = SHA-1 del vector crudo de entrada. Fold 0 = test (2.910 filas, 20 %), folds 1–4 = desarrollo (11.651 filas).
- **Selección de hiperparámetros:** grilla reducida (4 configuraciones de familia, 3 de severidad) evaluada en folds 1–3 → fold 4; criterio macro-F1 de validación con desempate por logloss.
- **Validación cruzada:** 4 folds rotando sobre los folds 1–4, con métricas OOF agrupadas.
- **Modelo final:** reentrenado en los folds 1–4 con `n_estimators` = mediana de las mejores iteraciones de los folds; evaluado una sola vez en el fold 0.
- **Nota sobre `models/final/metadata.json`:** `model.family_params` y `model.severity_params` registran la configuración de la búsqueda (`n_estimators` 300), mientras que `model.family_n_estimators` y `model.severity_n_estimators` registran las iteraciones del modelo desplegado (119 y 133). No son contradictorios: son campos distintos.
- **Guarda de fuga:** `FeatureSpec` rechaza cualquier DataFrame que contenga `GRD`, `grd_code`, `grd_desc`, `family` o `severity`, y solo acepta las 67 columnas de entrada. `Peso v31`, precio FONASA, `TIPO_COD` y `CDM` nunca son features; el peso se usa solo como métrica.
- Detalle en `docs/adr/0002-fuga-y-validacion.md` y `docs/adr/0003-seleccion-de-modelo.md`.

## 4. Features

Bloques de `grd/features.py` (vocabularios aprendidos solo con las filas de entrenamiento; los códigos no vistos se ignoran en inferencia):

| Bloque | Contenido | Columnas (dataset completo) |
|---|---|---|
| `numeric` | `age`, `age_zero`, `age_gt100`, `sex_hombre`, `n_diag`, `n_proced`, `proc_trunc`, `diag_trunc` | 8 |
| `diag` | Multi-hot de los códigos CIE-10 de las 35 columnas `Diag` | 3.648 |
| `proced` | Multi-hot de los códigos CIE-9-MC de las 30 columnas `Proced` | 903 |
| `principal` | One-hot de `Diag 01` y de `Proced 01` | 1.491 + 528 |
| `chapters` | Conteos por capítulo CIE-10 (con fallback de capítulo `U`) y por capítulo y categoría CIE-9 | 24 + 18 + 100 |
| **Total** | | **6.720** (6.231 en el modelo final, entrenado en los folds 1–4) |

## 5. Métricas finales (fold 0 de test, n = 2.910)

**Nivel familia** (183 familias presentes en test)

| Métrica | Valor |
|---|---|
| Accuracy | 0,8371 |
| Macro-F1 | 0,4644 |
| F1 ponderado | 0,8222 |
| Top-3 | 0,9175 |
| Top-5 | 0,9392 |

**Nivel severidad** (3 clases)

| Métrica | Valor |
|---|---|
| Accuracy (cascada) | 0,9220 |
| Macro-F1 (cascada) | 0,9096 |
| Macro-F1 con oráculo (familia verdadera) | 0,9111 |
| Macro-F1 marginal | 0,9096 |
| F1 por clase | severidad 1: 0,9511 (1.459 filas) · severidad 2: 0,8598 (659) · severidad 3: 0,9179 (792) |

**Combinado (GRD completo)** (397 clases GRD presentes en test)

| Métrica | Valor |
|---|---|
| Exact-match del GRD | 0,7818 |
| Macro-F1 combinado | 0,4503 |
| F1 ponderado combinado | 0,7668 |
| Top-3 del GRD | 0,8990 |
| MAE del Peso v31 | 0,0885 |
| Tasa de error ponderada por peso | 0,2297 |

**Validación cruzada (4 folds sobre el desarrollo) y OOF agrupado**

| Métrica | CV (media ± sd) | OOF |
|---|---|---|
| Macro-F1 de familia | 0,4388 ± 0,0083 | 0,3949 |
| Macro-F1 de severidad (cascada) | 0,8923 ± 0,0114 | 0,8923 |
| Exact-match del GRD | 0,7517 ± 0,0065 | 0,7517 |
| Macro-F1 combinado | 0,4063 ± 0,0133 | 0,3570 |

## 6. Comparación de candidatos (test, fold 0)

| Candidato | Exact-match GRD | Macro-F1 familia | Macro-F1 severidad | MAE Peso v31 |
|---|---|---|---|---|
| B0 — Dummy (familia más frecuente + severidad prior) | 0,0540 | 0,0009 | 0,2226 | 0,5123 |
| B1 — Regresión logística multinomial (526 clases, `class_weight='balanced'`) | 0,6691 | **0,5392** | 0,7621 | 0,1341 |
| B2 — Árbol de decisión (baseline del notebook) | 0,6316 | 0,4155 | 0,7281 | 0,1740 |
| C1 — LightGBM plano (526 clases) | 0,6698 | 0,4264 | 0,7661 | 0,1350 |
| **M1 — LightGBM jerárquico encadenado** | **0,7818** | 0,4644 | **0,9096** | **0,0885** |

**Trade-off declarado:** B1 supera a M1 en macro-F1 de familia (0,5392 frente a 0,4644) porque balancea las clases; M1 supera a B1 en el objetivo end-to-end (exact-match, macro-F1 combinado, severidad, top-3 y MAE de peso). El criterio de selección es el desempeño del GRD completo (ADR 0003).

## 7. Ablación de features y error por rareza

**Ablación** (entrenado en folds 1–3, evaluado en el fold 4 de validación):

| Bloques | Macro-F1 familia | Exact-match GRD | MAE peso | Features |
|---|---|---|---|---|
| F0 — solo numéricas | 0,0430 | 0,1746 | 0,5278 | 8 |
| F2 — numéricas + diagnósticos + procedimientos | 0,3427 | 0,6703 | 0,1344 | 3.825 |
| F3 — F2 + diagnóstico y procedimiento principal | 0,3663 | 0,7077 | 0,1278 | 5.482 |
| F4 — F3 + capítulos y categorías | 0,4447 | 0,7465 | 0,1048 | 5.624 |

**Error por rareza de la familia** (test, fold 0):

| Ejemplos de la familia en el dataset | Familias | Filas | Accuracy de familia | Exact-match GRD | % de filas de test |
|---|---|---|---|---|---|
| 1–4 | 23 | 25 | 0,1200 | 0,1200 | 0,86 % |
| 5–19 | 66 | 176 | 0,3011 | 0,2727 | 6,05 % |
| 20–99 | 59 | 710 | 0,7197 | 0,6507 | 24,40 % |
| ≥ 100 | 33 | 1.999 | 0,9350 | 0,8814 | 68,69 % |

## 8. Limitaciones

1. **Fuga por construcción.** 14.394 de 14.405 vectores de entrada distintos mapean a un único GRD: las métricas miden fidelidad al agrupador, no predicción al ingreso.
2. **Ambigüedad neonatal.** 11 vectores (126 filas, todas con edad 0) corresponden a más de un GRD porque falta el peso al nacer; es un límite irreducible del exact-match.
3. **Cola larga.** 76 clases GRD tienen un solo ejemplo y 199 menos de 5; en las familias con 1–4 ejemplos el exact-match cae a 0,1200 y el macro-F1 no puede acercarse a 1,0.
4. **Cobertura del test.** El fold 0 contiene 183 familias y 397 clases GRD, no las 526 del dataset.
5. **Techo de la regla de producto.** El argmax conjunto solo considera las top-5 familias de `P1` (top-5 de familia = 0,9392).
6. **Sin validación externa ni temporal.** No hay fecha de egreso ni datos de otro hospital; no se puede afirmar generalización.
7. **Búsqueda de hiperparámetros reducida** (4 y 3 configuraciones) y hecha en un solo split de validación; `--refit-full` (reentrenar en el 100 % de las filas) existe pero no se ejecutó.

## 9. Consideraciones éticas

- El GRD determina el financiamiento hospitalario (peso relativo y precio base). Un error de clasificación tiene consecuencias administrativas y económicas; por eso se reportan MAE y tasa de error del Peso v31 junto con las métricas de clasificación, y no solo la accuracy.
- El modelo no debe usarse para auditar ni penalizar registros clínicos: sus errores se concentran en las clases raras, que son precisamente las menos frecuentes en la práctica.
- El dataset no tiene PII, pero contiene datos de salud; no debe intentarse la re-identificación (ver `docs/data_card.md`).
- Los resultados dependen del case-mix de una fuente no verificada y no deben presentarse como representativos del sistema hospitalario chileno.

## 10. Recomendaciones futuras

- Incorporar variables disponibles al ingreso (motivo de ingreso, gravedad inicial) para formular un problema realmente predictivo.
- Modelar la severidad como variable ordinal y evaluar una pérdida cost-sensitive ponderada por el Peso v31.
- Validación externa con datos de otro hospital y validación temporal cuando exista fecha de egreso.
- Búsqueda de hiperparámetros más amplia y evaluación del efecto de `top_k` en el exact-match.
- Ejecutar `--refit-full` si el modelo va a desplegarse (hoy el bundle cubre solo los folds 1–4).

## 11. Reproducción y artefactos

| Artefacto | Ruta |
|---|---|
| Bundle del modelo | `models/final/hierarchical_model.joblib` |
| Metadatos del modelo | `models/final/metadata.json` |
| Métricas completas de la corrida | `reports/results/metrics.json` |
| Tabla comparativa de candidatos | `reports/results/tables/model_comparison.csv` |
| Ablación / rareza / por clase | `reports/results/tables/results_ablation.csv`, `error_by_rarity.csv`, `per_class_metrics.csv` |
| Índices de las particiones | `reports/results/splits.json` |
| Manifiesto de corrida | `reports/run_manifest.json` |
| Ejemplo de predicción | `reports/results/example_prediction.json` |

Comandos en `README.md` (sección *Reproducing the results*).
