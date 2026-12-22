# Model card — M2: MLP jerárquico en PyTorch (familia + severidad)

- **Proyecto:** MSI608 — Proyecto 1: Predicción del GRD (UNAB)
- **Versión del artefacto:** `models/final/hierarchical_model.joblib` (6,37 MB (6,08 MiB; 6.372.641 bytes)) con `models/final/metadata.json`
- **Artefacto conservado del modelo anterior:** `models/final/hierarchical_lgbm.joblib` (M1, LightGBM jerárquico, 13,38 MB (12,76 MiB; 13.380.315 bytes)) con `models/final/metadata_lgbm.json`
- **Fecha del entrenamiento:** 2026-12-22 (commit `99f5ec1` según `metadata.json`)
- **Última verificación:** 2026-12-22

## 1. Detalles del modelo

| Aspecto | Valor |
|---|---|
| Arquitectura | Red neuronal jerárquica en PyTorch: trunk denso `Linear(6.231 → 256)` → ReLU → Dropout(0,2) → `Linear(256 → 128)` → ReLU → Dropout(0,2) |
| Cabezas | Familia: `Linear(128 → 210)`. Severidad: `Linear(128 + 210 → 64)` → ReLU → Dropout(0,2) → `Linear(64 → 3)`, con el one-hot de la familia (verdadera en entrenamiento, candidata en inferencia) |
| Decisión | Regla de producto sobre las top-5 familias de `P1`, con máscara de los 526 pares (familia, severidad) observados; GRD = familia ⊕ severidad |
| Features | 6.231 columnas dispersas (`csr`, `float32`) del `FeatureSpec` del proyecto, convertidas a tensor disperso de torch; el bloque numérico se escala con divisores fijos (edad/100, n_diag/35, n_proced/30) plegados en la primera capa |
| Entrenamiento | AdamW, `lr` 1e-3, `weight_decay` 1e-4, batch 128, dropout 0,2, máximo 60 épocas, early stopping con paciencia 12 sobre el macro-F1 combinado de validación |
| Pesos de muestra | ∝ 1/√frecuencia, **desactivados** (el desbalance se mide con macro-F1 y top-k) |
| Semilla / dispositivo | 42 / `auto` (CUDA si hay GPU; el CI de GitHub corre en CPU sin cambios) |
| Entrenamiento final | 54 épocas (mediana de las mejores de los 4 folds de desarrollo: 52, 59, 56, 42) |
| Inferencia | `top_k = 5` familias candidatas; 0,05 s para las 2.910 filas de test (RTX 5060); 2,2 s para el LightGBM jerárquico M1 |
| Implementación | `grd/nn.py::HierarchicalMLP`, `grd/metrics.py::rank_combined`, `grd/predict.py` |

## 2. Uso previsto y fuera de alcance

**Previsto**

- Investigación académica: reproducir y auditar la asignación de GRD a partir de datos codificados de egreso.
- Docencia: comparar formulación jerárquica frente a clasificación plana sobre datos administrativos dispersos, y modelos de árboles frente a redes neuronales.

**Fuera de alcance**

- **No es predicción al ingreso.** El GRD se deriva de las mismas variables de entrada (diagnósticos, procedimientos, edad y sexo): el modelo reproduce el agrupador IR-GRD, no anticipa el GRD de un paciente que aún no egresó.
- **No es uso clínico ni administrativo real:** no debe usarse para asignar GRD a egresos reales, facturar ni auditar casos sin validación externa y sin revisión humana.
- No debe usarse fuera del case-mix del dataset: no hay validación externa.

## 3. Datos de entrenamiento y protocolo

- **Datos:** `dataset/dataset_elpino.csv`, 14.561 egresos × 68 columnas, sin PII (ver `docs/data_card.md`).
- **Partición:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sobre la familia, con `groups` = SHA-1 del vector crudo de entrada. Fold 0 = test (2.910 filas, 20 %), folds 1–4 = desarrollo (11.651 filas).
- **Candidatos evaluados:** siete (B0, B1, B2, C1, M1, M2 y M3) con el mismo `FeatureSpec`, las mismas particiones y el mismo protocolo (`scripts/02_train.py --cv`).
- **Selección de hiperparámetros:** grilla reducida (4 configuraciones de familia, 3 de severidad) evaluada en folds 1–3 → fold 4 para M1. **M2 y M3 no tienen búsqueda**: su configuración es la fijada por el plan; solo se eligió el número de épocas del reentrenamiento final.
- **Validación cruzada:** 4 folds rotando sobre los folds 1–4, con métricas OOF agrupadas.
- **Modelo final:** reentrenado en los folds 1–4. El fold 0 no se usó para entrenar ni para ajustar hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa que se publica, pero esa evaluación **no interviene** en la elección del modelo final, que se toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003).
- **Regla de selección (ADR 0003):** exact-match del GRD + macro-F1 combinado + macro-F1 de severidad (suma de los tres; desempate por exact-match). La elección se toma con las métricas de CV de los folds 1–4, donde M2 gana las tres: exact-match 0,8290 frente a 0,7517 de M1, macro-F1 combinado 0,5614 frente a 0,4063 y macro-F1 de severidad 0,9070 frente a 0,8923. El **ranking publicado** (`selection.ranking` en `metrics.json` y en `run_manifest.json`, con `selection.source = "cv_folds_1_4"`) es el de la validación cruzada: **2,2975 de M2**, 2,0502 de M1, 1,6949 de B1, 1,6598 de C1, 1,5714 de B2, 1,4231 de M3 y 0,2795 de B0. La puntuación calculada sobre el fold 0 de test (2,3599 para M2 frente a 2,1417 de M1) queda solo como referencia, no es la que decide.
- **Guarda de fuga:** `FeatureSpec` rechaza cualquier DataFrame que contenga `GRD`, `grd_code`, `grd_desc`, `family` o `severity`, y solo acepta las 67 columnas de entrada. `Peso v31`, precio FONASA, `TIPO_COD` y `CDM` nunca son features; el peso se usa solo como métrica.
- Detalle en `docs/adr/0002-fuga-y-validacion.md` y `docs/adr/0003-seleccion-de-modelo.md`.

## 4. Features

Bloques de `grd/features.py` (vocabularios aprendidos solo con las filas de entrenamiento; los códigos no vistos se ignoran en inferencia):

| Bloque | Contenido | Columnas (dataset completo) |
|---|---|---|
| `numeric` | `age`, `age_zero`, `age_gt100`, `sex_hombre`, `n_diag`, `n_proced`, `proc_trunc`, `diag_trunc` | 8 |
| `diag` | Multi-hot de los códigos CIE-10 de las 35 columnas `Diag` | 3.648 |
| `proced` | Multi-hot de los códigos CIE-9-MC de las 30 columnas `Proced` | 903 |
| `principal` | One-hot del `Diag 01` y del `Proced 01` | 1.491 + 528 |
| `chapters` | Conteos por capítulo CIE-10 (con fallback de capítulo `U`) y por capítulo y categoría CIE-9 | 24 + 18 + 100 |
| **Total** | | **6.720** (6.231 en el modelo final, entrenado en los folds 1–4) |

## 5. Métricas finales (fold 0 de test, n = 2.910)

**Nivel familia** (186 familias en la unión de etiquetas verdaderas y predichas; 181 presentes en el test)

| Métrica | Valor |
|---|---|
| Accuracy | 0,9110 |
| Macro-F1 | 0,6468 |
| F1 ponderado | 0,9032 |
| Top-3 | 0,9522 |
| Top-5 | 0,9601 |

**Nivel severidad** (3 clases)

| Métrica | Valor |
|---|---|
| Accuracy (cascada) | 0,9282 |
| Macro-F1 (cascada) | 0,9156 |
| Macro-F1 con oráculo (familia verdadera) | 0,9160 |
| Macro-F1 marginal | 0,9160 |
| F1 por clase | severidad 1: 0,9557 (1.459 filas) · severidad 2: 0,8565 (659) · severidad 3: 0,9345 (792) |

**Combinado (GRD completo)** (405 clases GRD en la unión de etiquetas verdaderas y predichas; 379 presentes en el test)

| Métrica | Valor |
|---|---|
| Exact-match del GRD | 0,8533 |
| Macro-F1 combinado | 0,5911 |
| F1 ponderado combinado | 0,8413 |
| Top-3 del GRD | 0,9326 |
| MAE del Peso v31 | 0,0719 |
| Tasa de error ponderada por peso | 0,1734 |

**Validación cruzada (4 folds sobre el desarrollo) y OOF agrupado**

| Métrica | CV (media ± sd) | OOF |
|---|---|---|
| Macro-F1 de familia | 0,6268 ± 0,0114 | 0,5741 |
| Macro-F1 de severidad (cascada) | 0,9070 ± 0,0088 | 0,9070 |
| Exact-match del GRD | 0,8290 ± 0,0051 | 0,8290 |
| Macro-F1 combinado | 0,5614 ± 0,0142 | 0,5076 |

## 6. Comparación de candidatos (test, fold 0)

| Candidato | Exact-match GRD | Macro-F1 familia | Macro-F1 severidad | Macro-F1 combinado | MAE Peso v31 |
|---|---|---|---|---|---|
| B0 — Dummy (familia más frecuente + severidad prior) | 0,0540 | 0,0009 | 0,2226 | 0,0003 | 0,5123 |
| B1 — Regresión logística multinomial (526 clases, `class_weight='balanced'`) | 0,6691 | 0,5392 | 0,7621 | 0,3680 | 0,1341 |
| B2 — Árbol de decisión (baseline del notebook) | 0,6316 | 0,4155 | 0,7281 | 0,2722 | 0,1740 |
| C1 — LightGBM plano (526 clases) | 0,6698 | 0,4264 | 0,7661 | 0,3004 | 0,1350 |
| M1 — LightGBM jerárquico encadenado | 0,7818 | 0,4644 | 0,9096 | 0,4503 | 0,0885 |
| **M2 — MLP jerárquico en PyTorch (modelo final)** | **0,8533** | **0,6468** | **0,9156** | **0,5911** | **0,0719** |
| M3 — LSTM del curso corregido (`Embedding` → `LSTM(32)`) | 0,5574 | 0,1510 | 0,8874 | 0,1536 | 0,1634 |

**Trade-off declarado:** M2 domina a M1 en las cinco métricas informadas (exact-match +7,2 puntos, macro-F1 de familia +18,2, macro-F1 combinado +14,1, macro-F1 de severidad +0,6 y MAE de peso −0,0166). No hay trade-off entre M2 y M1. El trade-off real es operativo: M2 depende de `torch` y de una GPU para reproducirse exactamente, y su curva de entrenamiento muestra sobreajuste marcado (ver *Limitaciones*). B1 sigue siendo el mejor en macro-F1 de familia entre los modelos sin descomposición jerárquica, pero pierde en el objetivo end-to-end. El criterio de selección es el desempeño del GRD completo (ADR 0003).

## 7. Ablación de features y error por rareza

**Ablación** (entrenada con **M2 — MLP jerárquico**, el candidato ganador del ADR 0003, en los folds 1–3 y evaluada en el fold 4 de validación; `reports/results/tables/results_ablation.csv`):

| Bloques | Macro-F1 familia | Macro-F1 severidad (cascada) | Exact-match GRD | MAE peso | Features |
|---|---|---|---|---|---|
| F0 — solo numéricas | 0,0453 | 0,5621 | 0,1914 | 0,4902 | 8 |
| F2 — numéricas + diagnósticos + procedimientos | 0,4840 | 0,8819 | 0,7293 | 0,1288 | 3.825 |
| F3 — F2 + diagnóstico y procedimiento principal | 0,6013 | 0,9035 | 0,8237 | 0,0970 | 5.482 |
| F4 — F3 + capítulos y categorías | 0,6231 | 0,9082 | 0,8316 | 0,0871 | 5.624 |

La ablación **sigue al candidato ganador**: `scripts/03_evaluate.py` reconstruye el `Candidate` del modelo final desde la configuración guardada en `metrics.json` (mismo código que el reentrenamiento final de `grd/train.py`), de modo que un cambio de ganador en el ADR 0003 se refleja en la ablación sin editar el script. Como M2 se entrena en GPU, estas cifras tienen variabilidad numérica entre corridas: la ablación regenerada varía hasta **0,0094 en macro-F1 de familia** y **0,0112 en el MAE del peso**, que son las diferencias máximas entre las dos corridas de M2 registradas en el log versionado `reports/results/logs/03_evaluate.jsonl`. En CPU la reproducibilidad es exacta.

**Error por rareza de la familia** (test, fold 0, modelo final M2):

| Ejemplos de la familia en el dataset | Familias | Filas | Accuracy de familia | Exact-match GRD | % de filas de test |
|---|---|---|---|---|---|
| 1–4 | 23 | 25 | 0,3600 | 0,3200 | 0,86 % |
| 5–19 | 66 | 176 | 0,5739 | 0,5284 | 6,05 % |
| 20–99 | 59 | 710 | 0,8563 | 0,7704 | 24,40 % |
| ≥ 100 | 33 | 1.999 | 0,9670 | 0,9180 | 68,69 % |

## 8. Limitaciones

1. **Fuga por construcción.** 14.394 de 14.405 vectores de entrada distintos mapean a un único GRD: las métricas miden fidelidad al agrupador, no predicción al ingreso.
2. **Ambigüedad neonatal.** 11 vectores (126 filas, todas con edad 0) corresponden a más de un GRD porque falta el peso al nacer; es un límite irreducible del exact-match.
3. **Cola larga.** 76 clases GRD tienen un solo ejemplo y 199 menos de 5; en las familias con 1–4 ejemplos el exact-match queda en 0,3200 y el macro-F1 no puede acercarse a 1,0.
4. **Cobertura del test.** El fold 0 contiene 181 familias y 379 clases GRD presentes (186 familias y 405 códigos en la unión de etiquetas verdaderas y predichas), no las 210 familias y 526 códigos del dataset.
5. **Techo de la regla de producto.** El argmax conjunto solo considera las top-5 familias de `P1` (top-5 de familia = 0,9601).
6. **Sin validación externa ni temporal.** No hay fecha de egreso ni datos de otro hospital; no se puede afirmar generalización.
7. **Reproducibilidad en GPU solo hasta precisión numérica.** En GPU la reproducibilidad es solo numérica: comparando las dos corridas con la misma semilla, ambas versionadas en `reports/results/logs/02_train_cv.jsonl` y `reports/results/logs/02_train_cv_run1.jsonl`, la diferencia máxima por fold es de **0,008 en exact-match** y **0,017 en macro-F1 de familia**, de **0,017 y 0,040 en el fold de test** y de **0,0001 y 0,0003 en las métricas OOF agregadas**; la ablación regenerada, leída del log versionado `reports/results/logs/03_evaluate.jsonl`, varía hasta **0,0094 en macro-F1 de familia** y **0,0112 en el MAE del peso**. En CPU la reproducibilidad es exacta: el orden de la siembra se corrigió para que la semilla se fije **antes** de construir el modelo, y lo verifican `tests/test_nn.py::test_initial_weights_depend_only_on_the_model_seed` y `::test_trained_weights_are_reproducible_with_the_same_seed`. La decisión es robusta: M2 gana el criterio en ambas corridas.
8. **Sobreajuste.** La entropía cruzada de entrenamiento de M2 baja de 3,94 a 0,02 mientras la de validación sube a ~0,67: el modelo memoriza el desarrollo. Falta regularización explícita (early stopping más agresivo, `weight_decay` mayor, augmentation).
9. **Sin búsqueda de hiperparámetros para M2.** La arquitectura y el optimizador son los fijados por el plan; solo se eligió el número de épocas del reentrenamiento final (mediana de las mejores de los 4 folds).
10. **Pesos de muestra desactivados.** El flag `class_weight_sqrt` (∝ 1/√frecuencia) existe pero está apagado: el desbalance se mide con macro-F1 y top-k y no se compensa a ciegas.
11. **Importancia de features no interpretable como en LightGBM.** La tabla de importancia usa la magnitud L1 de la primera capa densa (no el *gain* de LightGBM) y la columna `split` es cero.
12. **`--refit-full` no se ejecutó:** el bundle publicado se entrenó en los folds 1–4, no en el 100 % de las filas.
13. **El bundle publicado se entrenó antes del arreglo del orden de la siembra.** `models/final/hierarchical_model.joblib` es el artefacto de la corrida versionada y sus métricas son las que se reportan aquí, pero se entrenó antes de que la semilla se fijara antes de construir el modelo: su inicialización siguió el estado global de la RNG del proceso y ese artefacto concreto no puede reproducirse bit a bit desde su inicialización. Desde esa versión, el entrenamiento con la misma semilla y en el mismo dispositivo es determinista, con la salvedad de que en GPU la variabilidad numérica entre corridas se mantiene por el orden de las operaciones en coma flotante.

## 9. Consideraciones éticas

- El GRD determina el financiamiento hospitalario (peso relativo y precio base). Un error de clasificación tiene consecuencias administrativas y económicas; por eso se reportan MAE y tasa de error del Peso v31 junto con las métricas de clasificación, y no solo la accuracy.
- El modelo no debe usarse para auditar ni penalizar registros clínicos: sus errores se concentran en las clases raras, que son precisamente las menos frecuentes en la práctica.
- El dataset no tiene PII, pero contiene datos de salud; no debe intentarse la re-identificación (ver `docs/data_card.md`).
- Los resultados dependen del case-mix de una fuente no verificada y no deben presentarse como representativos del sistema hospitalario chileno.

## 10. Recomendaciones futuras

- Incorporar variables disponibles al ingreso (motivo de ingreso, gravedad inicial) para formular un problema realmente predictivo.
- Modelar la severidad como variable ordinal y evaluar una pérdida cost-sensitive ponderada por el Peso v31.
- Validación externa con datos de otro hospital y validación temporal cuando exista fecha de egreso.
- Búsqueda de hiperparámetros para M2 (capas, ancho, `lr`, regularización) y evaluación del efecto de `top_k` en el exact-match.
- Revisar el LSTM (M3) con más señal: secuencia por episodio, embedding de subpalabras o datos aumentados; hoy queda claramente por debajo del MLP.
- Ejecutar `--refit-full` si el modelo va a desplegarse (hoy el bundle cubre solo los folds 1–4).

## 11. Reproducción y artefactos

| Artefacto | Ruta |
|---|---|
| Bundle del modelo final (M2) | `models/final/hierarchical_model.joblib` |
| Metadatos del modelo final | `models/final/metadata.json` |
| Bundle conservado de M1 | `models/final/hierarchical_lgbm.joblib` (+ `metadata_lgbm.json`) |
| Métricas completas de la corrida | `reports/results/metrics.json` |
| Tabla comparativa de candidatos (7 filas, CV y test) | `reports/results/tables/model_comparison.csv` |
| Curvas de entrenamiento neuronal (M2, M3) | `reports/results/learning_curves.json`, `reports/results/figures/learning_curves_m2.png`, `learning_curves_m3.png` |
| Ablación (sobre M2) / rareza / por clase / importancia (magnitud L1 de M2) | `reports/results/tables/results_ablation.csv`, `error_by_rarity.csv`, `per_class_metrics.csv`, `feature_importance.csv` |
| Figuras (arquitectura de M2, ablación, importancia, confusión, rareza) | `reports/results/figures/architecture.png`, `ablation.png`, `feature_importance.png`, `confusion_severity.png`, `error_by_rarity.png` |
| Índices de las particiones | `reports/results/splits.json` |
| Manifiesto de corrida | `reports/run_manifest.json` |
| Ejemplo de predicción | `reports/results/example_prediction.json` |

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' .\scripts\02_train.py --cv --budget-minutes 180 --device auto
& '.\.venv\Scripts\python.exe' .\scripts\03_evaluate.py
& '.\.venv\Scripts\python.exe' .\scripts\04_figures.py
```

Comandos en `README.md` (sección *Reproducing the results*).
