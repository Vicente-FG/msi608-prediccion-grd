# ADR 0002 — Fuga por construcción y protocolo de validación

- **Estado:** aceptada
- **Fecha:** 2026-12-20
- **Implementación:** `grd/features.py` (`FORBIDDEN_COLUMNS`, `INPUT_COLUMNS`, `FeatureSpec.validate_frame`), `grd/train.py` (`group_hash`, `make_splits`, `run_cv`), `grd/metrics.py` (`score`)
- **ADRs relacionadas:** ADR 0001 (target jerárquico), ADR 0003 (selección de modelo)

## Contexto

**Fuga por construcción.** El GRD no es una variable observada de forma independiente: el agrupador IR-GRD lo deriva de los diagnósticos, los procedimientos, la edad y el sexo, que son exactamente las columnas de entrada del dataset. Verificado sobre las 14.561 filas:

| Hecho | Valor |
|---|---|
| Vectores de entrada distintos (edad, sexo, 35 diagnósticos, 30 procedimientos) | 14.405 |
| Vectores que mapean a un único GRD | 14.394 |
| Vectores que mapean a más de un GRD | 11 (126 filas) |
| Naturaleza de los 11 vectores | Todos con edad 0 (neonatales); GRD implicados: 074131, 158131, 158171, 164141, 224121 |
| Causa de la ambigüedad | El peso al nacer no está en el dataset y el agrupador lo utiliza en esos grupos |

Consecuencia: el modelo **reproduce el agrupador**; no predice el GRD al ingreso. Las métricas miden fidelidad al agrupador, no capacidad pronóstica.

**Duplicados.** 144 filas son duplicados exactos y 156 comparten vector de features con otra fila. Una partición aleatoria repartiría el mismo vector entre entrenamiento y prueba.

**Ausencia de fecha.** El dataset no tiene fecha de egreso ni identificador de paciente, por lo que no existe partición temporal posible.

## Decisión

1. **Features prohibidas.** Nunca son features: `GRD`, `grd_code`, `grd_desc`, `family`, `severity`, `Peso v31`, precio FONASA, `TIPO_COD` y `CDM`. Se implementa como guarda dura en `grd/features.py`: `FORBIDDEN_COLUMNS` más allowlist de las 67 columnas de entrada (`INPUT_COLUMNS`); `FeatureSpec.validate_frame` lanza `ValueError` si el DataFrame trae una columna del objetivo o una columna fuera de la allowlist. `weight_map` solo se usa en evaluación (`grd/metrics.py::score`). Cubierto por `tests/test_features.py` (guarda parametrizada sobre las cinco columnas prohibidas, allowlist y columnas extra) y por `tests/test_data.py` (integridad SHA-256 y contrato de columnas del CSV).
2. **Validación agrupada.** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sobre `family`, con `groups` = SHA-1 del vector crudo (`edad | sexo | códigos de diagnóstico | códigos de procedimiento`, en `grd/train.py::group_hash`). Ningún grupo se reparte entre folds; lo verifica `tests/test_train_smoke.py::test_splits_are_deterministic_and_grouped`.
3. **Fold 0 = test** (2.910 filas, 20 %); folds 1–4 = desarrollo (11.651 filas). La búsqueda de hiperparámetros usa folds 1–3 → fold 4; la CV de 4 folds rota sobre los folds 1–4 con métricas OOF agrupadas; el modelo final se reentrena en los folds 1–4. El fold 0 no se usó para entrenar ni para ajustar hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa que se publica, pero esa evaluación **no interviene** en la elección del modelo final, que se toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003). El reentrenamiento final usa la mediana de las mejores iteraciones de los folds: **54 épocas** para el modelo final M2 (MLP jerárquico en PyTorch) y, para el LightGBM jerárquico M1 que se conserva como artefacto de comparación, `n_estimators` = **119 para familia** y **133 para severidad** (`reports/results/metrics.json`, `candidates.M1.final_config`). Los índices por fold quedan versionados en `reports/results/splits.json`.
4. **Métricas y por qué.** macro-F1 (desbalance extremo: clase mayoritaria 5,58 %, 76 clases con un solo ejemplo), top-3 y top-5 de familia y de GRD (cola larga), exact-match del GRD (objetivo end-to-end) y MAE más tasa de error del Peso v31 (impacto financiero del error). El catálogo IR-GRD se usa como máscara de validez de pares (526) y como fuente de pesos.

## Alternativas descartadas

| Alternativa | Por qué se descartó |
|---|---|
| Split aleatorio estratificado o `StratifiedKFold` sin grupos | Reparte los 156 vectores duplicados entre entrenamiento y prueba: fuga directa. |
| Split temporal | No hay fecha de egreso en el dataset. |
| Eliminar las filas duplicadas | Se perderían clases raras (76 con un solo ejemplo) y se cambiaría la distribución del problema; se agrupa en lugar de eliminar. |
| Evaluar el fold 0 en cada iteración de diseño | El test dejaría de ser intocable y las cifras reportadas perderían validez. |

## Consecuencias

- Sin fuga entre folds por duplicados ni por vocabulario: el `FeatureSpec` se ajusta solo con las filas de entrenamiento (`grd/train.py::fit_candidate`).
- El fold 0 contiene 181 familias y 379 clases GRD presentes (186 familias y 405 códigos en la unión de etiquetas verdaderas y predichas, que es el espacio de etiquetas sobre el que se calcula el macro-F1), no las 210 familias y 526 códigos del dataset: las métricas macro de test tienen un techo menor que 1,0 y deben leerse junto con el análisis por rareza (`reports/results/tables/error_by_rarity.csv`).
- La fuga por construcción **no se puede eliminar** con este dataset: se declara como limitación en `docs/model_card.md` y `docs/data_card.md`. Las 11 ambigüedades neonatales (126 filas, 0,87 % del dataset) son un límite irreducible del exact-match.
- `--refit-full` (reentrenar en el 100 % de las filas, solo para despliegue) existe en `grd/train.py` pero **no se ejecutó**: el bundle publicado se entrenó en los folds 1–4.
