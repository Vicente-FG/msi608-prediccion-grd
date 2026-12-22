# ADR 0003 — Selección del modelo final (M2: MLP jerárquico en PyTorch)

- **Estado:** aceptada (revisada el 2026-12-22; la versión del 2026-12-20 elegía M1)
- **Fecha:** 2026-12-22
- **Implementación:** `grd/train.py` (`default_candidates`, `run_cv`, `rank_candidates`, `build_final_metadata`), `grd/nn.py` (`HierarchicalMLP`, `CourseLSTM`), `grd/models.py`, `models/final/metadata.json`, `reports/results/tables/model_comparison.csv`
- **ADRs relacionadas:** ADR 0001 (target jerárquico), ADR 0002 (fuga y validación)

## Contexto

Se evaluaron **siete** candidatos con el mismo `FeatureSpec`, las mismas particiones y el
mismo protocolo (`scripts/02_train.py --cv`): los cinco candidatos de la versión anterior
de este ADR (B0, B1, B2, C1, M1) más dos candidatos neuronales:

* **M2 — MLP jerárquico en PyTorch** (`grd/nn.py::HierarchicalMLP`): la misma matriz
  dispersa del `FeatureSpec` (6.231 columnas) convertida a tensor disperso de torch,
  trunk denso 6.231 → 256 → 128 (ReLU, dropout 0,2) y dos cabezas: familia (210 clases)
  y severidad (3 clases) condicionada al one-hot de la familia (verdadera en
  entrenamiento, candidata en inferencia, igual que M1).
* **M3 — LSTM del notebook del curso, corregido** (`grd/nn.py::CourseLSTM`):
  `Embedding(64) → LSTM(32)` sobre la secuencia de 65 códigos
  (`Diag01..35` + `Proced01..30`), con vocabulario ajustado **solo con train**, el
  split del proyecto, el objetivo jerárquico y la regla de producto.

La decisión conjunta la toman `grd/metrics.py::rank_combined` y `predict_combined`
(regla de producto sobre las top-5 familias con la máscara de los 526 pares
observados); no se modificó `grd/metrics.py` ni `grd/features.py`.

## Decisión

**Regla de selección (sin cambios respecto de la versión del 2026-12-20):**
desempeño end-to-end del GRD, es decir exact-match del GRD + macro-F1 combinado +
macro-F1 de severidad, con consistencia jerárquica (el GRD predicho siempre es un par
familia-severidad válido).

**Sobre qué métricas se decide:** el fold 0 no se usó para entrenar ni para ajustar
hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa
que se publica, pero esa evaluación **no interviene** en la elección del modelo final, que se
toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003). Toda la iteración
ocurre en los folds 1–4.

**Operacionalización:** suma de los tres términos (los tres en [0, 1]), con desempate
por exact-match y luego por nombre del modelo. La puntuación y el ranking completo
quedan en `reports/results/metrics.json` (`selection.ranking`) y en
`reports/run_manifest.json`, con `selection.source = "cv_folds_1_4"`: el ranking publicado es el
de la validación cruzada, que es el que decide.

**Modelo final: M2**, el MLP jerárquico de ADR 0001, con la configuración fijada por
el plan (no hay búsqueda de hiperparámetros para los candidatos neuronales):

| Parámetro | Valor |
|---|---|
| Trunk | `Linear(6.231 → 256)` → ReLU → Dropout(0,2) → `Linear(256 → 128)` → ReLU → Dropout(0,2) |
| Cabeza de familia | `Linear(128 → 210)` |
| Cabeza de severidad | `Linear(128 + 210 → 64)` → ReLU → Dropout(0,2) → `Linear(64 → 3)` |
| Optimizador | AdamW, `lr` 1e-3, `weight_decay` 1e-4 |
| Lotes / épocas / paciencia | batch 128, máximo 60 épocas, early stopping con paciencia 12 |
| Criterio de early stopping | macro-F1 combinado de validación (regla de producto de despliegue) |
| Pesos de muestra | ∝ 1/√frecuencia, **desactivados** (el desbalance se mide con macro-F1 y top-k) |
| Semilla / dispositivo | 42 / `auto` (CUDA si hay GPU; CPU en el CI de GitHub) |
| Entrenamiento final | 54 épocas = mediana de las mejores épocas de los 4 folds (52, 59, 56, 42) |
| Decisión | producto sobre las top-5 familias con la máscara de pares válidos |

### Tabla de los siete candidatos (test, fold 0, n = 2.910)

| Candidato | Descripción | Exact-match GRD | Macro-F1 familia | Macro-F1 severidad (cascada) | Macro-F1 combinado | MAE Peso v31 |
|---|---|---|---|---|---|---|
| B0 | Dummy: familia más frecuente + severidad prior global | 0,0540 | 0,0009 | 0,2226 | 0,0003 | 0,5123 |
| B1 | Regresión logística multinomial dispersa (526 clases GRD, `class_weight='balanced'`) | 0,6691 | 0,5392 | 0,7621 | 0,3680 | 0,1341 |
| B2 | Árbol de decisión (baseline del notebook de referencia) | 0,6316 | 0,4155 | 0,7281 | 0,2722 | 0,1740 |
| C1 | LightGBM plano sobre las 526 clases GRD | 0,6698 | 0,4264 | 0,7661 | 0,3004 | 0,1350 |
| M1 | LightGBM jerárquico encadenado (familia 210 + severidad 3) | 0,7818 | 0,4644 | 0,9096 | 0,4503 | 0,0885 |
| **M2** | **MLP jerárquico en PyTorch (trunk 6.231→256→128)** | **0,8533** | **0,6468** | **0,9156** | **0,5911** | **0,0719** |
| M3 | LSTM del curso corregido (`Embedding` → `LSTM(32)`) | 0,5574 | 0,1510 | 0,8874 | 0,1536 | 0,1634 |

### Ranking publicado: criterio de selección sobre la validación cruzada (artefacto publicado)

Este es el ranking que quedó registrado en `reports/results/metrics.json` (`selection.ranking`) y en
`reports/run_manifest.json`, con `selection.source = "cv_folds_1_4"`: se calcula sobre las métricas
de validación cruzada de los folds 1–4, que son las que **deciden**.

| Puesto | Modelo | Exact-match | Macro-F1 combinado | Macro-F1 severidad | Suma |
|---|---|---|---|---|---|
| 1 | **M2** | 0,8290 | 0,5614 | 0,9070 | **2,2975** |
| 2 | M1 | 0,7517 | 0,4063 | 0,8923 | 2,0502 |
| 3 | B1 | 0,6425 | 0,3137 | 0,7387 | 1,6949 |
| 4 | C1 | 0,6453 | 0,2694 | 0,7451 | 1,6598 |
| 5 | B2 | 0,6136 | 0,2493 | 0,7085 | 1,5714 |
| 6 | M3 | 0,4704 | 0,0987 | 0,8540 | 1,4231 |
| 7 | B0 | 0,0563 | 0,0003 | 0,2229 | 0,2795 |

### Referencia: el mismo criterio calculado sobre el fold 0 de test

Estas puntuaciones **no deciden** —el fold 0 no interviene en la elección— y se conservan solo como
referencia histórica. Con ellas el orden es el mismo, lo que confirma que la elección no depende
del fold de test:

| Modelo | Exact-match | Macro-F1 combinado | Macro-F1 severidad | Suma |
|---|---|---|---|---|
| M2 | 0,8533 | 0,5911 | 0,9156 | 2,3599 |
| M1 | 0,7818 | 0,4503 | 0,9096 | 2,1417 |
| B1 | 0,6691 | 0,3680 | 0,7621 | 1,7991 |
| C1 | 0,6698 | 0,3004 | 0,7661 | 1,7362 |
| B2 | 0,6316 | 0,2722 | 0,7281 | 1,6319 |
| M3 | 0,5574 | 0,1536 | 0,8874 | 1,5984 |
| B0 | 0,0540 | 0,0003 | 0,2226 | 0,2769 |

### Validación cruzada de 4 folds sobre el desarrollo (media ± sd)

| Candidato | Exact-match | Macro-F1 familia | Macro-F1 severidad | Macro-F1 combinado | Exact-match OOF |
|---|---|---|---|---|---|
| B0 | 0,0563 ± 0,0031 | 0,0008 ± 0,0000 | 0,2229 | 0,0003 | 0,0563 |
| B1 | 0,6425 ± 0,0145 | 0,5073 ± 0,0077 | 0,7387 | 0,3137 | 0,6425 |
| B2 | 0,6136 ± 0,0110 | 0,4023 ± 0,0108 | 0,7085 | 0,2493 | 0,6136 |
| C1 | 0,6453 ± 0,0105 | 0,3954 ± 0,0093 | 0,7451 | 0,2694 | 0,6453 |
| M1 | 0,7517 ± 0,0065 | 0,4388 ± 0,0083 | 0,8923 | 0,4063 | 0,7517 |
| **M2** | **0,8290 ± 0,0051** | **0,6268 ± 0,0114** | **0,9070** | **0,5614** | **0,8290** |
| M3 | 0,4704 ± 0,0198 | 0,1048 ± 0,0098 | 0,8540 | 0,0987 | 0,4704 |

La ventaja de M2 no es un artefacto del fold de test: aparece en los cuatro folds de
desarrollo (exact-match 0,8290 ± 0,0051 frente a 0,7517 ± 0,0065 de M1).

Aplicando el criterio de selección (suma de exact-match + macro-F1 combinado + macro-F1 de
severidad) sobre las métricas de CV, **M2 gana las tres**: exact-match 0,8290 frente a 0,7517 de
M1, macro-F1 combinado 0,5614 frente a 0,4063 y macro-F1 de severidad 0,9070 frente a 0,8923. El
ganador es, por tanto, el mismo con cualquiera de las dos referencias, y el ranking publicado es el
de la CV (2,2975 frente a 2,0502 de M1).

## Trade-off honesto: M2 frente a M1

M2 **gana en las cinco métricas** informadas: exact-match del GRD (0,8533 frente a
0,7818 de M1; +7,2 puntos), macro-F1 de familia (0,6468 frente a 0,4644; +18,2 puntos),
macro-F1 combinado (0,5911 frente a 0,4503; +14,1 puntos), macro-F1 de severidad
(0,9156 frente a 0,9096; +0,6 puntos) y MAE del Peso v31 (0,0719 frente a 0,0885).
No hay trade-off que declarar: M2 domina a M1 en el fold de test y en los cuatro folds
de desarrollo.

M2 sí tiene un costo operativo que M1 no tiene: **depende de torch y de una GPU para
reproducir la corrida exactamente** (ver *Limitaciones*), y su curva de aprendizaje
muestra sobreajuste marcado (la entropía cruzada de entrenamiento baja a 0,02 mientras
la de validación sube a ~0,67; el modelo se memoriza el desarrollo y aun así mejora el
macro-F1 de validación, que es lo que se vigila). El equipo queda así: M1 es más
simple de auditar y de reentrenar; M2 es más exacto en el objetivo del proyecto.

## Alternativas descartadas como modelo final

| Candidato | Motivo |
|---|---|
| B0 (dummy) | Línea base de referencia; sin capacidad predictiva (exact-match 0,0540). |
| B1 (regresión logística) | Gana a M1 en macro-F1 de familia pero pierde en el objetivo end-to-end (exact-match 0,6691) y no separa los dos niveles de la jerarquía. |
| B2 (árbol de decisión) | Baseline del notebook de referencia; exact-match 0,6316 y sin control de la cola larga. |
| C1 (LightGBM plano) | Mismo modelo que M1 sin la descomposición jerárquica: pierde 18 puntos de exact-match frente a M2. |
| M1 (LightGBM jerárquico) | Superado por M2 en las cinco métricas; **se conserva su artefacto** en `models/final/hierarchical_lgbm.joblib` con `models/final/metadata_lgbm.json`. |
| M3 (LSTM del curso corregido) | La arquitectura del curso, con las correcciones de fuga, split y objetivo jerárquico, no alcanza el desempeño: macro-F1 de familia 0,1510 y exact-match 0,5574. Con 8.736 filas de entrenamiento, 210 clases y una secuencia de 65 tokens, la red no alcanza a modelar las interacciones entre códigos que sí captura el MLP denso. |

## Conservación del artefacto de M1

Al cambiar el modelo final, el bundle de M1 **no se borra**: se publica como
`models/final/hierarchical_lgbm.joblib` (13,38 MB (12,76 MiB; 13.380.315 bytes)) con su metadatos en
`models/final/metadata_lgbm.json`. El bundle del modelo final es
`models/final/hierarchical_model.joblib` (M2, 6,37 MB (6,08 MiB; 6.372.641 bytes)) con
`models/final/metadata.json`.
La publicación la hace `grd/train.py::run_cv` después de aplicar el criterio de
selección, no a mano.

## Limitaciones de la selección

- **Reproducibilidad en GPU solo hasta precisión numérica.** En GPU la reproducibilidad es solo
  numérica: comparando las dos corridas con la misma semilla, ambas versionadas en
  `reports/results/logs/02_train_cv.jsonl` y `reports/results/logs/02_train_cv_run1.jsonl`, la
  diferencia máxima por fold es de 0,008 en exact-match y 0,017 en macro-F1 de familia, de 0,017 y
  0,040 en el fold de test y de 0,0001 y 0,0003 en las métricas OOF agregadas; la ablación
  regenerada varía hasta 0,0094 en macro-F1 de familia y 0,0112 en el MAE del peso, cifras leídas del
  log versionado `reports/results/logs/03_evaluate.jsonl` (las dos corridas de M2 registradas ahí).
  La variación proviene de las reducciones no deterministas de CUDA y del redondeo al elegir la
  época de early stopping. En CPU la reproducibilidad es exacta desde que se corrigió el orden de la
  siembra (la semilla se fija antes de construir el modelo): lo verifican
  `tests/test_nn.py::test_initial_weights_depend_only_on_the_model_seed` y
  `::test_trained_weights_are_reproducible_with_the_same_seed`. La **decisión es robusta**: M2 gana
  el criterio en ambas corridas (2,2975 frente a los 2,0502 de M1 en el ranking de CV; 2,3599 frente
  a 2,1417 si se calcula sobre el fold 0, que es solo referencia).
- **El bundle publicado se entrenó antes del arreglo del orden de la siembra.** El bundle de
  `models/final/hierarchical_model.joblib` es el artefacto de la corrida versionada y sus métricas
  son las que se reportan, pero se entrenó antes de que la semilla se fijara antes de construir el
  modelo: su inicialización siguió el estado global de la RNG del proceso y ese artefacto concreto
  no puede reproducirse bit a bit desde su inicialización. Desde esa versión, el entrenamiento con
  la misma semilla y en el mismo dispositivo es determinista, con la salvedad de que en GPU la
  variabilidad numérica entre corridas se mantiene por el orden de las operaciones en coma flotante.
- **Sin búsqueda de hiperparámetros para M2 y M3.** La arquitectura, el optimizador y el
  early stopping son los fijados por el plan; solo se eligieron las épocas del
  reentrenamiento final (mediana de las mejores de los 4 folds). Una búsqueda mayor
  (capas, ancho, `lr`, regularización) probablemente mejoraría a M2.
- **Sobreajuste de M2.** La entropía cruzada de entrenamiento cae por debajo de 0,05
  (memorización del desarrollo) mientras la de validación sube; el modelo se apoya en
  la memorización de combinaciones de códigos que el LightGBM de M1 no captura igual.
  Falta regularización explícita (early stopping más agresivo, `weight_decay` mayor,
  data augmentation) y no se exploró.
- **Pesos de muestra no activados.** El flag `class_weight_sqrt` (pesos ∝ 1/√frecuencia)
  existe pero está **desactivado por defecto**: el desbalance se mide con macro-F1 y
  top-k y no se compensa a ciegas. Queda como línea de trabajo.
- **Búsqueda en un solo split.** La grilla de M1 (4 configuraciones de familia y 3 de
  severidad) se compara en folds 1–3 → fold 4; la CV de 4 folds solo evalúa la
  configuración ya elegida.
- **Presupuesto de cómputo.** La corrida `--cv` publicada duró 1.072 s (17,9 min) con un
  presupuesto declarado de 180 min y sin recortes (`budget.decisions` vacío en
  `reports/run_manifest.json`). Tiempos de ajuste: M2 105,7 s en CV + 20,8 s final;
  M3 92,4 s + 20,1 s; M1 117,9 s + 27,2 s (todos en RTX 5060; los candidatos
  LightGBM y lineales en CPU).
- **`--refit-full` no se ejecutó:** el bundle publicado se entrenó en los folds 1–4, no
  en el 100 % de las filas.
- **Sin pérdida cost-sensitive:** la severidad se modela como clasificación de 3 clases,
  no como variable ordinal, y el Peso v31 entra solo como métrica.
- **M3 queda como línea de trabajo, no como candidato final.** Con más datos, más
  señal demográfica en la secuencia o una arquitectura de secuencias por paciente
  (variasripciones) podría acercarse; en el estado actual del dataset es claramente
  inferior.
