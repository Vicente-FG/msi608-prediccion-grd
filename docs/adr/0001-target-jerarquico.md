# ADR 0001 — Target jerárquico: familia + severidad

- **Estado:** aceptada (el punto 2 —modelo final— fue supersedido por el ADR 0003; ver la nota de supersesión)
- **Fecha:** 2026-12-20
- **Implementación:** `grd/data.py` (`add_targets`), `grd/models.py` (`HierarchicalModel`), `grd/metrics.py` (`rank_combined`, `predict_combined`)
- **ADRs relacionadas:** ADR 0002 (fuga y validación), ADR 0003 (selección de modelo)

## Nota de supersesión (2026-12-22)

El **punto 2 de la Decisión** —"Modelo final M1 = dos LightGBM encadenados"— queda **supersedido por el
ADR 0003**, que fija como modelo final a **M2, el MLP jerárquico en PyTorch** (candidatos B0, B1, B2, C1,
M1, M2 y M3; M2 gana el criterio de selección con exact-match 0,8533, macro-F1 combinado 0,5911 y
macro-F1 de severidad 0,9156 en el fold 0 de test). La decisión original **no se reescribe**: este ADR
queda como registro de lo que se decidió el 2026-12-20.

Lo que **sigue vigente** es el **target jerárquico** (punto 1: `family` = 5 primeros dígitos, `severity` =
último dígito, GRD = familia ⊕ severidad) y la **decisión conjunta por regla de producto** (punto 3:
`rank_combined` con las top-5 familias y la máscara de los 526 pares observados), porque M2 los comparte
sin cambios con M1: `grd/data.py` y `grd/metrics.py` no se modificaron al cambiar de modelo final.

**Las cifras de este ADR son las de M1** (la corrida de M1: exact-match 0,7818, macro-F1 combinado
0,4503, top-5 de familia 0,9392) y quedan como histórico. Las cifras vigentes del modelo final están en
el ADR 0003, en `docs/model_card.md` y en `reports/results/`.

## Contexto

El GRD asignado a un egreso hospitalario chileno es un código de 6 dígitos con estructura interna: los 5 primeros dígitos identifican la **familia** (grupo clínico) y el último dígito el **nivel de severidad** (1, 2, 3). En el dataset del proyecto (14.561 egresos) esa estructura se mide así:

| Hecho | Valor |
|---|---|
| GRD distintos | 526 |
| Familias (5 primeros dígitos) | 210 |
| Severidades (último dígito) | 3 → 7.314 (50,23 %) / 3.451 (23,70 %) / 3.796 (26,07 %) |
| Familias con 2 o más niveles de severidad | 178 de 210 |
| Familias con un solo nivel | 32 (21 de ellas con una sola fila) |
| Clase más frecuente | 146101 PH CESÁREA — 813 filas (5,58 %) |
| Clases con 1 ejemplo / menos de 5 / menos de 10 | 76 / 199 / 297 |
| Códigos que cubren el 80 % de los egresos | 119 |

Un clasificador plano sobre 526 clases debe aprender 526 fronteras de decisión con 76 clases de un solo ejemplo. El desbalance hace que la accuracy sea engañosa (la clase mayoritaria es 5,58 %) y que el macro-F1 tenga un techo muy por debajo de 1,0.

## Decisión

1. **Target jerárquico.** `grd_code` (6 dígitos) se descompone en `family = grd_code[:5]` y `severity = int(grd_code[5])`; el GRD se reconstruye como familia ⊕ severidad (`grd/data.py::add_targets`).
2. **Modelo final M1 = dos LightGBM encadenados** (`grd/models.py::HierarchicalModel`):
   - `P1(familia | x)` — multiclase de 210 clases sobre las features del `FeatureSpec`;
   - `P2(severidad | x, familia)` — multiclase de 3 clases sobre las mismas features más el one-hot de la familia (familia verdadera en entrenamiento, familia candidata en inferencia).
3. **Decisión conjunta por regla de producto** (`grd/metrics.py::rank_combined`): se toman las top-5 familias de `P1`, se evalúa `P2` en cada una, se anulan los pares (familia, severidad) que no existen entre los 526 pares observados y se elige el argmax de `P1(f) · P2(s | f)`. El GRD predicho es siempre un par válido.

## Alternativas descartadas

| Alternativa | Por qué se descartó |
|---|---|
| Clasificador plano de 526 clases | Se conserva como candidato de comparación (C1 LightGBM plano, B1 regresión logística, B2 árbol de decisión). En test su exact-match del GRD es 0,6698 / 0,6691 / 0,6316 frente a 0,7818 de M1, y su macro-F1 combinado 0,3004 / 0,3680 / 0,2722 frente a 0,4503. |
| Regresión del Peso v31 o del precio FONASA | El peso es consecuencia del GRD ya asignado, no un objetivo clínico independiente, y `Peso v31` y el precio están prohibidos como features (ADR 0002). Se usan solo como métrica de impacto (MAE y tasa de error ponderada). |
| Subconjunto de 3 clases del notebook de referencia | `dataset/analisis_base.ipynb` restringe el problema a la familia 14610 (GRD 146101, 146102 y 146103) y entrena una red LSTM y un árbol de decisión con `train_test_split(random_state=0)`. Se descartó porque no cubre las 526 clases del enunciado y porque su partición aleatoria no controla la fuga por duplicados. De ahí se conserva el árbol como baseline B2. |

## Consecuencias

**Positivas**

- 210 + 3 clases en lugar de 526: menos parámetros por clase y mejor desempeño end-to-end (exact-match 0,7818 frente a 0,6698 del mejor plano; macro-F1 combinado 0,4503 frente a 0,3680).
- La máscara de pares válidos garantiza por construcción que el modelo nunca devuelve un GRD inexistente; `tests/test_train_smoke.py` lo verifica sobre el bundle guardado y recargado.
- Métricas por nivel: familia (accuracy, macro-F1, top-3, top-5), severidad (cascada, oráculo con familia verdadera, marginal) y combinado (exact-match, macro-F1, top-3), más MAE y tasa de error del Peso v31.

**Negativas y límites**

- El argmax conjunto está restringido a las top-5 familias de `P1` por coste de inferencia: si la familia verdadera no está en el top-5, el GRD es incorrecto. El top-5 de familia es 0,9392, de modo que el exact-match tiene un techo aproximado de 0,94.
- 32 familias tienen un solo nivel de severidad: en ellas el segundo nivel no aporta información.
- `P2` se entrena con la familia verdadera y se usa con la familia candidata (desajuste entrenamiento/inferencia, mitigado por la regla de producto y por la métrica de oráculo).
- `top_k = 5` es un hiperparámetro de inferencia, no de entrenamiento.
