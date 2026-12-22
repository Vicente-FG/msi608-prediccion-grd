# Guion — Presentación del Proyecto 1 (MSI608): Predicción del GRD

**Fecha de la versión:** 22 de diciembre de 2026 (actualización del deck con la corrida final) · **Duración total:** 10:00 exactos · **Formato:** 10 láminas 16:9

Archivo de la presentación: `docs/presentation/avance_2026-12-19.pptx`
Script que la genera: `scripts/05_build_presentation.py`

> **Nota de versión.** El archivo conserva el nombre del 19 de diciembre de 2026 porque el README y este guion lo referencian. El deck **se actualizó el 22 de diciembre de 2026** con la corrida final (`scripts/02_train.py --cv`, siete candidatos, test en el fold 0, n = 2.910). La versión del 19 de diciembre de 2026 usó las cifras preliminares de la corrida `--quick` y tenía a M1 (LightGBM jerárquico) como modelo candidato; **el modelo final es ahora M2, el MLP jerárquico en PyTorch** (ADR 0003). Todas las cifras de este guion salen de `reports/results/`.

---

## 1. Bloques de tiempo y expositor

| # | Lámina | Bloque | Duración | Expositor |
|---|---|---|---|---|
| 1 | Portada | 0:00 – 0:30 | 0:30 | [EXPOSITOR 1] |
| 2 | Introducción y problema | 0:30 – 1:45 | 1:15 | [EXPOSITOR 1] |
| 3 | Revisión bibliográfica | 1:45 – 3:00 | 1:15 | [EXPOSITOR 2] |
| 4 | Objetivo | 3:00 – 3:50 | 0:50 | [EXPOSITOR 2] |
| 5 | Metodología | 3:50 – 5:10 | 1:20 | [EXPOSITOR 2] |
| 6 | Análisis de datos: calidad | 5:10 – 6:20 | 1:10 | [EXPOSITOR 3] |
| 7 | Experimentos: comparación final | 6:20 – 7:40 | 1:20 | [EXPOSITOR 3] |
| 8 | Discusión | 7:40 – 8:40 | 1:00 | [EXPOSITOR 4] |
| 9 | Conclusión y siguientes pasos | 8:40 – 9:30 | 0:50 | [EXPOSITOR 4] |
| 10 | Referencias | 9:30 – 10:00 | 0:30 | [EXPOSITOR 4] |

Total: **10:00**. Si el tiempo aprieta, recortar la lámina 3 (bibliografía) a 1:00 y la 10 a 0:20.

---

## 2. Guion por lámina

### Lámina 1 — Portada (0:00–0:30 · [EXPOSITOR 1])

| Qué decir | |
|---|---|
| 1 | Presentarse: "Somos el equipo del Proyecto 1 de MSI608; hoy presentamos el trabajo final de la predicción del GRD." |
| 2 | Objetivo en una frase: "Predecir el GRD de egresos hospitalarios con un modelo jerárquico familia–severidad." |
| 3 | Aclarar el hito: "Este deck se actualizó el 22 de diciembre con la corrida final; la versión del 19 de diciembre, con la que revisamos avance, usaba cifras preliminares. El cierre de la entrega es el 4 de enero." |

**Transición:** "Partamos por qué es el GRD y por qué este problema importa."

### Lámina 2 — Introducción y problema (0:30–1:45 · [EXPOSITOR 1])

| Qué decir | |
|---|---|
| 1 | "El GRD agrupa egresos con consumo de recursos similar usando diagnósticos CIE-10, procedimientos CIE-9-MC, edad y sexo." |
| 2 | "En Chile se implementa con IR-GRD v3.1 de FONASA: cada GRD tiene peso relativo y precio base, y de ahí sale el financiamiento." |
| 3 | "La Norma Técnica N° 238 (Decreto 74 exento, 2024) exige agrupar con la familia GRD-IR versión 3.0 o superior." |
| 4 | "Nuestra tarea: asignar el GRD a partir de los datos codificados del egreso: 14.561 egresos × 68 columnas." |
| 5 | "Aclaración honesta: el GRD se deriva de las mismas variables de entrada; 14.394 de 14.405 vectores distintos mapean a un único GRD. Reproducimos el agrupador, no predecimos al ingreso." |

**Transición:** "Veamos qué ha hecho la literatura en este problema."

### Lámina 3 — Revisión bibliográfica (1:45–3:00 · [EXPOSITOR 2])

| Qué decir | |
|---|---|
| 1 | "Zhang et al. (2026) clasifican DRG con LightGBM sobre 134.189 pacientes: accuracy 0,9858 y F1 0,9856. Es el trabajo más cercano al nuestro." |
| 2 | "Nugroho et al. (2026) reconstruyen grupos de case-mix de 165.391 episodios usando solo CIE-10 + CIE-9-MC, con macro-F1 0,8738: nuestras variables bastan." |
| 3 | "Wang et al. (2024), DRG-LLaMA: al descomponer el DRG en base + CC/MCC el top-1 sube de 52,0 % a 67,8 % y 67,5 %. Esa es la evidencia a favor de nuestro enfoque jerárquico." |
| 4 | "Liu et al. (2021) entrenan un agrupador DRG basado en datos, con kappa > 0,6: se puede aprender el agrupamiento en vez de escribir reglas expertas." |
| 5 | "Cid et al. (2024) documentan la implementación del GRD en Chile entre 2001 y 2023. Brecha: no hay estudios publicados de predicción del GRD chileno con ML sobre datos administrativos." |
| 6 | "Las 22 referencias verificadas del proyecto (más la norma chilena) están en `docs/paper/refs.bib`; en la lámina 10 están las cinco que citamos." |

**Transición:** "Con esa evidencia, definimos el objetivo."

### Lámina 4 — Objetivo (3:00–3:50 · [EXPOSITOR 2])

| Qué decir | |
|---|---|
| 1 | "Objetivo general: predecir el GRD como familia (210 clases) + severidad (3 clases) a partir de CIE-10, CIE-9-MC, edad y sexo." |
| 2 | "Específico 1: pipeline reproducible de datos a evaluación, con semillas fijas." |
| 3 | "Específico 2: comparar siete candidatos en el mismo protocolo — dummy mayoritario, regresión logística dispersa, árbol de decisión, LightGBM plano, LightGBM jerárquico, MLP jerárquico en PyTorch y el LSTM del curso corregido." |
| 4 | "Específico 3: justificar features y entrada–salida: nunca usamos GRD, descripción, Peso v31, TIPO ni CDM como features." |
| 5 | "Específico 4: analizar desempeño y costo del error. Alcance: no es predecir al ingreso." |

**Transición:** "Cómo lo hacemos."

### Lámina 5 — Metodología (3:50–5:10 · [EXPOSITOR 2])

| Qué decir | |
|---|---|
| 1 | "Dataset: 14.561 egresos × 68 columnas, sin PII, sin fechas y sin ID; los nulos son el literal '-'." |
| 2 | "Target jerárquico: familia = primeros 5 dígitos (210 clases), severidad = último dígito (1/2/3); GRD = familia ⊕ severidad, 526 clases." |
| 3 | "Features: una matriz dispersa de 6.231 columnas del `FeatureSpec` — 3.385 códigos CIE-10, 843 CIE-9-MC, 1.853 de diagnóstico y procedimiento principal, 142 de capítulo y categoría, y 8 numéricas." |
| 4 | "Modelo final: M2, un MLP jerárquico en PyTorch. Entrada = esa matriz dispersa; trunk Linear(6.231→256) → ReLU → Dropout(0,2) → Linear(256→128) → ReLU → Dropout(0,2); cabeza de familia Linear(128→210) y cabeza de severidad Linear(128+210→64) → ReLU → Dropout(0,2) → Linear(64→3), condicionada al one-hot de la familia." |
| 5 | "La decisión es la regla de producto P(familia)·P(severidad\|familia) sobre las top-5 familias, con la máscara de los 526 pares observados. Entrenamiento: AdamW, lr 1e-3, batch 128, dropout 0,2, early stopping por el macro-F1 de validación, semilla 42, en la GPU RTX 5060 con PyTorch 2.14.1+cu130." |
| 6 | "Los siete candidatos compiten en el mismo protocolo: mismo `FeatureSpec` y mismos splits. El fold 0 no se usó para entrenar ni para ajustar hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa que se publica, pero esa evaluación no interviene en la elección del modelo final, que se toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003) (20 % de test, n = 2.910)." |
| 7 | "Justificación de features (ablación con la misma arquitectura M2, folds 1–3 → fold 4): solo numéricas dan macro-F1 de familia 0,0453 y exact-match 0,1914; +códigos de diagnóstico y procedimiento suben a 0,4840 y 0,7293; +diagnóstico y procedimiento principal a 0,6013 y 0,8237; y el bloque completo llega a 0,6231 y 0,8316: el peso está en los códigos, no en la demografía." |

**Transición:** "Antes de modelar, miramos la calidad de los datos."

### Lámina 6 — Análisis de datos: calidad (5:10–6:20 · [EXPOSITOR 3])

| Qué decir | |
|---|---|
| 1 | "Completitud: los nulos son el literal '-': 405.175 celdas de diagnóstico y 244.370 de procedimiento. Diag 01 y Proced 01 están completos; Diag 35 está vacío en 99,8 %." |
| 2 | "Correctitud: 144 filas duplicadas exactas y 156 con vector de features idéntico." |
| 3 | "Ambigüedad: 11 vectores (126 filas, todas neonatales con edad 0) mapean a más de un GRD por falta del peso al nacer." |
| 4 | "Outliers y truncamiento: 2 edades > 100 (filas 2589 y 6667), 99 filas > 90, 1.395 con edad 0 y 1.063 filas (7,3 %) con los 30 procedimientos llenos." |
| 5 | "Distribución: 526 GRD, la clase mayoritaria 146101 PH CESÁREA es 5,58 %, 76 clases tienen un solo ejemplo y 119 GRD cubren el 80 % de los egresos. Severidad: 1 = 50,2 %, 2 = 23,7 %, 3 = 26,1 %." |

**Transición:** "Con los datos listos, los experimentos finales."

### Lámina 7 — Experimentos: comparación final (6:20–7:40 · [EXPOSITOR 3])

| Qué decir | |
|---|---|
| 1 | "La corrida final evalúa los siete candidatos en el fold 0 de test (n = 2.910). El fold 0 no se usó para entrenar ni para ajustar hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa que se publica, pero esa evaluación no interviene en la elección del modelo final, que se toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003)." |
| 2 | "El ganador es M2, el MLP jerárquico: exact-match del GRD 0,8533, macro-F1 combinado 0,5911 y macro-F1 de severidad 0,9156. El LightGBM jerárquico M1 se queda en 0,7818, 0,4503 y 0,9096." |
| 3 | "El resto: LightGBM plano 0,6698, regresión logística 0,6691, árbol de decisión 0,6316, el LSTM del curso 0,5574 y el dummy 0,0540 de exact-match." |
| 4 | "La matriz de confusión de severidad de M2 acierta 97,6 % en severidad 1 (1.424 de 1.459), 83,3 % en severidad 2 (549 de 659) y 91,9 % en severidad 3 (728 de 792); el error se va sobre todo de 2 a 1." |
| 5 | "Las curvas de entrenamiento del MLP muestran el sobreajuste: la entropía cruzada de familia baja de 3,94 a 0,02 en entrenamiento mientras la de validación sube a ~0,67, aunque el macro-F1 de validación se estabiliza en ~0,63." |
| 6 | "Ejemplo real, fila 1 del test: GRD 184103 (MH SEPTICEMIA W/MCC) → predicho 184103, con P(familia) 0,9998 y P(severidad) 1,0000; las top-3 son 184103, 094103 y 041023." |
| 7 | "Costos: M2 tardó 105,7 s en la CV de 4 folds y 20,8 s en el reentrenamiento final en la RTX 5060; la corrida completa --cv duró 17,9 min. La inferencia sobre las 2.910 filas de test toma 0,05 s." |

**Transición:** "Qué significa esto y qué no."

### Lámina 8 — Discusión (7:40–8:40 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "En este problema tabular una red neuronal jerárquica gana al árbol potenciado: M2 domina a M1 en las cinco métricas informadas — exact-match 0,8533 frente a 0,7818, macro-F1 de familia 0,6468 frente a 0,4644, severidad 0,9156 frente a 0,9096, combinado 0,5911 frente a 0,4503 y MAE del Peso v31 0,0719 frente a 0,0885. No hay trade-off que declarar." |
| 2 | "La ventaja no es un artefacto del fold de test: en la CV de 4 folds M2 da 0,8290 ± 0,0051 de exact-match frente a 0,7517 ± 0,0065 de M1." |
| 3 | "El LSTM del curso corregido (M3) queda muy por debajo: exact-match 0,5574 y macro-F1 de familia 0,1510. Con 8.736 filas de entrenamiento, 210 clases y una secuencia de 65 tokens, la red no alcanza a modelar las interacciones entre códigos que sí captura el MLP denso; y no es un error de implementación: usa el mismo split, el mismo objetivo jerárquico y la misma regla de producto." |
| 4 | "El desbalance manda: el modelo acierta el 91,8 % del exact-match en las familias con 100 o más ejemplos (68,7 % de las filas de test) y solo el 32,0 % en las de 1 a 4 (0,9 % de las filas). Con 76 clases de un solo ejemplo, el macro-F1 no puede acercarse a 1,0." |
| 5 | "Y la fuga por construcción, que declaramos explícitamente: el GRD se deriva de las mismas variables de entrada, así que medimos fidelidad al agrupador, no predicción al ingreso. El modelo no sirve para uso clínico ni administrativo real." |

**Transición:** "Cerramos con lo aprendido y el plan."

### Lámina 9 — Conclusión y siguientes pasos (8:40–9:30 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "Conclusión 1: el problema está bien formulado y es reproducible — 526 GRD = 210 familias con hasta 3 niveles de severidad, con features 100 % disponibles en el egreso codificado." |
| 2 | "Conclusión 2: la formulación jerárquica es la apuesta, apoyada en DRG-LLaMA (top-1 de 52,0 % a 67,8 % / 67,5 %)." |
| 3 | "Conclusión 3: la validación agrupada por hash del vector de features evita la fuga por duplicados. El fold 0 no se usó para entrenar ni para ajustar hiperparámetros; el fold 0 se evalúa en los siete candidatos para alimentar la tabla comparativa que se publica, pero esa evaluación no interviene en la elección del modelo final, que se toma antes, con las métricas de validación cruzada de los folds 1–4 (ADR 0003)." |
| 4 | "Conclusión 4: el modelo final es M2, el MLP jerárquico en PyTorch: 0,8533 de exact-match del GRD, 0,6468 de macro-F1 de familia y 0,9156 de macro-F1 de severidad en el test, frente a 0,7818 / 0,4644 / 0,9096 del LightGBM jerárquico." |
| 5 | "Estado: el paper IEEE Access está escrito (6 páginas, cuerpo completo y 22 referencias verificadas) y listo para compilar en Overleaf; el repositorio público ya tiene el modelo final, el bundle de M1 conservado y los scripts del pipeline." |
| 6 | "Plan hasta el 4 de enero: compilar y subir el PDF, resolver la licencia y la cita del repositorio, y cerrar la entrega." |

**Transición:** "Las referencias quedan en la última lámina."

### Lámina 10 — Referencias (9:30–10:00 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "Cinco trabajos verificados con DOI, más la Norma Técnica N° 238 que define el marco chileno; el conjunto completo son 22 referencias verificadas en `docs/paper/refs.bib`." |
| 2 | "Los metadatos de cada referencia se verificaron contra la fuente primaria o un registro bibliográfico autorizado." |
| 3 | "Quedamos disponibles para preguntas." |

**Transición:** fin.

---

## 3. Checklist antes de presentar

- [ ] Abrir `docs/presentation/avance_2026-12-19.pptx` y comprobar que se ven las 10 láminas y que la portada dice "Resultados finales".
- [ ] Confirmar que las cifras de las láminas 6, 7, 8 y 9 coinciden con `reports/eda/tables/` y `reports/results/` (regenerar con `scripts/05_build_presentation.py` si cambió algo).
- [ ] Reemplazar los placeholders `[NOMBRE 1]…[NOMBRE 4]` de la portada por los nombres reales.
- [ ] Confirmar que los `[EXPOSITOR 1]…[EXPOSITOR 4]` de este guion coinciden con las personas presentes.
- [ ] Ensayar el tiempo completo: 10:00 exactos, con un cronómetro.
- [ ] Revisar que el equipo que proyecta tiene Segoe UI (si no, la plantilla cambia la tipografía).
- [ ] Tener a mano `reports/` por si preguntan por una cifra puntual.

---

## 4. Preguntas probables del profesor y respuesta corta

1. **¿Por qué un modelo jerárquico y no uno de 526 clases?**
   Porque el GRD tiene estructura: familia (5 primeros dígitos) + severidad (último dígito). Descomponer reduce el problema a 210 + 3 clases y la literatura lo respalda: DRG-LLaMA sube el top-1 de 52,0 % a 67,8 % / 67,5 % al separar base DRG y CC/MCC.

2. **¿Por qué macro-F1 y no accuracy?**
   Por el desbalance: la clase más frecuente (146101 PH CESÁREA) es 5,58 % de los egresos y 76 clases tienen un solo ejemplo. Un modelo que prediga siempre la clase mayoritaria tendría accuracy alto y macro-F1 cercano a cero.

3. **¿No hay fuga de datos?**
   No usamos GRD, descripción, Peso, TIPO ni CDM como features. La fuga que sí existe es por construcción del problema: el GRD se deriva de las variables de entrada, por eso lo declaramos explícitamente: el modelo reproduce el agrupador. Además, agrupamos la validación por hash del vector de features para que los duplicados no se repartan entre train y test.

4. **¿Por qué una red neuronal y no LightGBM, si la literatura trabaja con árboles?**
   Porque en este problema tabular el MLP jerárquico gana al LightGBM jerárquico en las cinco métricas informadas (exact-match 0,8533 frente a 0,7818), y la ventaja aparece también en la CV de desarrollo (0,8290 ± 0,0051 frente a 0,7517 ± 0,0065). Es un resultado empírico del proyecto, no una apuesta de moda: el costo es depender de `torch` y de una GPU para reproducir exactamente, y su curva muestra sobreajuste marcado.

5. **¿Y el LSTM que vimos en el curso?**
   Lo implementamos como candidato M3, corregido (mismo split, mismo objetivo jerárquico, misma regla de producto): queda en exact-match 0,5574 y macro-F1 de familia 0,1510. Con 8.736 filas de entrenamiento, 210 clases y una secuencia de 65 tokens no alcanza a modelar las interacciones entre códigos. Queda como línea de trabajo, no como candidato final.

6. **¿Qué pasa con las clases raras?**
   76 clases tienen un solo ejemplo y 199 menos de 5: no se pueden aprender de forma confiable. El exact-match es 0,9180 en las familias con 100 o más ejemplos y 0,3200 en las de 1 a 4. Lo reportamos con top-3/top-5 y con el análisis por rareza; el macro-F1 sobre 526 clases tiene un techo menor que 1,0 por esa razón.

7. **¿Se puede reproducir exactamente?**
   En CPU sí: la semilla es 42 en todo el pipeline, ahora se fija antes de construir el modelo, y `tests/test_nn.py::test_initial_weights_depend_only_on_the_model_seed` y `::test_trained_weights_are_reproducible_with_the_same_seed` verifican la reproducibilidad exacta en CPU. En GPU la reproducibilidad es solo numérica: comparando las dos corridas con la misma semilla, ambas versionadas en `reports/results/logs/02_train_cv.jsonl` y `reports/results/logs/02_train_cv_run1.jsonl`, la diferencia máxima por fold es de 0,008 en exact-match y 0,017 en macro-F1 de familia, de 0,017 y 0,040 en el fold de test y de 0,0001 y 0,0003 en las métricas OOF agregadas; la ablación regenerada, leída del log versionado `reports/results/logs/03_evaluate.jsonl`, varía hasta 0,0094 en macro-F1 de familia y 0,0112 en el MAE del peso. La decisión es robusta: M2 gana el criterio de selección en ambas corridas. El bundle publicado se entrenó antes del arreglo del orden de la siembra, así que su inicialización siguió el estado global de la RNG del proceso y ese artefacto concreto no puede reproducirse bit a bit; sus métricas son las que reportamos.
