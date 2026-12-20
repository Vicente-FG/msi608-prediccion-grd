# Guion — Presentación de avance Proyecto 1 (MSI608)

**Fecha:** sábado 19 de diciembre de 2026 · **Duración total:** 10:00 exactos · **Formato:** 10 láminas 16:9

Archivo de la presentación: `docs/presentation/avance_2026-12-19.pptx`
Script que la genera: `scripts/05_build_presentation.py`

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
| 7 | Experimentos: resultados preliminares | 6:20 – 7:40 | 1:20 | [EXPOSITOR 3] |
| 8 | Discusión | 7:40 – 8:40 | 1:00 | [EXPOSITOR 4] |
| 9 | Conclusión y siguientes pasos | 8:40 – 9:30 | 0:50 | [EXPOSITOR 4] |
| 10 | Referencias | 9:30 – 10:00 | 0:30 | [EXPOSITOR 4] |

Total: **10:00**. Si el tiempo aprieta, recortar la lámina 3 (bibliografía) a 1:00 y la 10 a 0:20.

---

## 2. Guion por lámina

### Lámina 1 — Portada (0:00–0:30 · [EXPOSITOR 1])

| Qué decir | |
|---|---|
| 1 | Presentarse: "Somos el equipo del Proyecto 1 de MSI608; hoy revisamos el avance de la predicción del GRD." |
| 2 | Objetivo en una frase: "Predecir el GRD de egresos hospitalarios con un modelo jerárquico familia–severidad." |
| 3 | Aclarar el hito: "Es una revisión de avance, no la entrega final: el cierre es el 4 de enero." |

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

**Transición:** "Con esa evidencia, definimos el objetivo."

### Lámina 4 — Objetivo (3:00–3:50 · [EXPOSITOR 2])

| Qué decir | |
|---|---|
| 1 | "Objetivo general: predecir el GRD como familia (210 clases) + severidad (3 clases) a partir de CIE-10, CIE-9-MC, edad y sexo." |
| 2 | "Específico 1: pipeline reproducible de datos a evaluación, con semillas fijas." |
| 3 | "Específico 2: comparar candidatos, del dummy mayoritario al LightGBM jerárquico." |
| 4 | "Específico 3: justificar features y entrada–salida: nunca usamos GRD, descripción, Peso v31, TIPO ni CDM como features." |
| 5 | "Específico 4: analizar desempeño y costo del error. Alcance: no es predecir al ingreso." |

**Transición:** "Cómo lo hacemos."

### Lámina 5 — Metodología (3:50–5:10 · [EXPOSITOR 2])

| Qué decir | |
|---|---|
| 1 | "Dataset: 14.561 egresos × 68 columnas, sin PII, sin fechas y sin ID; los nulos son el literal '-'." |
| 2 | "Target jerárquico: familia = primeros 5 dígitos (210 clases), severidad = último dígito (1/2/3); GRD = familia ⊕ severidad, 526 clases." |
| 3 | "Features: 5.624 columnas dispersas — edad con flags, sexo, multi-hot de 3.648 CIE-10 y 903 CIE-9-MC, one-hot de Diag 01 (1.491) y Proced 01 (528), conteos y flags de truncamiento." |
| 4 | "Modelo final: dos LightGBM encadenados, P1(familia|x) y P2(severidad|x, familia), con regla de producto sobre las top-5 familias y anulación de pares inválidos." |
| 5 | "Validación: StratifiedGroupKFold de 5 folds con semilla 42, agrupando por hash del vector de features para evitar fuga por duplicados; el fold 0 es el test del 20 % y no se toca." |
| 6 | "Métricas: macro-F1 por el desbalance extremo (la clase mayoritaria es 5,58 %), top-k por la cola larga y MAE del Peso v31 por el impacto financiero." |

**Transición:** "Antes de modelar, miramos la calidad de los datos."

### Lámina 6 — Análisis de datos: calidad (5:10–6:20 · [EXPOSITOR 3])

| Qué decir | |
|---|---|
| 1 | "Completitud: los nulos son el literal '-': 405.175 celdas de diagnóstico y 244.370 de procedimiento. Diag 01 y Proced 01 están completos; Diag 35 está vacío en 99,8 %." |
| 2 | "Correctitud: 144 filas duplicadas exactas y 156 con vector de features idéntico." |
| 3 | "Ambigüedad: 11 vectores (126 filas, todas neonatales con edad 0) mapean a más de un GRD por falta del peso al nacer." |
| 4 | "Outliers y truncamiento: 2 edades > 100 (filas 2589 y 6667), 99 filas > 90, 1.395 con edad 0 y 1.063 filas (7,3 %) con los 30 procedimientos llenos." |
| 5 | "Distribución: 526 GRD, la clase mayoritaria 146101 PH CESÁREA es 5,58 %, 76 clases tienen un solo ejemplo y 119 GRD cubren el 80 % de los egresos. Severidad: 1 = 50,2 %, 2 = 23,7 %, 3 = 26,1 %." |

**Transición:** "Con los datos listos, primeros experimentos."

### Lámina 7 — Experimentos: resultados preliminares (6:20–7:40 · [EXPOSITOR 3])

| Qué decir | |
|---|---|
| 1 | "Resultados de la corrida --quick: se entrena en los folds 1–3 y se evalúa en el fold 4 (n = 2.915); el fold 0 de test no se usa para elegir modelos." |
| 2 | "El mejor es M1, el LightGBM jerárquico encadenado: macro-F1 de familia 0,445, macro-F1 de severidad 0,874 y exact-match del GRD 0,736." |
| 3 | "Los baselines quedan muy por debajo en exact-match del GRD: dummy 0,056, árbol de decisión 0,597 y regresión logística 0,624; el LightGBM plano de 526 clases llega a 0,630." |
| 4 | "La matriz de confusión de severidad de M1 (fold 0) acierta 96,4 % en severidad 1, 79,0 % en severidad 2 y 87,4 % en severidad 3." |
| 5 | "Las curvas de aprendizaje de M1 siguen subiendo hasta la iteración 140 sin caer: todavía hay margen con más iteraciones. Falta el ejemplo de predicción de la corrida --quick." |

**Transición:** "Qué significa esto y qué no."

### Lámina 8 — Discusión (7:40–8:40 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "M1 lidera en exact-match del GRD (0,736) y en severidad (0,874), pero la regresión logística B1 lidera el macro-F1 de familia (0,502): la descomposición aporta sobre todo en la etapa de severidad. Hay que confirmarlo con la CV completa." |
| 2 | "Fuga por construcción: 14.394 de 14.405 vectores distintos mapean a un único GRD. Las métricas miden fidelidad al agrupador, no capacidad de predecir al ingreso." |
| 3 | "Cola larga: 76 clases con un solo ejemplo y 32 familias con un solo nivel de severidad (21 con una sola fila), así que el macro-F1 no puede llegar a 1,0." |
| 4 | "Error económico: el Peso v31 va de 0 a 12,3925 con mediana 0,637; por eso reportamos MAE del peso y tasa de error ponderada por peso." |
| 5 | "Toda la iteración ocurre en los folds 1–4; el fold 0 se reporta una sola vez, al cierre." |

**Transición:** "Cerramos con lo aprendido y el plan."

### Lámina 9 — Conclusión y siguientes pasos (8:40–9:30 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "Conclusión 1: el problema está bien formulado y es reproducible — 526 GRD = 210 familias con hasta 3 niveles de severidad." |
| 2 | "Conclusión 2: la formulación jerárquica es la apuesta, apoyada en DRG-LLaMA (top-1 de 52,0 % a 67,8 % / 67,5 %)." |
| 3 | "Conclusión 3: la validación agrupada por hash del vector de features evita la fuga por duplicados." |
| 4 | "Conclusión 4: en la corrida --quick el jerárquico M1 alcanza macro-F1 de familia 0,445 y exact-match del GRD 0,736, contra 0,056 del dummy." |
| 4 | "Plan al 4 de enero: CV completa con hiperparámetros, ablación de features, análisis de errores, paper IEEE Access de 6 páginas y repositorio final." |
| 5 | "Propuesta de mejora: features disponibles al ingreso, severidad como ordinal, pérdida cost-sensitive con Peso v31 y validación externa." |

**Transición:** "Las referencias quedan en la última lámina."

### Lámina 10 — Referencias (9:30–10:00 · [EXPOSITOR 4])

| Qué decir | |
|---|---|
| 1 | "Cinco trabajos verificados con DOI, más la Norma Técnica N° 238 que define el marco chileno." |
| 2 | "Los metadatos de cada referencia se verificaron contra la fuente primaria o un registro bibliográfico autorizado." |
| 3 | "Quedamos disponibles para preguntas." |

**Transición:** fin.

---

## 3. Checklist antes de presentar

- [ ] Abrir `docs/presentation/avance_2026-12-19.pptx` y comprobar que se ven las 10 láminas.
- [ ] Confirmar que las cifras de las láminas 6 y 7 coinciden con `reports/eda/tables/` y `reports/results/`.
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

4. **¿Por qué LightGBM?**
   Porque es el estándar para datos tabulares dispersos y hay evidencia directa en el problema: Zhang et al. (2026) alcanzan accuracy 0,9858 y F1 0,9856 con LightGBM sobre 134.189 pacientes, y Nugroho et al. (2026) llegan a macro-F1 0,8738 usando solo CIE-10 y CIE-9-MC.

5. **¿Qué pasa con las clases raras?**
   76 clases tienen un solo ejemplo y 199 menos de 5: no se pueden aprender de forma confiable, y 32 familias tienen un solo nivel de severidad (21 con una sola fila). Lo reportamos con top-3/top-5 y análisis por familia; el macro-F1 sobre 526 clases tiene un techo menor que 1,0 por esa razón.
