# Data card — `dataset_elpino.csv` y catálogos

- **Proyecto:** MSI608 — Proyecto 1: Predicción del GRD (UNAB)
- **Última verificación:** 2026-12-20
- **Fuente de las cifras:** `reports/eda/tables/tbl_quality_summary.csv`, `reports/eda/tables/tbl_catalog_coverage.csv`, `data_manifest.json`

## 1. Origen y procedencia

| Aspecto | Estado |
|---|---|
| Origen inmediato | Dataset entregado en el curso MSI608 (UNAB) como insumo del Proyecto 1; denominado «dataset El Pino» en `scripts/01_eda.py`. |
| Origen original (institución, año de extracción, proceso de codificación) | **No verificado.** El repositorio no incluye documentación de procedencia. |
| Licencia original del CSV | **No verificada.** |
| Publicación en este repositorio | Autorizada por el usuario del proyecto. |
| Datos personales | **No contiene PII:** sin nombres, RUT, identificadores de paciente ni fechas. |

Los archivos de `dataset/` se versionan sin modificar y el pipeline nunca escribe en ese directorio (`grd/data.py`). `dataset/analisis_base.ipynb` es el notebook de referencia del curso; no lo usa el pipeline.

## 2. Archivos e integridad

Todos los hashes se registran en `data_manifest.json` (SHA-256) y `grd/data.py::load_raw` valida columnas, forma y hash del CSV **en cada lectura**; `tests/test_data.py` verifica que un hash alterado o una columna extra lanzan error.

| Archivo | Bytes | SHA-256 |
|---|---|---|
| `dataset/dataset_elpino.csv` | 15.286.606 | `9817def946cf671c1d1c22f54b9cbaf50bcffd314a12e84c7b0b63b6d20fdfbe` |
| `dataset/CIE-10.xlsx` | 1.680.916 | `c2268cfdcae65a4b79943e88f80fc22f42cd565a67004c6e7f2f04691d89e1c7` |
| `dataset/CIE-9.xlsx` | 182.615 | `77ca671804dc3cce37dbb0ec1fb0e2640d71e1b3cba07dd638e1a53eb489afc2` |
| `dataset/IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx` | 80.573 | `8c9b5a5e5e00364e556c522ebc8a847fbb30afaaa42d864ccceb21345e367640` |
| `dataset/Tablas maestras bases GRD.xlsx` | 53.385 | `1b2bc20537bda959c2e72bfab4a01c7dfebb3455f1c19c2ee22b378ce43201aa` |

## 3. Esquema

`dataset_elpino.csv`: 14.561 filas × 68 columnas, separador `;`, UTF-8, todas las celdas como texto.

| Bloque | Columnas | Contenido |
|---|---|---|
| Diagnósticos | `Diag 01 Principal (cod+des)` + `Diag 02`…`Diag 35 Secundario (cod+des)` (35) | Código CIE-10 y descripción separados por `" - "` |
| Procedimientos | `Proced 01 Principal (cod+des)` + `Proced 02`…`Proced 30 Secundario (cod+des)` (30) | Código CIE-9-MC y descripción separados por `" - "` |
| Demografía | `Edad en años`, `Sexo (Desc)` | Edad entera; sexo `Hombre` / `Mujer` |
| Objetivo | `GRD` | Código GRD de 6 dígitos (con cero inicial) y descripción |

**Nulos:** no hay celdas vacías; la ausencia se codifica con el literal `-` (`grd/data.py::split_code` lo trata como cadena vacía). 405.175 celdas de diagnóstico y 244.370 de procedimiento son `-`. `Diag 01` y `Proced 01` están completos; `Diag 35` está vacío en 99,81 % de las filas y `Proced 30` en 92,70 %.

## 4. Estadísticas de calidad

| Métrica | Valor |
|---|---|
| Filas × columnas | 14.561 × 68 |
| Códigos CIE-10 únicos / CIE-9-MC únicos | 3.648 / 903 |
| GRD únicos / familias únicas | 526 / 210 |
| Severidad 1 / 2 / 3 | 7.314 (50,23 %) / 3.451 (23,70 %) / 3.796 (26,07 %) |
| Familias con 2 o más niveles / con un solo nivel | 178 / 32 (21 con una sola fila) |
| Tamaño de familia: 1 / 2–5 / 6–20 / 21–100 / > 100 | 21 / 31 / 58 / 63 / 37 (máx. 1.220; mediana 19) |
| Clase más frecuente | GRD 146101 PH CESÁREA — 813 filas (5,58 %) |
| Clases con 1 ejemplo / menos de 5 / menos de 10 | 76 / 199 / 297 |
| Códigos que cubren el 80 % de los egresos | 119 |
| Filas duplicadas exactas | 144 |
| Filas con vector de features idéntico | 156 |
| Vectores de entrada distintos | 14.405, de los cuales 14.394 mapean a un único GRD |
| Vectores ambiguos (más de un GRD) | 11 vectores, 126 filas, **todas con edad 0** (GRD 074131, 158131, 158171, 164141, 224121) |
| Filas con edad 0 | 1.395 (753 neonatales, 642 no neonatales) |
| Filas con edad > 90 / > 100 | 99 / 2 (filas 2589 y 6667, base 1) |
| Filas con los 30 procedimientos completos (truncamiento) | 1.063 |
| Filas con los 35 diagnósticos completos | 28 |
| Filas con procedimientos repetidos | 817 |
| Filas con códigos del capítulo U | 1.249 |

## 5. Catálogos y cobertura

| Catálogo | Códigos en el dataset | Códigos en el catálogo | Cubiertos | Faltantes |
|---|---|---|---|---|
| CIE-10 (`CIE-10.xlsx`, hoja `CIE 10`) | 3.648 | 39.873 | 3.646 (99,95 %) | `U08.9`, `U09.9` |
| CIE-9-MC (`CIE-9.xlsx`, hoja `CIE 9`) | 903 | 4.646 | 903 (100 %) | — |
| IR-GRD v3.1 (`IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx`, hoja `IR-GRD v3.1`) | 526 | 1.095 | 526 (100 %) | — |

`U08.9` y `U09.9` no existen en el catálogo oficial; `grd/data.py` les asigna el capítulo `U` mediante `CIE10_CHAPTER_FALLBACK`, de modo que el catálogo cargado cubre el 100 % de los códigos del dataset (39.875 entradas).

**Peso v31** (del catálogo IR-GRD, usado solo en evaluación): rango 0 – 12,3925, mediana 0,637; 6 filas del dataset tienen peso 0.

## 6. Usos previstos y no previstos

**Previstos**

- Investigación académica y docencia en ciencia de datos (reproducir y auditar la asignación de GRD).
- Comparación de modelos de clasificación jerárquica sobre datos administrativos de egreso.
- Reproducción de los resultados del paper en `docs/paper/`.

**No previstos**

- Uso clínico, apoyo a decisiones de atención o triaje.
- Predicción del GRD **al ingreso**: las variables de entrada son las mismas que determinan el GRD (ver `docs/adr/0002-fuga-y-validacion.md`).
- Extrapolación a otros hospitales, otros años o otras versiones del agrupador: no hay validación externa.
- Re-identificación de pacientes o cualquier uso que busque inferir identidad a partir de combinaciones de códigos.

## 7. Consideraciones éticas

- Los datos son de salud: aunque no contienen PII, las combinaciones de diagnósticos, procedimientos, edad y sexo son cuasi-identificadores. No debe intentarse la re-identificación ni cruzarse el dataset con fuentes que contengan identificadores.
- El dataset refleja el case-mix de una fuente no verificada; las métricas y la distribución de clases no deben interpretarse como representativas del sistema hospitalario chileno.
- El modelo reproduce un agrupador administrativo cuyo resultado determina financiamiento (precio base y peso relativo). Un error de GRD tiene consecuencias económicas y administrativas; por eso se reportan MAE y tasa de error del Peso v31 junto con las métricas de clasificación.
- No hay fecha de egreso: no es posible evaluar deriva temporal ni cambios de codificación entre períodos.

## 8. Limitaciones conocidas

- Truncamiento: máximo 35 diagnósticos y 30 procedimientos por fila (1.063 filas alcanzan el tope de procedimientos).
- Ambigüedad neonatal: 126 filas con edad 0 pueden corresponder a más de un GRD porque falta el peso al nacer.
- Edades atípicas: 2 filas con edad > 100 y 642 filas con edad 0 no neonatal.
- Duplicados: 144 filas exactamente duplicadas y 156 con vector de features idéntico; se conservan y se controlan agrupando la validación por hash del vector (ADR 0002).
- Sin fecha, sin identificador de paciente y sin variables clínicas distintas de los códigos: no se puede evaluar desempeño por paciente ni deriva temporal.
