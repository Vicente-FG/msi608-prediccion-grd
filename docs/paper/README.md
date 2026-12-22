# Manuscrito IEEE Access — Proyecto 1: Predicción del GRD (MSI608)

Fuentes LaTeX del artículo, en inglés, con la plantilla oficial de **IEEE Access**.
El cuerpo (Abstract + Index Terms + secciones I–VII + *Data and Code Availability*) está
pensado para ocupar **6 páginas**; las referencias van aparte (página 7 o siguientes).

**Modelo final: M2, el MLP jerárquico en PyTorch** (candidates B0, B1, B2, C1, M1, M2, M3).
El bundle publicado es `models/final/hierarchical_model.joblib`; M1 queda conservado en
`models/final/hierarchical_lgbm.joblib`.

## 1. Contenido de `docs/paper/`

| Ruta | Qué es |
|---|---|
| `main.tex` | Preámbulo, front matter, abstract (238 palabras), keywords, `\input` de secciones y tablas, bibliografía |
| `sections/01_introduction.tex` … `07_conclusion.tex` | Secciones I–VII |
| `tables/table1_dataset.tex` … `table4_literature.tex` | Tablas I–IV (insertadas con `\input`) |
| `figures/fig1_architecture.png` … `fig4_confusion_severity.png` | Figuras 1–4 del manuscrito |
| `figures/fig5_model_comparison.png` | Figura auxiliar: comparación de los **siete** candidatos (fuente de la Tabla II; no se inserta en el cuerpo para no gastar página) |
| `figures/make_figures.py` | Script que regenera las 5 figuras a partir de `reports/` |
| `refs.bib` | 22 referencias (paso 8a) |
| `literature_matrix.md` | Matriz bibliográfica con la verificación de cada fuente (paso 8a) |
| `template/` | Kit oficial IEEE Access (13-05-2026): `ieeeaccess.cls`, `IEEEtran.cls`, `IEEEtran.bst`, `spotcolor.sty`, logos y fuentes T1. Procedencia y notas en `template/SOURCE.md` |
| `overleaf_upload.zip` | Proyecto listo para subir a Overleaf (kit aplanado en la raíz + fuentes) |

## 2. Cómo subirlo a Overleaf

**Opción A (recomendada).** En Overleaf: *New Project → Upload Project* y seleccionar
`overleaf_upload.zip`. El zip ya incluye el kit de la clase, las secciones, las tablas, las
figuras y `refs.bib`, así que compila sin pasos adicionales.

**Opción B.** Crear el proyecto desde la plantilla oficial
<https://www.overleaf.com/latex/templates/ieee-access-latex-template/cdxrhtbjgszv> y luego
reemplazar `main.tex` y añadir `refs.bib`, `sections/`, `tables/` y `figures/`.

**Opción C (compilación local).** Copiar el contenido de `template/` a la raíz de `docs/paper/`
(o usar el zip) y compilar con `pdflatex` + `bibtex`.

### Configuración del compilador

- **Compilador: pdfLaTeX.** La clase `ieeeaccess.cls` ejecuta `\pdfmapfile{+ t1-times.map}`, por lo
  que **XeLaTeX y LuaLaTeX no funcionan**.
- **Documento principal:** `main.tex`.
- **TeX Live:** 2023 o superior (las fuentes T1 del kit se cargan por mapa).
- **Secuencia:** `pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX` (en Overleaf basta pulsar *Recompile*
  dos veces después de la primera compilación para resolver las referencias cruzadas).

## 3. Comprobación de páginas (pendiente: no hay LaTeX en esta máquina)

La compilación real y el conteo final de páginas **no se pudieron verificar localmente**. Al
compilar en Overleaf, comprobar:

1. El cuerpo termina en la **página 6** (la última sección del cuerpo es *Data and Code Availability*).
2. Las **referencias empiezan después** (página 7 o más) y no empujan texto del cuerpo.
3. No hay `Overfull \hbox` graves: las tablas se ajustaron a la columna con
   `\setlength{\tabcolsep}{4pt}` y etiquetas abreviadas; si aparece alguno, reducir el texto de la
   celda afectada, no el tamaño de fuente.

Si el cuerpo se pasa de 6 páginas, el margen está en el texto, no en las referencias: recortar
`05_results.tex` (V-D, V-E) o `03_materials_methods.tex` (III-D, III-E) en lugar de tocar
`refs.bib`, las figuras o las tablas. Si sobran páginas, hay margen para ampliar la discusión de
V-F o las limitaciones de la sección VI.

**Estado del texto.** Con el cambio de modelo (M1 → M2) el cuerpo creció en ~300 palabras: se
recortó el texto de III-D/III-E, V-D/V-E, II y VI hasta dejar el cuerpo en **3.899 palabras
contadas** (abstract incluido). Las correcciones documentales del 22 de diciembre (protocolo del
fold 0, variabilidad en GPU, variabilidad de la ablación y comparación histórica con M1 en el
análisis por rareza) sumaban **+176 palabras** (4.076). El recorte de este ciclo volvió a comprimir
la prosa —frases más largas, repeticiones entre secciones, explicaciones ya presentes en otra
sección y adjetivos innecesarios— **sin tocar ninguna cifra, figura, tabla ni referencia**, y dejó
el cuerpo en **3.875 palabras contadas** (abstract incluido, 238 de abstract), de nuevo dentro del
rango objetivo de 3.300–3.900. La Fig. 1 sigue 0,5 in más alta que en la versión de LightGBM y la
Tabla II conserva sus dos filas más, así que el margen de página es pequeño. **Si Overleaf muestra
7 páginas de cuerpo, recortar primero V-D/V-E y luego III-D/III-E** (redundancia de prosa, nunca
cifras), nunca las referencias, las figuras ni las tablas.

**Estimación de espacio usada** (geometría leída de `ieeeaccess.cls`: `\textwidth` 177,53 mm,
`\columnwidth` 85,29 mm, `\textheight` 672 pt, cuerpo Times 10/12 pt ≈ 56 líneas por columna):
el bloque de título+abstract, las 4 figuras y las 4 tablas consumen ≈ 2,3 páginas, de modo que en
6 páginas caben ≈ 3.900 palabras de texto. El manuscrito tiene **3.875 palabras contadas**
(≈ 3.836 con la variante estricta que además elimina el contenido de las matemáticas inline),
es decir, **dentro del objetivo y con poco margen**: el cuerpo debería ocupar las 6 páginas por
completo, y un desbordamiento a la 7.ª exigiría el recorte indicado arriba.

## 4. Placeholders que hay que reemplazar antes de enviar

| Placeholder | Dónde | Qué poner |
|---|---|---|
| `[Author 1]`, `[Author 2]`, `[Author 3]` | `main.tex` (`\author`, `\corresp`, `\markboth`) | Nombres reales |
| `[Department, Institution 1, City, Country]` | `main.tex` (`\address[1]`, `\address[2]`) | Afiliaciones y correos |
| `\doi{10.1109/ACCESS.XXXXXXX}` | `main.tex` | DOI asignado por IEEE (o borrar la línea si aún no existe) |
| `\history{Date of publication xxxx 00, 0000, …}` | `main.tex` | Fechas reales de publicación |
| `\tfootnote{[Support and funding information…]}` | `main.tex` | Financiamiento o "This work was supported by…" |
| `<OVERLEAF_URL>` | `main.tex` (*Data and Code Availability*) | URL del proyecto Overleaf — **pendiente de completar por el autor del proyecto**; no se rellena con ninguna URL inventada |

La URL del repositorio **ya está puesta** en `main.tex`:
`https://github.com/Vicente-FG/msi608-prediccion-grd` (pública, rama `main`, verificada contra el
README raíz y el remoto `origin`). Si el repositorio cambia de nombre o de visibilidad, actualizar
esa línea.

## 5. Lista de comprobación del enunciado

| Requisito | Dónde se cumple |
|---|---|
| Introducción | Sección I (`sections/01_introduction.tex`) |
| Revisión bibliográfica | Sección II (`02_related_work.tex`), `refs.bib`, `literature_matrix.md` |
| Objetivo | Sección I, último párrafo y lista de contribuciones |
| Metodología: dataset | III-A (14.561 altas, 68 columnas, catálogos oficiales) |
| Metodología: proceso | III-C (preprocesamiento y features), III-D (modelos), III-E (protocolo) |
| Metodología: técnicas | III-D (7 candidatos + arquitectura MLP/LSTM) y III-E (búsqueda de hiperparámetros) |
| Métricas justificadas | III-E (macro-F1 por el desbalance; métricas económicas por el peso relativo) |
| Análisis de datos | Sección IV + Tabla I + Fig. 2 |
| Experimentos y discusión | Sección V (V-A a V-F) |
| Justificación de entradas y salidas | III-A/III-B/III-C (67 columnas de entrada; salida = código de 6 dígitos; el peso relativo nunca es feature) + Fig. 1 |
| Comparación con candidatos | V-A + Tabla II (7 candidatos) + `fig5_model_comparison.png` |
| Arquitectura | III-D + Fig. 1 (MLP jerárquico) |
| Visualización del entrenamiento | V-C + Fig. 3 (curvas de épocas del MLP) |
| Análisis de desempeño | V-D y V-E + Fig. 4 |
| Comparación con la literatura | V-F + Tabla IV |
| Conclusiones | Sección VII |
| Limitaciones y trabajo futuro | Sección VI |

## 6. Notas de implementación y desviaciones

- **Modelo final cambiado (M1 → M2).** El manuscrito describe ahora el MLP jerárquico de
  PyTorch: trunk denso 6.231 → 256 → 128 (ReLU, dropout 0,2), cabeza de familia 128 → 210 y
  cabeza de severidad 128 + 210 → 64 → 3, con la regla de producto sobre las 526 parejas
  observadas. Todas las cifras del texto salen de `reports/results/` (M2 es el `final_model`
  de `metrics.json`).
- **Figuras regeneradas en inglés.** Las figuras de `reports/` están en español y el artículo va
  en inglés, así que `figures/make_figures.py` las regenera a partir de los mismos datos verificados
  (`reports/eda/tables/*.csv`, `reports/results/learning_curves.json`,
  `reports/results/metrics.json`, `reports/results/tables/model_comparison.csv`). No se copió
  ninguna cifra de corridas `--quick` ni de dry run.
- **Fig. 3 usa las curvas neuronales.** `learning_curves.json` tiene dos estructuras: `runs`
  (curvas de boosting de M1, eje x = iteraciones) y `nn_runs` → `M2` / `M3` (curvas del MLP y del
  LSTM, eje x = épocas, con `device: cuda`). La Fig. 3 del manuscrito se dibuja desde
  `nn_runs["M2"]` y el eje se rotula *Epoch*; la leyenda del caption dice "per epoch".
- **Fig. 1 se redibujó** con la arquitectura del MLP (antes era el esquema de LightGBM), con
  ajuste automático del tamaño de fuente para que ninguna etiqueta se salga de su caja.
- **Fig. 5 (auxiliar).** El script genera además la comparación de los siete candidatos; queda
  en `figures/` pero **no** se inserta en el cuerpo para no gastar página (la Tabla II lleva las
  mismas cifras).
- **Arquitectura en PNG (matplotlib), no TikZ**, porque no era posible verificar la compilación
  localmente.
- **Kit oficial en `template/` y aplanado en la raíz del zip.** En el repositorio `main.tex` usa
  `\documentclass{ieeeaccess}`, por lo que para compilar fuera de Overleaf hay que copiar el kit
  (o usar el zip).
- **`refs.bib`:** `paredes2023modelo` se pasó de `@thesis` a `@misc` porque `IEEEtran.bst` no define
  `thesis` y BibTeX descartaría la entrada (la cita quedaría sin resolver). El `note` de
  `minsal2024norma238` se acortó (la URL secundaria sigue en `literature_matrix.md`).
- **Los DOI no se imprimen** en la lista de referencias: `IEEEtran.bst` ignora el campo `doi`, pero
  sí imprime la URL como `[Online]. Available: https://doi.org/…` (paquete `url` ya cargado).
- **Tabla II:** la columna `Test top-3` es el top-3 del **GRD combinado** (no el de familia); el
  significado de cada abreviatura (`fam. F1`, `sev. F1`, `wMAE`) está en el caption.
- **Tabla III:** `F2 +codes`, `F3 +principal`, `F4 +chapters` son bloques acumulativos sobre `F0`;
  es la ablación del **modelo final** (M2), entrenada en los folds 1--3 y evaluada en el fold 4.
- **Variabilidad unificada (diciembre de 2026).** El texto de variabilidad del manuscrito (§03 y
  §06) usa **0,0094 en macro-F1 de familia y 0,0112 en el MAE del peso** para la ablación
  regenerada: son las diferencias máximas entre las dos corridas de M2 registradas en
  `reports/results/logs/03_evaluate.jsonl` (versionado). Las cifras 0,012 y 0,010 venían de una
  tercera regeneración del verificador que no está en los logs del repositorio, por lo que se
  descartaron y se unificaron en todos los documentos del proyecto.
- **Bundle publicado y orden de la siembra.** El bundle de `models/final/` es el obtenido en la
  corrida versionada y sus métricas son las que se reportan; se entrenó **antes** del arreglo del
  orden de la siembra (el modelo se construía antes de fijar la semilla), de modo que su
  inicialización siguió el estado global de la RNG del proceso y no puede reproducirse bit a bit.
  Desde esa versión, el entrenamiento con la misma semilla y en el mismo dispositivo es
  determinista, con la salvedad de que en GPU la variabilidad numérica entre corridas se mantiene
  por el orden de las operaciones en coma flotante.
- **Verificadores no incluidos en el zip:** el conteo de palabras y las comprobaciones de citas,
  etiquetas, `\input`, figuras y anchos de tabla se hicieron con scripts fuera del repositorio.

## 7. Cifras de validación (última corrida)

- Cuerpo: **3.875 palabras contadas** — `main.tex` 371, I 336, II 429, III 1.138, IV 255, V 850,
  VI 338, VII 158. Conteo reproducible: se eliminan los comentarios LaTeX y las matemáticas inline,
  se eliminan los nombres de comando y sus argumentos, y se cuentan las secuencias alfanuméricas
  restantes; con esa convención el texto del 22 de diciembre daba 4.076 y el de hoy da 3.875
  (**−201 palabras**). Con la variante estricta (que además no cuenta el contenido de las
  matemáticas inline) el cuerpo mide 3.836: las dos variantes quedan por debajo del objetivo de
  3.900. Tablas: 675 palabras (captions + celdas), fuera del cuerpo y sin cambios.
- Abstract: 238 palabras (límite IEEE Access: 150–250).
- `refs.bib`: 22 entradas, sin duplicados; **22 claves citadas, ninguna ausente y ninguna sin citar**.
- 27 etiquetas y 16 `\ref` (los 9 originales más 7 referencias de sección añadidas al comprimir la
  prosa), ninguno colgante; los 11 `\input` y las 5 figuras existen.
- 4 figuras y 4 tablas en el cuerpo; balance de llaves 0 en todos los archivos; sin decimales con coma.
- Barrido de decimales: las 293 cifras del texto (cuerpo + tablas) tienen origen en
  `reports/results/`, `reports/eda/tables/`, `refs.bib` o `literature_matrix.md`; **0 sin origen**
  (el `10.1109` del placeholder del DOI sí aparece en los DOI de `refs.bib`).
- Cifras del texto cotejadas contra `reports/results/`: `metrics.json`, `tables/model_comparison.csv`,
  `tables/results_ablation.csv`, `tables/error_by_rarity.csv`, `tables/per_class_metrics.csv`,
  `learning_curves.json` y `models/final/metadata.json`.
- Ancho estimado de las tablas (estimación pesimista a 0,50 em por carácter): Tabla I 224,0 pt
  (columna 241,9 pt), Tabla II 464,0 pt y Tabla IV 443,5 pt (`\textwidth` 504,2 pt), Tabla III
  236,0 pt (columna 241,9 pt). La Tabla II no ensancha: sus dos filas nuevas no ensanchan ninguna
  columna, solo suman altura.

## 8. No verificado

- Compilación real en pdfLaTeX + BibTeX y número de páginas final (no hay LaTeX en esta máquina).
- Autores, afiliaciones, DOI, fechas, URLs de repositorio y de Overleaf (placeholders).
- Que la plantilla de Overleaf enlazada en §2 sea la misma versión que el kit de `template/`.
