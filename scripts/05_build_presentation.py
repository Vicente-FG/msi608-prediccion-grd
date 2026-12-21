"""Construye la presentación de avance del Proyecto 1 (MSI608).

Lee la plantilla institucional ``MSI608-Presentacion.pptx`` de la raíz (solo
lectura; se copia a ``docs/presentation/template/``), las figuras del EDA y,
si existen, los resultados preliminares de ``reports/results/``; escribe
``docs/presentation/avance_2026-12-19.pptx`` con 10 láminas 16:9.

Uso desde la raíz del repositorio::

    .venv\\Scripts\\python.exe scripts\\05_build_presentation.py

Es idempotente: siempre parte de la plantilla recién copiada, borra sus
láminas y reconstruye las 10 láminas desde cero (no duplica shapes).
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_SRC = ROOT / "MSI608-Presentacion.pptx"
PRESENTATION_DIR = ROOT / "docs" / "presentation"
TEMPLATE_DIR = PRESENTATION_DIR / "template"
TEMPLATE_COPY = TEMPLATE_DIR / "MSI608-Presentacion.pptx"
ASSETS_DIR = PRESENTATION_DIR / "assets"
OUTPUT = PRESENTATION_DIR / "avance_2026-12-19.pptx"

EDA_FIGURES_DIR = ROOT / "reports" / "eda" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
RESULTS_TABLES_DIR = RESULTS_DIR / "tables"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"

LAYOUT_COVER = 0  # "Diapositiva de título"
LAYOUT_TITLE_ONLY = 5  # "Solo el título"

# Geometría de la lámina (pulgadas)
SLIDE_W = 13.333
LEFT = 0.66
CONTENT_W = 12.0
CONTENT_TOP = 1.62

ORANGE = RGBColor(0xD2, 0x47, 0x26)
DARK = RGBColor(0x26, 0x26, 0x26)
GRAY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BG = RGBColor(0xF6, 0xF3, 0xF2)
ROW_ALT = RGBColor(0xFA, 0xF6, 0xF5)

TITLE_FONT = "Segoe UI Light"
BODY_FONT = "Segoe UI"

#: Integrantes del grupo: reemplaza estos placeholders por los nombres reales
#: antes de presentar (y por el RUT, si el profesor lo pide en la portada).
EQUIPO = ("[NOMBRE 1]", "[NOMBRE 2]", "[NOMBRE 3]", "[NOMBRE 4]")


# --------------------------------------------------------------------------- #
# Utilidades de texto
# --------------------------------------------------------------------------- #
def _runs(paragraph, text: str, *, size: float, color: RGBColor, font: str, bold: bool = False):
    """Escribe ``text`` en ``paragraph``; ``**...**`` marca negrita."""
    for index, chunk in enumerate(text.split("**")):
        if not chunk:
            continue
        run = paragraph.add_run()
        run.text = chunk
        run.font.size = Pt(size)
        run.font.name = font
        run.font.bold = bold or (index % 2 == 1)
        run.font.color.rgb = color


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    paragraphs: list[dict],
    *,
    anchor=MSO_ANCHOR.TOP,
):
    """Inserta un cuadro de texto con párrafos ricos.

    Cada párrafo es un dict con ``text`` y opcionalmente ``size``, ``bold``,
    ``color``, ``font``, ``align``, ``space_before``, ``space_after``,
    ``line_spacing`` y ``bullet``.
    """
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(0.04)
    frame.margin_top = frame.margin_bottom = Inches(0.02)

    for index, spec in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = spec.get("align", PP_ALIGN.LEFT)
        paragraph.space_before = Pt(spec.get("space_before", 0))
        paragraph.space_after = Pt(spec.get("space_after", 4))
        paragraph.line_spacing = spec.get("line_spacing", 1.0)
        bullet = spec.get("bullet")
        text = spec["text"]
        if bullet:
            text = f"{bullet}  {text}"
        _runs(
            paragraph,
            text,
            size=spec.get("size", 14),
            color=spec.get("color", DARK),
            font=spec.get("font", BODY_FONT),
            bold=spec.get("bold", False),
        )
    return box


def add_card(slide, left: float, top: float, width: float, height: float, header: str, items: list[str], *, size: float = 12.5):
    """Tarjeta con encabezado naranja y viñetas."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.fill.background()
    card.shadow.inherit = False
    card.adjustments[0] = 0.05

    frame = card.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = Inches(0.14)
    frame.margin_top = Inches(0.10)
    frame.margin_bottom = Inches(0.06)

    header_paragraph = frame.paragraphs[0]
    header_paragraph.alignment = PP_ALIGN.LEFT
    header_paragraph.space_after = Pt(4)
    _runs(header_paragraph, header, size=size + 0.5, color=ORANGE, font=BODY_FONT, bold=True)

    for item in items:
        paragraph = frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.space_after = Pt(3)
        paragraph.line_spacing = 0.95
        _runs(paragraph, f"•  {item}", size=size, color=DARK, font=BODY_FONT)
    return card


def add_chip(slide, left: float, top: float, width: float, height: float, text: str, *, size: float = 12):
    """Etiqueta redondeada naranja con texto blanco."""
    chip = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    chip.fill.solid()
    chip.fill.fore_color.rgb = ORANGE
    chip.line.fill.background()
    chip.shadow.inherit = False
    chip.adjustments[0] = 0.5

    frame = chip.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = Inches(0.08)
    frame.margin_top = frame.margin_bottom = Inches(0.02)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    _runs(paragraph, text, size=size, color=WHITE, font=BODY_FONT, bold=True)
    return chip


def add_table(
    slide,
    left: float,
    top: float,
    col_widths: list[float],
    rows: list[list[str]],
    *,
    size: float = 12,
    header_size: float = 12,
    row_height: float = 0.34,
    aligns: list | None = None,
):
    """Tabla con encabezado naranja y filas alternadas."""
    n_rows, n_cols = len(rows), len(col_widths)
    total_width = sum(col_widths)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(total_width), Inches(row_height * n_rows)
    )
    table = shape.table
    table.first_row = False
    table.horz_banding = False

    for index, width in enumerate(col_widths):
        table.columns[index].width = Inches(width)

    for r, row in enumerate(rows):
        table.rows[r].height = Inches(row_height)
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = ORANGE
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else ROW_ALT

            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = (aligns[c] if aligns else PP_ALIGN.LEFT) if r > 0 else PP_ALIGN.LEFT
            if r == 0:
                paragraph.alignment = PP_ALIGN.LEFT
            _runs(
                paragraph,
                str(value),
                size=header_size if r == 0 else size,
                color=WHITE if r == 0 else DARK,
                font=BODY_FONT,
                bold=(r == 0),
            )
    return table


def add_picture(slide, path: Path, left: float, top: float, width: float):
    """Inserta una imagen con ancho fijo y devuelve (shape, alto en pulgadas)."""
    picture = slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))
    return picture, Emu(picture.height).inches


def add_caption(slide, left: float, top: float, width: float, text: str, *, size: float = 11):
    return add_textbox(
        slide,
        left,
        top,
        width,
        0.42,
        [{"text": text, "size": size, "color": GRAY, "space_after": 0, "line_spacing": 0.95}],
    )


# --------------------------------------------------------------------------- #
# Preparación de insumos
# --------------------------------------------------------------------------- #
def prepare_template() -> None:
    """Copia la plantilla de la raíz (solo lectura) a docs/presentation/template/."""
    if not TEMPLATE_SRC.exists():
        raise FileNotFoundError(f"No existe la plantilla: {TEMPLATE_SRC}")
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE_SRC, TEMPLATE_COPY)


def copy_asset(source: Path) -> Path | None:
    """Copia un insumo a assets/ y devuelve la ruta copiada (None si no existe)."""
    if not source.exists():
        return None
    target = ASSETS_DIR / source.name
    shutil.copyfile(source, target)
    return target


def read_comparison() -> list[dict] | None:
    """Lee ``quick_model_comparison.csv`` si existe."""
    path = RESULTS_TABLES_DIR / "quick_model_comparison.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_metrics() -> dict | None:
    path = RESULTS_DIR / "metrics_quick.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_example() -> dict | None:
    """Lee el ejemplo de predicción de la corrida --quick.

    La corrida --quick escribe su propio archivo (``example_prediction_quick.json``)
    para no sobrescribir el ejemplo del modelo final (``example_prediction.json``,
    que produce la corrida --cv). El camino antiguo se conserva como respaldo: si
    una corrida posterior ya escribió su ejemplo en ``metrics.json``, el archivo
    suelto corresponde a esa otra corrida y no debe mezclarse con las cifras
    --quick de la lámina 7.
    """
    quick = RESULTS_DIR / "example_prediction_quick.json"
    if quick.exists():
        with quick.open(encoding="utf-8") as handle:
            return json.load(handle)
    path = RESULTS_DIR / "example_prediction.json"
    if not path.exists():
        return None
    other = RESULTS_DIR / "metrics.json"
    if other.exists():
        try:
            data = json.loads(other.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if data.get("example_prediction") is not None:
            return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def pick(row: dict, *needles: str) -> str | None:
    """Devuelve el primer valor cuya columna contenga alguna de las agujas."""
    normalized = {
        "".join(char for char in key.lower() if char.isalnum()): value
        for key, value in row.items()
        if key
    }
    for needle in needles:
        target = "".join(char for char in needle.lower() if char.isalnum())
        for key, value in normalized.items():
            if target in key:
                return value
    return None


def fmt(value, digits: int = 3) -> str:
    """Formatea un número con coma decimal o devuelve el texto original."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}f}".replace(".", ",")


def nested(data: dict, *path: str):
    """Navega un dict anidado y devuelve None si falta cualquier clave."""
    node = data
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def family_macro_f1(metrics: dict | None):
    return nested(metrics or {}, "family", "macro_f1")


def severity_macro_f1(metrics: dict | None):
    for block in ("severity_cascade", "severity_marginal", "severity"):
        value = nested(metrics or {}, block, "macro_f1")
        if value is not None:
            return value
    return None


def grd_exact(metrics: dict | None):
    return nested(metrics or {}, "combined", "exact_accuracy")


def n_features(metrics: dict | None) -> int | None:
    """Número de columnas de features según metrics_quick.json."""
    candidates = (metrics or {}).get("candidates") or {}
    for candidate in candidates.values():
        value = candidate.get("n_features")
        if value:
            return int(value)
    return None


# --------------------------------------------------------------------------- #
# Láminas
# --------------------------------------------------------------------------- #
def new_slide(prs: Presentation, layout_index: int, title: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[layout_index])
    if title is not None:
        placeholder = slide.shapes.title
        placeholder.left = Inches(0.66)
        placeholder.top = Inches(0)
        placeholder.width = Inches(11.9)
        placeholder.height = Inches(1.32)
        frame = placeholder.text_frame
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.word_wrap = True
        paragraph = frame.paragraphs[0]
        _runs(paragraph, title, size=36, color=WHITE, font=TITLE_FONT)
    return slide


def slide_portada(prs: Presentation, logo: dict) -> None:
    slide = new_slide(prs, LAYOUT_COVER)
    title = slide.shapes.title
    title.left = Inches(0.92)
    title.top = Inches(2.25)
    title.width = Inches(8.9)
    title.height = Inches(1.35)
    frame = title.text_frame
    frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    frame.word_wrap = True
    _runs(frame.paragraphs[0], "Proyecto 1: Predicción del GRD", size=40, color=WHITE, font=TITLE_FONT)

    add_textbox(
        slide,
        0.92,
        3.75,
        11.4,
        1.1,
        [
            {
                "text": "Predecir el GRD de egresos hospitalarios con un modelo jerárquico familia–severidad",
                "size": 19,
                "color": WHITE,
                "font": BODY_FONT,
                "space_after": 0,
                "line_spacing": 1.05,
            }
        ],
    )

    subtitle = slide.placeholders[1]
    subtitle.left = Inches(0.92)
    subtitle.top = Inches(5.62)
    subtitle.width = Inches(11.2)
    subtitle.height = Inches(1.3)
    sub_frame = subtitle.text_frame
    sub_frame.word_wrap = True
    first = sub_frame.paragraphs[0]
    _runs(first, "MSI608 · Revisión de avance · 19 de diciembre de 2026", size=20, color=ORANGE, font=TITLE_FONT)
    second = sub_frame.add_paragraph()
    second.space_before = Pt(6)
    _runs(second, "Integrantes: " + ", ".join(EQUIPO), size=16, color=ORANGE, font=BODY_FONT)

    slide.shapes.add_picture(
        str(logo["path"]),
        logo["left"],
        logo["top"],
        width=logo["width"],
    )


def slide_introduccion(prs: Presentation) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Introducción y problema")
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP,
        5.85,
        0.4,
        [{"text": "El GRD y por qué importa", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP + 0.42,
        5.85,
        4.9,
        [
            {
                "text": "Agrupa egresos hospitalarios con consumo de recursos similar a partir de diagnósticos CIE-10, procedimientos CIE-9-MC, edad y sexo.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "En Chile se implementa con **IR-GRD v3.1** (FONASA): cada GRD tiene peso relativo y precio base, y de ahí sale el financiamiento y la gestión hospitalaria.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "La Norma Técnica N° 238 (Decreto 74 exento, 2024) exige agrupar con la familia GRD-IR versión 3.0 o superior y codificar CIE-10 / CIE-9-MC.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "Los **526 GRD** del dataset están 100 % en el catálogo IR-GRD v3.1 (1.095 códigos con peso v31 y precio FONASA 2016).",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
        ],
    )

    add_textbox(
        slide,
        6.85,
        CONTENT_TOP,
        5.85,
        0.4,
        [{"text": "El problema que abordamos", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    add_textbox(
        slide,
        6.85,
        CONTENT_TOP + 0.42,
        5.85,
        4.9,
        [
            {
                "text": "Tarea: asignar el GRD a partir de los datos codificados del egreso (**14.561 egresos × 68 columnas**).",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "Aclaración honesta: el GRD se deriva de las mismas variables de entrada, por lo que el objetivo es **reproducir el agrupador**, no predecir el GRD al ingreso.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "14.394 de 14.405 vectores de features distintos mapean a un único GRD: el modelo aprende la regla de agrupación.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
            {
                "text": "Estructura usada: **210 familias** (primeros 5 dígitos) con hasta **3 niveles de severidad** (último dígito) = 526 GRD.",
                "size": 15,
                "bullet": "•",
                "space_after": 8,
            },
        ],
    )

    add_card(
        slide,
        LEFT,
        6.15,
        CONTENT_W,
        0.95,
        "El dataset en una línea",
        [
            "14.561 egresos · 68 columnas · 3.648 códigos CIE-10 · 903 códigos CIE-9-MC · 526 GRD · 210 familias · 3 niveles de severidad · sin PII, sin fechas y sin ID.",
        ],
        size=13,
    )


def slide_bibliografia(prs: Presentation) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Revisión bibliográfica")
    rows = [
        ["Referencia", "Hallazgo en una línea", "DOI"],
        [
            "Zhang et al. (2026)\nJ. Intelligent Medicine",
            "LightGBM clasifica DRG de 134.189 pacientes (57 categorías): accuracy 0,9858 y F1 0,9856. Es el trabajo más cercano a nuestro enfoque tabular.",
            "10.1002/jim4.70050",
        ],
        [
            "Nugroho et al. (2026)\nArray",
            "Reconstruye grupos de case-mix de 165.391 episodios usando solo CIE-10 + CIE-9-MC: macro-F1 0,8738. Nuestras variables de entrada bastan.",
            "10.1016/j.array.2026.101414",
        ],
        [
            "Wang et al. (2024)\nnpj Digital Medicine",
            "DRG-LLaMA: descomponer el DRG en base + CC/MCC sube el top-1 de 52,0 % a 67,8 % / 67,5 %. Evidencia directa a favor del enfoque jerárquico.",
            "10.1038/s41746-023-00989-3",
        ],
        [
            "Liu et al. (2021)\nBMC Med. Inform. Decis. Mak.",
            "Entrena un agrupador DRG basado en datos (2 millones de casos simulados y 1.062 reales, kappa > 0,6): aprender el agrupamiento en vez de reglas expertas.",
            "10.1186/s12911-021-01676-7",
        ],
        [
            "Cid et al. (2024)\nRev. Panam. Salud Pública",
            "Implementación del GRD en Chile 2001–2023; los conglomerados de hospitales definidos para el pago diferenciado no fueron homogéneos.",
            "10.26633/RPSP.2024.67",
        ],
    ]
    add_table(slide, LEFT, CONTENT_TOP, [2.45, 6.95, 2.6], rows, size=11.5, header_size=12, row_height=0.62)

    add_textbox(
        slide,
        LEFT,
        5.75,
        CONTENT_W,
        1.2,
        [
            {
                "text": "**Brecha:** no hay estudios publicados de predicción del GRD chileno con ML sobre datos administrativos; los enfoques jerárquicos publicados operan sobre base DRG + CC/MCC de MS-DRG, no sobre la estructura familia/severidad del IR-GRD.",
                "size": 13.5,
                "color": DARK,
                "space_after": 0,
            }
        ],
    )


def slide_objetivo(prs: Presentation) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Objetivo")
    add_card(
        slide,
        LEFT,
        CONTENT_TOP,
        CONTENT_W,
        1.15,
        "Objetivo general",
        [
            "Predecir el GRD de un egreso hospitalario como **familia (210 clases) + severidad (3 clases)**, a partir de diagnósticos CIE-10, procedimientos CIE-9-MC, edad y sexo.",
        ],
        size=15,
    )

    add_textbox(
        slide,
        LEFT,
        3.05,
        CONTENT_W,
        0.4,
        [{"text": "Objetivos específicos", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    add_textbox(
        slide,
        LEFT,
        3.48,
        CONTENT_W,
        2.6,
        [
            {
                "text": "**Pipeline reproducible:** datos → features → modelo → evaluación, con semillas fijas y scripts versionables del repositorio.",
                "size": 15,
                "bullet": "1.",
                "space_after": 12,
            },
            {
                "text": "**Comparar candidatos:** dummy mayoritario, regresión logística, árbol de decisión (baseline del notebook), LightGBM flat de 526 clases y LightGBM jerárquico.",
                "size": 15,
                "bullet": "2.",
                "space_after": 12,
            },
            {
                "text": "**Justificar features y entrada–salida:** nunca se usan GRD, descripción, Peso v31, TIPO ni CDM como features.",
                "size": 15,
                "bullet": "3.",
                "space_after": 12,
            },
            {
                "text": "**Analizar desempeño y costo:** métricas por familia, severidad y GRD completo, más el impacto económico del error con el Peso v31.",
                "size": 15,
                "bullet": "4.",
                "space_after": 12,
            },
        ],
    )

    add_card(
        slide,
        LEFT,
        6.15,
        CONTENT_W,
        0.95,
        "Alcance",
        [
            "No es predecir el GRD al ingreso ni estimar el costo del egreso: el GRD se deriva de las mismas variables de entrada y el modelo reproduce el agrupador.",
        ],
        size=13,
    )


def slide_metodologia(prs: Presentation, metrics: dict | None) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Metodología")
    columns = n_features(metrics)
    features_label = (
        f"**Features ({f'{columns:,}'.replace(',', '.')} columnas dispersas):**"
        if columns
        else "**Features (matriz dispersa):**"
    )
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP,
        5.85,
        0.4,
        [{"text": "Datos, target y features", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP + 0.42,
        5.85,
        5.0,
        [
            {
                "text": "**Dataset:** 14.561 egresos × 68 columnas (35 diagnósticos CIE-10, 30 procedimientos CIE-9-MC, Edad, Sexo, GRD). Sin PII, sin fechas y sin ID; los nulos son el literal “-”.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Target jerárquico:** familia = primeros 5 dígitos (210 clases) y severidad = último dígito (1/2/3); GRD = familia ⊕ severidad (526 clases).",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": f"{features_label} edad con flags de edad 0 y > 100, sexo, multi-hot de 3.648 CIE-10 y 903 CIE-9-MC, one-hot de Diag 01 (1.491) y Proced 01 (528), n_diag/n_proced, flags de truncamiento y conteos por capítulo/categoría.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Sin fuga:** GRD, descripción, Peso v31, TIPO y CDM nunca entran como features.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
        ],
    )

    add_textbox(
        slide,
        6.85,
        CONTENT_TOP,
        5.85,
        0.4,
        [{"text": "Modelo, validación y métricas", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    add_textbox(
        slide,
        6.85,
        CONTENT_TOP + 0.42,
        5.85,
        5.0,
        [
            {
                "text": "**Modelo final:** dos LightGBM encadenados, P1(familia|x) de 210 clases y P2(severidad|x, familia) de 3 clases; predicción por regla de producto P1(f)·P2(s|f) sobre las top-5 familias, anulando los pares (familia, severidad) inválidos según catálogo.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Candidatos:** dummy mayoritario, regresión logística, árbol de decisión, LightGBM flat (526 clases) y LightGBM jerárquico.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Validación:** StratifiedGroupKFold(5, seed 42) con grupos = hash del vector de features (evita fuga por duplicados); fold 0 = test del 20 % intocable y folds 1–4 = desarrollo (CV).",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Métricas:** familia (accuracy, macro-F1, top-3/5), severidad (accuracy, macro-F1, cascada y oráculo), combinadas (exact-match del GRD, macro-F1 de 526 clases, top-3) y económica (MAE del Peso v31, tasa de error ponderada por peso).",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
            {
                "text": "**Por qué:** macro-F1 por el desbalance extremo (clase mayoritaria 5,58 %), top-k por la cola larga y peso GRD por el impacto financiero.",
                "size": 13.5,
                "bullet": "•",
                "space_after": 7,
            },
        ],
    )


def slide_calidad(prs: Presentation, figures: dict) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Análisis de datos: calidad")
    add_card(
        slide,
        LEFT,
        CONTENT_TOP,
        3.9,
        1.62,
        "Completitud",
        [
            "Nulos = literal “-”: 405.175 celdas de diagnóstico y 244.370 de procedimiento.",
            "Diag 01 y Proced 01 sin nulos; Diag 35 vacío en 99,8 % y Proced 30 en 92,7 %.",
        ],
        size=12,
    )
    add_card(
        slide,
        4.72,
        CONTENT_TOP,
        3.9,
        1.62,
        "Correctitud",
        [
            "144 filas duplicadas exactas y 156 con vector de features idéntico.",
            "11 vectores (126 filas, todas neonatales con edad 0) mapean a más de un GRD por falta del peso al nacer.",
        ],
        size=12,
    )
    add_card(
        slide,
        8.78,
        CONTENT_TOP,
        3.9,
        1.62,
        "Outliers y truncamiento",
        [
            "2 edades > 100 (filas 2589 y 6667) y 99 filas > 90; 1.395 filas con edad 0 (753 neonatales).",
            "1.063 filas (7,3 %) con los 30 procedimientos llenos: posible truncamiento.",
        ],
        size=12,
    )

    top = 3.45
    width = 5.95
    if figures.get("missingness"):
        _, height = add_picture(slide, figures["missingness"], LEFT, top, width)
        add_caption(
            slide,
            LEFT,
            top + height + 0.04,
            width,
            "La ausencia crece con la posición del slot: el egreso trae pocos códigos y el resto son campos vacíos.",
        )
    if figures.get("class_distribution"):
        _, height = add_picture(slide, figures["class_distribution"], 6.85, top, width)
        add_caption(
            slide,
            6.85,
            top + height + 0.04,
            width,
            "Cola larga: 526 GRD, la clase mayoritaria (146101 PH CESÁREA) es 5,58 % y 119 GRD cubren el 80 % de los egresos.",
        )


VALID_COLUMNS = {
    "family": "valid_family_macro_f1",
    "severity": "valid_severity_cascade_macro_f1",
    "exact": "valid_combined_exact_accuracy",
    "n": "valid_n",
}


def summary_from_comparison(comparison: list[dict] | None) -> dict:
    """Resumen numérico de la corrida --quick (split de desarrollo)."""
    if not comparison:
        return {}
    family = [float(row[VALID_COLUMNS["family"]]) for row in comparison]
    exact = [float(row[VALID_COLUMNS["exact"]]) for row in comparison]
    best = max(comparison, key=lambda row: float(row[VALID_COLUMNS["exact"]]))
    best_family = max(comparison, key=lambda row: float(row[VALID_COLUMNS["family"]]))
    dummy = next((row for row in comparison if row.get("model") == "B0"), None)
    models = [row.get("model", "—") for row in comparison]
    return {
        "n_valid": int(float(comparison[0][VALID_COLUMNS["n"]])),
        "family_min": min(family),
        "family_max": max(family),
        "exact_min": min(exact),
        "exact_max": max(exact),
        "best_model": best.get("model", "—"),
        "best_label": short_label(best),
        "best_family": float(best[VALID_COLUMNS["family"]]),
        "best_severity": float(best[VALID_COLUMNS["severity"]]),
        "best_exact": float(best[VALID_COLUMNS["exact"]]),
        "best_family_model": best_family.get("model", "—"),
        "dummy_exact": float(dummy[VALID_COLUMNS["exact"]]) if dummy else None,
        "models": models,
        "has_lightgbm": any(code.upper().startswith(("M", "C")) for code in models),
    }


def short_label(row: dict) -> str:
    """Etiqueta corta para la tabla: código + descripción sin paréntesis ni dos puntos."""
    code = row.get("model") or row.get("modelo") or "—"
    description = (row.get("description") or row.get("descripcion") or "").strip()
    for separator in ("(", ":"):
        if separator in description:
            description = description.split(separator)[0].strip()
    if len(description) > 44:
        description = description[:43].rstrip() + "…"
    return f"{code} · {description}" if description else str(code)


def add_picture_fit(slide, path: Path, left: float, top: float, max_width: float, max_height: float):
    """Inserta una imagen escalada para caber en la caja y devuelve (shape, alto)."""
    picture = slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(max_width))
    height = Emu(picture.height).inches
    if height > max_height:
        scale = max_height / height
        picture.width = Inches(max_width * scale)
        picture.height = Inches(height * scale)
        height = max_height
    return picture, height


def example_lines(example: dict | None) -> list[str]:
    """Viñetas con el ejemplo de predicción de example_prediction.json."""
    if not example:
        return []
    truth = example.get("truth") or {}
    prediction = example.get("prediction") or {}
    real = truth.get("grd") or "—"
    description = truth.get("grd_desc")
    predicted = prediction.get("grd") or "—"
    model = prediction.get("model") or "—"
    label = f"**GRD real {real}**" + (f" ({description})" if description else "")
    lines = [f"{label} → **predicho {predicted}** con el modelo {model}."]
    probabilities = []
    if prediction.get("family_prob") is not None:
        probabilities.append(f"P(familia) = {fmt(prediction['family_prob'])}")
    if prediction.get("severity_prob") is not None:
        probabilities.append(f"P(severidad) = {fmt(prediction['severity_prob'], 4)}")
    if probabilities:
        lines.append(" · ".join(probabilities))
    fold = example.get("fold")
    if fold is not None:
        lines.append(f"El ejemplo proviene del fold {fold} (test).")
    return lines


def slide_experimentos(prs: Presentation, comparison: list[dict] | None, metrics: dict | None, example: dict | None, figures: dict) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Experimentos: resultados preliminares")
    add_chip(slide, 8.95, 1.62, 3.7, 0.42, "Preliminar (corrida --quick)", size=11.5)

    if not comparison:
        add_card(
            slide,
            LEFT,
            CONTENT_TOP + 0.5,
            CONTENT_W,
            1.6,
            "Resultados en ejecución (pendiente)",
            [
                "El entrenamiento preliminar (--quick) sigue corriendo: esta lámina se completa con las cifras reales de reports/results/.",
                "No se muestran métricas estimadas; el script 05_build_presentation.py relee los archivos y reconstruye la lámina automáticamente.",
            ],
            size=15,
        )
        return

    rows = [["Modelo", "macro-F1 familia", "macro-F1 severidad", "Exact-match GRD"]]
    for row in comparison:
        rows.append(
            [
                short_label(row),
                fmt(row.get(VALID_COLUMNS["family"])),
                fmt(row.get(VALID_COLUMNS["severity"])),
                fmt(row.get(VALID_COLUMNS["exact"])),
            ]
        )
    table_top = 2.15
    row_height = 0.44
    add_table(
        slide,
        LEFT,
        table_top,
        [3.45, 1.5, 1.5, 1.5],
        rows,
        size=11.5,
        header_size=11.5,
        row_height=row_height,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    summary = summary_from_comparison(comparison)
    n_valid = f"{summary['n_valid']:,}".replace(",", ".")
    table_bottom = table_top + row_height * len(rows) + 0.1
    add_caption(
        slide,
        LEFT,
        table_bottom + 0.06,
        7.95,
        f"Métricas del split de desarrollo (fold 4, n = {n_valid}). El fold 0 de test no se usa para elegir modelos.",
        size=11.5,
    )

    missing = []
    if not figures.get("curves"):
        missing.append("learning_curves_quick.png")
    if not example:
        missing.append("example_prediction.json de la corrida --quick")
    pending = []
    if not summary["has_lightgbm"]:
        pending.append(
            f"La corrida --quick terminó con {', '.join(summary['models'])}; los modelos LightGBM (M1/C1) aún no se entrenan."
        )
    if missing:
        pending.append("Todavía no se generan: " + " y ".join(missing) + ".")

    example_items = example_lines(example)
    if example_items and pending:
        add_card(slide, 8.85, 6.0, 3.8, 1.3, "Ejemplo y pendientes", example_items + pending, size=11)
    elif example_items:
        add_card(slide, 8.85, 6.0, 3.8, 1.3, "Ejemplo de predicción", example_items, size=11)
    elif pending:
        add_card(slide, 8.85, 6.0, 3.8, 1.3, "Pendiente en esta lámina", pending, size=11)

    top = 2.15
    if figures.get("confusion"):
        _, height = add_picture_fit(slide, figures["confusion"], 8.85, top, 3.8, 3.3)
        add_caption(
            slide,
            8.85,
            top + height + 0.05,
            3.8,
            "Matriz de confusión de severidad de la corrida --quick; el modelo y el split se indican en el título de la figura.",
            size=11,
        )

    curves_top = table_bottom + 0.55
    if figures.get("curves") and (7.3 - curves_top) >= 1.2:
        add_picture_fit(slide, figures["curves"], LEFT, curves_top, 6.55, 7.3 - curves_top)


def slide_discusion(prs: Presentation, comparison: list[dict] | None) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Discusión")
    summary = summary_from_comparison(comparison)
    if summary:
        n_valid = f"{summary['n_valid']:,}".replace(",", ".")
        lectura = [
            f"Mejor modelo en el split de desarrollo (n = {n_valid}): {summary['best_label']} con macro-F1 de familia {fmt(summary['best_family'])}, severidad {fmt(summary['best_severity'])} y exact-match del GRD {fmt(summary['best_exact'])}.",
        ]
        if summary["dummy_exact"] is not None:
            lectura.append(
                f"El dummy mayoritario (familia más frecuente + severidad prior) queda en exact-match {fmt(summary['dummy_exact'])}: es la referencia mínima contra la que se mide el resto."
            )
        if not summary["has_lightgbm"]:
            lectura.append("Falta la corrida de LightGBM (M1/C1), que es el modelo que propone el diseño.")
        elif summary["best_family_model"] != summary["best_model"]:
            lectura.append(
                f"{summary['best_model']} lidera en exact-match del GRD y en severidad, mientras {summary['best_family_model']} lidera en macro-F1 de familia ({fmt(summary['family_max'])})."
            )
        else:
            lectura.append(
                f"El rango entre modelos es amplio: macro-F1 de familia de {fmt(summary['family_min'])} a {fmt(summary['family_max'])}."
            )
    else:
        lectura = [
            "Resultados preliminares en ejecución: la lectura se actualiza con las cifras de reports/results/."
        ]
    add_card(
        slide,
        LEFT,
        CONTENT_TOP,
        5.85,
        2.05,
        "Qué nos dicen los resultados",
        lectura,
        size=12.5,
    )
    add_card(
        slide,
        6.85,
        CONTENT_TOP,
        5.85,
        2.05,
        "Fuga por construcción",
        [
            "14.394 de 14.405 vectores distintos mapean a un único GRD: las métricas miden fidelidad al agrupador, no capacidad de predecir al ingreso.",
            "Los 11 vectores ambiguos (126 filas neonatales) son el único caso donde la entrada no determina el GRD.",
        ],
        size=13,
    )
    add_card(
        slide,
        LEFT,
        3.87,
        5.85,
        2.05,
        "Cola larga",
        [
            "76 clases con un solo ejemplo y 199 con menos de 5: el macro-F1 no puede llegar a 1,0.",
            "32 familias tienen un solo nivel de severidad (21 de ellas con una sola fila): la etapa de severidad no aporta información ahí.",
        ],
        size=13,
    )
    add_card(
        slide,
        6.85,
        3.87,
        5.85,
        2.05,
        "Error económico",
        [
            "El Peso v31 varía entre 0 y 12,3925 (mediana 0,637): equivocarse de GRD no cuesta lo mismo en todos los casos.",
            "Por eso reportamos MAE del peso y tasa de error ponderada por peso, además de las métricas de clasificación.",
        ],
        size=13,
    )
    add_card(
        slide,
        LEFT,
        6.12,
        CONTENT_W,
        0.98,
        "Implicancia para el informe final",
        [
            "Toda la iteración ocurre en los folds 1–4; el fold 0 (test del 20 %) se reporta una sola vez, al cierre, con el modelo congelado.",
        ],
        size=13,
    )


def slide_conclusion(prs: Presentation, comparison: list[dict] | None) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Conclusión y siguientes pasos")
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP,
        CONTENT_W,
        0.4,
        [{"text": "Conclusiones preliminares", "size": 17, "color": ORANGE, "bold": True, "space_after": 2}],
    )
    conclusions = [
        "El problema está bien formulado y es reproducible: 526 GRD = 210 familias con hasta 3 niveles de severidad, con features 100 % disponibles en el egreso codificado.",
        "La formulación jerárquica familia → severidad es la apuesta metodológica, apoyada en DRG-LLaMA (top-1 de 52,0 % a 67,8 % / 67,5 %).",
        "El diseño de validación (StratifiedGroupKFold agrupado por hash del vector de features) evita la fuga por duplicados y deja el fold 0 intocable hasta la entrega final.",
    ]
    summary = summary_from_comparison(comparison)
    if summary:
        conclusions.append(
            f"Primeras cifras (--quick): {summary['best_label']} alcanza macro-F1 de familia {fmt(summary['best_family'])} y exact-match del GRD {fmt(summary['best_exact'])} en el split de desarrollo."
        )
        if not summary["has_lightgbm"]:
            conclusions.append(
                "La corrida de LightGBM (M1/C1) sigue pendiente: es la que decide si la formulación jerárquica aporta."
            )
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP + 0.42,
        CONTENT_W,
        2.0,
        [
            {"text": text, "size": 13.5, "bullet": "•", "space_after": 7}
            for text in conclusions
        ],
    )

    add_card(
        slide,
        LEFT,
        4.25,
        5.85,
        2.35,
        "Plan al 4 de enero",
        [
            "CV completa con búsqueda de hiperparámetros sobre los folds 1–4.",
            "Ablación de features y análisis de errores por familia y severidad.",
            "Paper IEEE Access de 6 páginas y repositorio final con modelo y scripts.",
        ],
        size=13,
    )
    add_card(
        slide,
        6.85,
        4.25,
        5.85,
        2.35,
        "Propuesta de mejora",
        [
            "Usar features disponibles al ingreso para una predicción realmente temprana.",
            "Modelar la severidad como variable ordinal en lugar de 3 clases independientes.",
            "Pérdida cost-sensitive con el Peso v31 y validación externa en otro hospital.",
        ],
        size=13,
    )


def slide_referencias(prs: Presentation) -> None:
    slide = new_slide(prs, LAYOUT_TITLE_ONLY, "Referencias")
    refs = [
        "Zhang Y. et al. (2026). Intelligent diagnosis-related group classification for 134,189 patients in eastern China using machine learning. Journal of Intelligent Medicine. DOI 10.1002/jim4.70050",
        "Nugroho S. et al. (2026). Predicting cancer-related INA-CBG classifications using explainable and uncertainty-aware machine learning: a retrospective hospital-based study. Array. DOI 10.1016/j.array.2026.101414",
        "Wang H. et al. (2024). DRG-LLaMA: tuning LLaMA model to predict diagnosis-related group for hospitalized patients. npj Digital Medicine. DOI 10.1038/s41746-023-00989-3",
        "Liu X. et al. (2021). DRG grouping by machine learning: from expert-oriented to data-based method. BMC Medical Informatics and Decision Making. DOI 10.1186/s12911-021-01676-7",
        "Cid C. et al. (2024). Lecciones y desafíos del uso de los grupos relacionados por el diagnóstico en Chile. Revista Panamericana de Salud Pública. DOI 10.26633/RPSP.2024.67",
        "Ministerio de Salud de Chile, Subsecretaría de Salud Pública (2024). Decreto 74 exento, de 23 de diciembre de 2024: Aprueba Norma Técnica N° 238 para la implementación de la Modalidad de Cobertura Complementaria del Fondo Nacional de Salud. Diario Oficial, Núm. 44.035, 28-12-2024 (CVE 2589315). https://www.bcn.cl/leychile/navegar?idNorma=1209795",
    ]
    add_textbox(
        slide,
        LEFT,
        CONTENT_TOP,
        CONTENT_W,
        5.3,
        [
            {
                "text": ref,
                "size": 13.5,
                "bullet": "•",
                "space_after": 11,
                "line_spacing": 1.0,
            }
            for ref in refs
        ],
    )


# --------------------------------------------------------------------------- #
# Construcción
# --------------------------------------------------------------------------- #
def extract_logo(prs: Presentation) -> dict:
    """Extrae el logo UNAB de la portada de la plantilla."""
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.shape_type is not None and shape.name.lower().startswith("imagen"):
                image = shape.image
                path = ASSETS_DIR / f"logo_unab.{image.ext}"
                path.write_bytes(image.blob)
                return {
                    "path": path,
                    "left": shape.left,
                    "top": shape.top,
                    "width": shape.width,
                }
    raise RuntimeError("No se encontró el logo en la plantilla")


def clear_slides(prs: Presentation) -> None:
    """Borra todas las láminas de la plantilla copiada."""
    id_list = prs.slides._sldIdLst
    for slide_id in list(id_list):
        rel_id = slide_id.get(
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        )
        prs.part.drop_rel(rel_id)
        id_list.remove(slide_id)


def build() -> None:
    prepare_template()
    prs = Presentation(str(TEMPLATE_COPY))
    logo = extract_logo(prs)
    clear_slides(prs)

    figures = {
        "missingness": copy_asset(EDA_FIGURES_DIR / "eda_missingness.png"),
        "class_distribution": copy_asset(EDA_FIGURES_DIR / "eda_class_distribution.png"),
        "confusion": copy_asset(RESULTS_FIGURES_DIR / "confusion_severity_quick.png"),
        "curves": copy_asset(RESULTS_FIGURES_DIR / "learning_curves_quick.png"),
    }

    comparison = read_comparison()
    metrics = read_metrics()
    example = read_example()

    slide_portada(prs, logo)
    slide_introduccion(prs)
    slide_bibliografia(prs)
    slide_objetivo(prs)
    slide_metodologia(prs, metrics)
    slide_calidad(prs, figures)
    slide_experimentos(prs, comparison, metrics, example, figures)
    slide_discusion(prs, comparison)
    slide_conclusion(prs, comparison)
    slide_referencias(prs)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT))

    print(f"Presentación escrita en: {OUTPUT}")
    print(f"Láminas: {len(prs.slides._sldIdLst)}")
    print(f"Resultados preliminares: {'sí' if comparison else 'NO (lámina 7 pendiente)'}")


# --------------------------------------------------------------------------- #
# Validación
# --------------------------------------------------------------------------- #
FORBIDDEN_TEXT = ["indicar", "incluir referencias", "cuál es el plan", "¿por qué es importante"]


def slide_text(slide) -> str:
    """Texto visible de una lámina (cuadros de texto y tablas)."""
    chunks = []
    for shape in slide.shapes:
        if shape.has_text_frame:
            chunks.extend(paragraph.text for paragraph in shape.text_frame.paragraphs)
        if shape.has_table:
            for row in shape.table.rows:
                chunks.extend(cell.text for cell in row.cells)
    return "\n".join(chunks)


def validate() -> int:
    """Reabre el pptx generado y comprueba láminas, títulos e imágenes."""
    prs = Presentation(str(OUTPUT))
    print(f"Archivo: {OUTPUT}")
    print(f"Tamaño: {Emu(prs.slide_width).inches:.3f} x {Emu(prs.slide_height).inches:.3f} in")
    print(f"Nº de láminas: {len(prs.slides)}")
    print("-" * 72)

    problems: list[str] = []
    if len(prs.slides) != 10:
        problems.append(f"se esperaban 10 láminas y hay {len(prs.slides)}")

    for index, slide in enumerate(prs.slides, start=1):
        title = slide.shapes.title.text if slide.shapes.title is not None else "(sin título)"
        pictures = [shape for shape in slide.shapes if shape.shape_type == 13]
        tables = [shape for shape in slide.shapes if shape.has_table]
        text = slide_text(slide)
        hits = [needle for needle in FORBIDDEN_TEXT if needle in text.lower()]
        if hits:
            problems.append(f"lámina {index}: contiene texto de instrucciones {hits}")
        print(f"Lámina {index:2d} | {title}")
        print(f"          imágenes={len(pictures)} tablas={len(tables)} caracteres={len(text)}")
        for picture in pictures:
            print(
                f"            img {Emu(picture.width).inches:.2f}x{Emu(picture.height).inches:.2f} in"
                f" ({picture.image.size[0]}x{picture.image.size[1]} px)"
            )

    print("-" * 72)
    comparison = read_comparison()
    if comparison:
        print(f"quick_model_comparison.csv: {len(comparison)} filas")
        slide7 = slide_text(prs.slides[6])
        missing = []
        for row in comparison:
            for column in ("family", "severity", "exact"):
                value = row.get(VALID_COLUMNS[column])
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if fmt(number) not in slide7:
                    missing.append((row.get("model"), column, value))
        if missing:
            print(f"  AVISO: cifras del CSV ausentes en la lámina 7: {missing[:8]}")
        else:
            print("  OK: las cifras mostradas en la lámina 7 coinciden con el CSV")
    else:
        print("quick_model_comparison.csv: NO existe (lámina 7 en modo pendiente)")

    metrics = read_metrics()
    print(f"metrics_quick.json: {'claves=' + str(list(metrics)[:12]) if metrics else 'NO existe'}")
    print("-" * 72)

    if problems:
        print("PROBLEMAS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("VALIDACIÓN OK: 10 láminas y sin recuadros de instrucciones")
    return 0


if __name__ == "__main__":
    if "--validate" in sys.argv[1:]:
        sys.exit(validate())
    sys.exit(build())
