"""Análisis exploratorio y calidad del dataset El Pino (MSI608).

Calcula las métricas de calidad, escribe las tablas en ``reports/eda/tables/``
y las figuras PNG (300 dpi, fondo blanco) en ``reports/eda/figures/``.

Uso desde la raíz del repositorio::

    .venv\\Scripts\\python.exe scripts\\01_eda.py

El notebook ``notebooks/01_eda_calidad.ipynb`` reutiliza estas funciones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":  # backend sin pantalla solo al ejecutar como script
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grd import config, data  # noqa: E402

TABLES_DIR = config.REPORTS_DIR / "eda" / "tables"
FIGURES_DIR = config.REPORTS_DIR / "eda" / "figures"

DIAG_COLUMNS = data.DIAG_COLUMNS
PROCED_COLUMNS = data.PROCED_COLUMNS
FEATURE_COLUMNS = DIAG_COLUMNS + PROCED_COLUMNS
DEMO_COLUMNS = [data.AGE_COLUMN, data.SEX_COLUMN]

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    }
)


# --------------------------------------------------------------------------- #
# Carga y preparación
# --------------------------------------------------------------------------- #
def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devuelve (raw, frame enriquecido, catálogos)."""
    raw = data.load_raw()
    frame = data.parse_demographics(data.add_targets(raw))
    catalogs = data.load_catalogs()
    return raw, frame, catalogs


def code_matrix(raw: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Matriz de códigos (sin descripción) para las columnas dadas."""
    return raw[columns].apply(lambda col: col.map(data.split_code))


# --------------------------------------------------------------------------- #
# Métricas de calidad
# --------------------------------------------------------------------------- #
def missingness(raw: pd.DataFrame) -> pd.DataFrame:
    """Porcentaje y cantidad de celdas vacías (``-``) por columna."""
    rows = []
    for column in DIAG_COLUMNS + PROCED_COLUMNS:
        codes = raw[column].map(data.split_code)
        empty = int((codes == "").sum())
        rows.append(
            {
                "columna": column,
                "grupo": "Diag" if column.startswith("Diag") else "Proced",
                "celdas_vacias": empty,
                "pct_vacias": round(100 * empty / len(raw), 4),
            }
        )
    return pd.DataFrame(rows)


def quality_metrics(
    raw: pd.DataFrame, frame: pd.DataFrame, catalogs: dict, miss: pd.DataFrame
) -> dict[str, object]:
    """Calcula todas las métricas de calidad reportadas en el EDA."""
    diag_codes = code_matrix(raw, DIAG_COLUMNS)
    proc_codes = code_matrix(raw, PROCED_COLUMNS)

    diag_unique = {c for c in diag_codes.to_numpy().ravel() if c}
    proc_unique = {c for c in proc_codes.to_numpy().ravel() if c}

    grd_counts = frame["grd_code"].value_counts()
    severity_counts = frame["severity"].value_counts().sort_index()

    family_levels = frame.groupby("family")["severity"].nunique()
    family_sizes = frame.groupby("family").size()

    # Vectores de features idénticos: vector completo (65 códigos + edad + sexo)
    full_vector = FEATURE_COLUMNS + DEMO_COLUMNS
    dup_full = int(raw.duplicated(subset=full_vector).sum())
    dup_codes = int(raw.duplicated(subset=FEATURE_COLUMNS).sum())

    n_vec_full, n_rows_full, codes_full, rows_full = _multi_grd_vectors(raw, full_vector)
    n_vec_codes, n_rows_codes, _, _ = _multi_grd_vectors(raw, FEATURE_COLUMNS)
    multi_grd_codes = codes_full
    multi_keys = n_vec_full

    age = frame["age"]
    neonatos = frame["family"].isin(_neonatal_families(catalogs))
    u_rows = int(diag_codes.apply(lambda col: col.str.startswith("U")).any(axis=1).sum())

    diag_full = int((diag_codes != "").all(axis=1).sum())
    proc_full = int((proc_codes != "").all(axis=1).sum())
    both_full = int(
        ((diag_codes != "").all(axis=1) & (proc_codes != "").all(axis=1)).sum()
    )

    repeated_procedures = int(
        proc_codes.apply(lambda row: _has_repeat(row), axis=1).sum()
    )

    diag01 = diag_codes[DIAG_COLUMNS[0]]
    z762 = int((diag01 == "Z76.2").sum())
    z762_adultos = int(((diag01 == "Z76.2") & (age > 18)).sum())

    outliers = frame.index[age > 100].to_numpy()
    cumulative = grd_counts.cumsum() / grd_counts.sum()
    cover80 = int((cumulative < 0.8).sum() + 1)

    # Edad 0 con diagnóstico principal ginecológico (N70-N98) u obstétrico (O00-O99)
    gineco_mask = (age == 0) & diag01.str.match(r"^N(7[0-9]|8[0-9]|9[0-8])")
    obst_mask = (age == 0) & diag01.str.startswith("O")
    cdm_femenino = (age == 0) & frame["grd_code"].map(
        lambda code: "REPRODUCTOR FEMENINO" in catalogs["irgrd"][code]["cdm_descripcion"].upper()
    )

    metrics: dict[str, object] = {
        "filas": int(raw.shape[0]),
        "columnas": int(raw.shape[1]),
        "celdas_diag_vacias": int(miss.loc[miss["grupo"] == "Diag", "celdas_vacias"].sum()),
        "celdas_proced_vacias": int(miss.loc[miss["grupo"] == "Proced", "celdas_vacias"].sum()),
        "pct_vacias_diag01": float(miss.loc[miss["columna"] == DIAG_COLUMNS[0], "pct_vacias"].iloc[0]),
        "pct_vacias_diag35": float(miss.loc[miss["columna"] == DIAG_COLUMNS[-1], "pct_vacias"].iloc[0]),
        "pct_vacias_proced01": float(miss.loc[miss["columna"] == PROCED_COLUMNS[0], "pct_vacias"].iloc[0]),
        "pct_vacias_proced30": float(miss.loc[miss["columna"] == PROCED_COLUMNS[-1], "pct_vacias"].iloc[0]),
        "codigos_cie10_unicos": len(diag_unique),
        "codigos_cie9_unicos": len(proc_unique),
        "grd_unicos": int(frame["grd_code"].nunique()),
        "familias_unicas": int(frame["family"].nunique()),
        "severidad_1": int(severity_counts.get(1, 0)),
        "severidad_2": int(severity_counts.get(2, 0)),
        "severidad_3": int(severity_counts.get(3, 0)),
        "familias_multi_nivel": int((family_levels >= 2).sum()),
        "familias_un_solo_nivel": int((family_levels == 1).sum()),
        "familias_tamano_1": int((family_sizes == 1).sum()),
        "familias_tamano_2_5": int(((family_sizes >= 2) & (family_sizes <= 5)).sum()),
        "familias_tamano_6_20": int(((family_sizes >= 6) & (family_sizes <= 20)).sum()),
        "familias_tamano_21_100": int(((family_sizes >= 21) & (family_sizes <= 100)).sum()),
        "familias_tamano_mas_100": int((family_sizes > 100).sum()),
        "familia_tamano_max": int(family_sizes.max()),
        "familia_tamano_mediana": float(family_sizes.median()),
        "filas_duplicadas_exactas": int(raw.duplicated().sum()),
        "filas_vector_features_identico": dup_full,
        "filas_vector_solo_codigos_identico": dup_codes,
        "vectores_multi_grd": int(multi_keys),
        "filas_vectores_multi_grd": n_rows_full,
        "edad_max_vectores_multi_grd": int(frame.iloc[rows_full]["age"].max()) if rows_full else 0,
        "grd_en_vectores_multi": ",".join(multi_grd_codes),
        "vectores_multi_grd_solo_codigos": n_vec_codes,
        "filas_vectores_multi_grd_solo_codigos": n_rows_codes,
        "edad_cero_filas": int((age == 0).sum()),
        "edad_cero_no_neonatales": int(((age == 0) & ~neonatos).sum()),
        "edad_cero_neonatales": int(((age == 0) & neonatos).sum()),
        "edad_mayor_90": int((age > 90).sum()),
        "edad_mayor_100": int((age > 100).sum()),
        "filas_edad_mayor_100_1based": ",".join(str(int(i) + 1) for i in outliers),
        "filas_ginecologicas_edad_cero": int(gineco_mask.sum()),
        "filas_ginecologicas_edad_cero_1based": ",".join(
            str(int(i) + 1) for i in frame.index[gineco_mask]
        ),
        "filas_obstetricas_edad_cero": int(obst_mask.sum()),
        "filas_cdm_reproductor_femenino_edad_cero": int(cdm_femenino.sum()),
        "z762_principal_filas": z762,
        "z762_principal_edad_mayor_18": z762_adultos,
        "filas_procedimientos_repetidos": repeated_procedures,
        "filas_30_procedimientos": proc_full,
        "filas_35_diagnosticos": diag_full,
        "filas_ambos_topes": both_full,
        "filas_con_codigos_u": u_rows,
        "grd_top_codigo": str(grd_counts.index[0]),
        "grd_top_filas": int(grd_counts.iloc[0]),
        "grd_top_pct": round(100 * grd_counts.iloc[0] / len(frame), 4),
        "clases_con_1_ejemplo": int((grd_counts == 1).sum()),
        "clases_menos_de_5": int((grd_counts < 5).sum()),
        "clases_menos_de_10": int((grd_counts < 10).sum()),
        "codigos_cubren_80pct": cover80,
    }
    return metrics


def _has_repeat(row: pd.Series) -> bool:
    values = [v for v in row if v]
    return len(values) != len(set(values))


def _neonatal_families(catalogs: dict) -> set[str]:
    """Familias GRD cuyo CDM corresponde a neonatos."""
    neonatal = set()
    for code, entry in catalogs["irgrd"].items():
        if "NEONAT" in entry["cdm_descripcion"].upper():
            neonatal.add(code[:5])
    return neonatal


def _multi_grd_vectors(
    raw: pd.DataFrame, columns: list[str]
) -> tuple[int, int, list[str], list[int]]:
    """Vectores (según `columns`) que se repiten con más de un GRD distinto.

    Devuelve (n_vectores, n_filas implicadas, códigos GRD involucrados, posiciones).
    """
    grouped = raw.groupby(columns, sort=False)
    counts = grouped[data.GRD_COLUMN].nunique()
    keys = counts[counts > 1].index
    if len(keys) == 0:
        return 0, 0, [], []
    positions = grouped.indices
    rows = [int(i) for key in keys for i in positions[key]]
    codes = sorted({data.split_code(v) for v in raw.iloc[rows][data.GRD_COLUMN]})
    return int(len(keys)), len(rows), codes, rows


# --------------------------------------------------------------------------- #
# Tablas
# --------------------------------------------------------------------------- #
def family_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Soporte por familia GRD (5 primeros dígitos del código)."""
    grouped = frame.groupby("family")
    table = pd.DataFrame(
        {
            "n_filas": grouped.size(),
            "n_codigos_grd": grouped["grd_code"].nunique(),
            "n_niveles_severidad": grouped["severity"].nunique(),
            "niveles_severidad": grouped["severity"].apply(
                lambda s: "|".join(str(v) for v in sorted(s.unique()))
            ),
        }
    ).reset_index()
    table["pct_filas"] = (100 * table["n_filas"] / len(frame)).round(4)
    table["un_solo_nivel"] = table["n_niveles_severidad"] == 1
    return table.sort_values("n_filas", ascending=False, ignore_index=True)


def severity_counts(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame["severity"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "severidad": counts.index,
            "n_filas": counts.to_numpy(),
            "pct_filas": (100 * counts.to_numpy() / len(frame)).round(4),
        }
    )


def top_grd(frame: pd.DataFrame, catalogs: dict) -> pd.DataFrame:
    """Ranking completo de códigos GRD (ordenado de mayor a menor soporte)."""
    counts = frame["grd_code"].value_counts()
    table = pd.DataFrame(
        {
            "grd_code": counts.index,
            "n_filas": counts.to_numpy(),
        }
    )
    table["grd_desc"] = table["grd_code"].map(
        lambda code: catalogs["irgrd"][code]["descripcion"]
    )
    table["family"] = table["grd_code"].str[:5]
    table["severity"] = table["grd_code"].str[-1].astype(int)
    table["peso_v31"] = table["grd_code"].map(catalogs["weight_map"])
    table["pct_filas"] = (100 * table["n_filas"] / len(frame)).round(4)
    table["pct_acumulado"] = (100 * table["n_filas"].cumsum() / len(frame)).round(4)
    return table


def catalog_coverage(raw: pd.DataFrame, catalogs: dict) -> pd.DataFrame:
    """Cobertura de los catálogos CIE-10 y CIE-9 sobre los códigos del dataset."""
    diag_unique = {c for c in code_matrix(raw, DIAG_COLUMNS).to_numpy().ravel() if c}
    proc_unique = {c for c in code_matrix(raw, PROCED_COLUMNS).to_numpy().ravel() if c}
    nativos = set(catalogs["cie10"]) - set(data.CIE10_CHAPTER_FALLBACK)

    rows = [
        {
            "catalogo": "CIE-10",
            "codigos_dataset": len(diag_unique),
            "codigos_catalogo": len(nativos),
            "codigos_cubiertos": len(diag_unique & nativos),
            "codigos_faltantes": ",".join(sorted(diag_unique - nativos)),
        },
        {
            "catalogo": "CIE-9",
            "codigos_dataset": len(proc_unique),
            "codigos_catalogo": len(catalogs["cie9"]),
            "codigos_cubiertos": len(proc_unique & set(catalogs["cie9"])),
            "codigos_faltantes": ",".join(sorted(proc_unique - set(catalogs["cie9"]))),
        },
        {
            "catalogo": "IR-GRD v3.1",
            "codigos_dataset": int(raw[data.GRD_COLUMN].map(data.split_code).nunique()),
            "codigos_catalogo": len(catalogs["irgrd"]),
            "codigos_cubiertos": len(
                set(raw[data.GRD_COLUMN].map(data.split_code)) & set(catalogs["irgrd"])
            ),
            "codigos_faltantes": "",
        },
    ]
    table = pd.DataFrame(rows)
    table["pct_cobertura"] = (
        100 * table["codigos_cubiertos"] / table["codigos_dataset"]
    ).round(4)
    return table


def quality_summary(metrics: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metrica": list(metrics.keys()),
            "valor": [str(v) for v in metrics.values()],
        }
    )


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def fig_class_distribution(frame: pd.DataFrame) -> Path:
    family_sizes = frame.groupby("family").size().sort_values(ascending=False)
    severity = frame["severity"].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].bar(range(len(family_sizes)), family_sizes.to_numpy(), color="#2b6cb0", width=1.0)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Familias GRD ordenadas por soporte")
    axes[0].set_ylabel("Filas (escala log)")
    axes[0].set_title(f"Soporte por familia GRD ({len(family_sizes)} familias)")
    axes[0].set_xlim(-1, len(family_sizes))

    colors = ["#2b6cb0", "#dd6b20", "#c53030"]
    axes[1].bar(severity.index.astype(str), severity.to_numpy(), color=colors[: len(severity)])
    for x, y in zip(severity.index.astype(str), severity.to_numpy()):
        axes[1].text(x, y, f"{y:,}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xlabel("Severidad")
    axes[1].set_ylabel("Filas")
    axes[1].set_title("Distribución de severidad")
    axes[1].set_ylim(0, severity.max() * 1.15)
    return _save(fig, "eda_class_distribution.png")


def fig_missingness(miss: pd.DataFrame) -> Path:
    diag = miss[miss["grupo"] == "Diag"].reset_index(drop=True)
    proc = miss[miss["grupo"] == "Proced"].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, table, titulo, color in (
        (axes[0], diag, "Diagnósticos (Diag 01–35)", "#2b6cb0"),
        (axes[1], proc, "Procedimientos (Proced 01–30)", "#2f855a"),
    ):
        ax.bar(range(1, len(table) + 1), table["pct_vacias"], color=color)
        ax.set_xlabel("Posición del slot")
        ax.set_ylabel("% de celdas vacías ('-')")
        ax.set_title(titulo)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Ausencia de datos por posición", y=1.02)
    return _save(fig, "eda_missingness.png")


def fig_age_sex(frame: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].hist(frame["age"], bins=range(0, int(frame["age"].max()) + 5, 5), color="#2b6cb0", edgecolor="white")
    axes[0].set_xlabel("Edad (años)")
    axes[0].set_ylabel("Filas")
    axes[0].set_title("Distribución de edad")
    axes[0].grid(axis="y", alpha=0.3)

    sex = frame["sex"].value_counts()
    axes[1].bar(sex.index, sex.to_numpy(), color=["#2b6cb0", "#c53030"])
    for x, y in zip(sex.index, sex.to_numpy()):
        axes[1].text(x, y, f"{y:,}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Filas")
    axes[1].set_title("Distribución por sexo")
    axes[1].set_ylim(0, sex.max() * 1.15)
    return _save(fig, "eda_age_sex.png")


def fig_top_codes(raw: pd.DataFrame, catalogs: dict) -> Path:
    diag_codes = code_matrix(raw, DIAG_COLUMNS)
    proc_codes = code_matrix(raw, PROCED_COLUMNS)

    top_diag = diag_codes[DIAG_COLUMNS[0]].value_counts().head(15)
    top_proc = proc_codes[PROCED_COLUMNS[0]].value_counts().head(15)
    chapters = (
        diag_codes[DIAG_COLUMNS[0]]
        .map(lambda code: catalogs["cie10"].get(code, {}).get("chapter", ""))
        .replace("", "Sin capítulo")
        .value_counts()
        .head(10)
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    axes[0].barh(top_diag.index[::-1], top_diag.to_numpy()[::-1], color="#2b6cb0")
    axes[0].set_title("Top-15 diagnóstico principal (CIE-10)")
    axes[0].set_xlabel("Filas")
    axes[1].barh(top_proc.index[::-1], top_proc.to_numpy()[::-1], color="#2f855a")
    axes[1].set_title("Top-15 procedimiento principal (CIE-9)")
    axes[1].set_xlabel("Filas")
    labels = [c.split("  ")[0] if "  " in c else c[:12] for c in chapters.index[::-1]]
    axes[2].barh(labels, chapters.to_numpy()[::-1], color="#dd6b20")
    axes[2].set_title("Capítulos CIE-10 del diagnóstico principal")
    axes[2].set_xlabel("Filas")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    return _save(fig, "eda_top_codes.png")


def fig_family_severity(frame: pd.DataFrame) -> Path:
    top = frame["family"].value_counts().head(30).index
    table = (
        frame[frame["family"].isin(top)]
        .pivot_table(index="family", columns="severity", values="grd_code", aggfunc="count", fill_value=0)
        .reindex(top)
    )
    fig, ax = plt.subplots(figsize=(13, 5.2))
    bottom = np.zeros(len(table))
    colors = {1: "#2b6cb0", 2: "#dd6b20", 3: "#c53030"}
    for severity in table.columns:
        values = table[severity].to_numpy()
        ax.bar(table.index, values, bottom=bottom, label=f"Severidad {severity}", color=colors.get(severity))
        bottom += values
    ax.set_xlabel("Familia GRD (top-30 por soporte)")
    ax.set_ylabel("Filas")
    ax.set_title("Composición por severidad en las 30 familias más frecuentes")
    ax.legend()
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, "eda_family_severity.png")


# --------------------------------------------------------------------------- #
# Orquestación
# --------------------------------------------------------------------------- #
def write_tables(
    raw: pd.DataFrame,
    frame: pd.DataFrame,
    catalogs: dict,
    miss: pd.DataFrame,
    metrics: dict[str, object],
) -> None:
    """Escribe todas las tablas CSV en ``reports/eda/tables/``."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    miss.to_csv(TABLES_DIR / "tbl_missingness.csv", index=False, encoding="utf-8")
    quality_summary(metrics).to_csv(
        TABLES_DIR / "tbl_quality_summary.csv", index=False, encoding="utf-8"
    )
    family_stats(frame).to_csv(
        TABLES_DIR / "tbl_family_stats.csv", index=False, encoding="utf-8"
    )
    severity_counts(frame).to_csv(
        TABLES_DIR / "tbl_severity_counts.csv", index=False, encoding="utf-8"
    )
    top_grd(frame, catalogs).to_csv(
        TABLES_DIR / "tbl_top_grd.csv", index=False, encoding="utf-8"
    )
    catalog_coverage(raw, catalogs).to_csv(
        TABLES_DIR / "tbl_catalog_coverage.csv", index=False, encoding="utf-8"
    )


def build_figures(
    raw: pd.DataFrame, frame: pd.DataFrame, catalogs: dict, miss: pd.DataFrame
) -> list[Path]:
    """Genera las cinco figuras PNG y devuelve sus rutas."""
    return [
        fig_class_distribution(frame),
        fig_missingness(miss),
        fig_age_sex(frame),
        fig_top_codes(raw, catalogs),
        fig_family_severity(frame),
    ]


def build_all() -> dict[str, object]:
    """Calcula todo, escribe tablas y figuras, y devuelve las métricas."""
    raw, frame, catalogs = load_frames()
    miss = missingness(raw)
    metrics = quality_metrics(raw, frame, catalogs, miss)
    write_tables(raw, frame, catalogs, miss, metrics)
    build_figures(raw, frame, catalogs, miss)
    return metrics


def main() -> None:
    metrics = build_all()
    print(f"Tablas en {TABLES_DIR}")
    print(f"Figuras en {FIGURES_DIR}")
    for key, value in metrics.items():
        print(f"{key:45s} {value}")


if __name__ == "__main__":
    main()
