"""Pruebas del módulo de datos y catálogos (grd.data)."""

from __future__ import annotations

import hashlib

import pytest

from grd import config, data


@pytest.fixture(scope="module")
def raw():
    return data.load_raw()


@pytest.fixture(scope="module")
def targets(raw):
    return data.add_targets(raw)


@pytest.fixture(scope="module")
def catalogs():
    return data.load_catalogs()


def _unique_codes(frame, columns):
    codes = {data.split_code(value) for column in columns for value in frame[column]}
    codes.discard("")
    return codes


def test_raw_shape_and_columns(raw):
    assert raw.shape == (14561, 68)
    assert list(raw.columns) == data.RAW_COLUMNS
    assert len(data.RAW_COLUMNS) == 68


def test_split_code():
    assert data.split_code("-") == ""
    assert data.split_code("") == ""
    assert data.split_code("   ") == ""
    assert data.split_code("A41.8 - Otras septicemias especificadas") == "A41.8"
    assert data.split_code("A41.8") == "A41.8"
    assert data.split_code("041013 - PH ECMO - W/MCC") == "041013"


def test_targets_counts(targets):
    assert targets["grd_code"].nunique() == 526
    assert targets["family"].nunique() == 210
    assert targets["severity"].value_counts().to_dict() == {1: 7314, 2: 3451, 3: 3796}


def test_grd_code_preserves_leading_zero(targets):
    codes = set(targets["grd_code"])
    assert all(len(code) == 6 and code.isdigit() for code in codes)
    assert "041013" in codes
    assert int(targets["grd_code"].str.startswith("0").sum()) == 7227
    assert (targets["family"] + targets["severity"].astype(str) == targets["grd_code"]).all()


def test_demographics(raw):
    demo = data.parse_demographics(raw)
    assert demo["age"].dtype.kind == "i"
    assert set(demo["sex"].unique()) == {"Hombre", "Mujer"}
    assert int(demo["age"].min()) == 0


def test_cie10_coverage(raw, catalogs):
    codes = _unique_codes(raw, data.DIAG_COLUMNS)
    assert len(codes) == 3648

    # Cobertura del catálogo oficial (sin el fallback de capítulo 'U')
    nativos = {code for code in codes if code in catalogs["cie10"]} - set(
        data.CIE10_CHAPTER_FALLBACK
    )
    assert len(nativos) == 3646
    assert codes - nativos == {"U08.9", "U09.9"}

    # Con el fallback aplicado el catálogo cubre el 100 % de los códigos
    assert all(code in catalogs["cie10"] for code in codes)
    for code in data.CIE10_CHAPTER_FALLBACK:
        assert catalogs["cie10"][code]["chapter"] == "U"
        assert catalogs["cie10"][code]["description"] == ""


def test_cie9_coverage(raw, catalogs):
    codes = _unique_codes(raw, data.PROCED_COLUMNS)
    assert len(codes) == 903
    assert all(code in catalogs["cie9"] for code in codes)


def test_irgrd_coverage(targets, catalogs):
    codes = set(targets["grd_code"])
    assert len(codes) == 526
    assert len(catalogs["irgrd"]) == 1095
    assert codes <= set(catalogs["irgrd"])
    assert codes <= set(catalogs["weight_map"])
    assert len(catalogs["valid_pairs"]) == 526
    assert all(isinstance(weight, float) for weight in catalogs["weight_map"].values())


def test_hash_alterado_lanza_error(tmp_path):
    original = config.DATASET_CSV.read_bytes()
    alterado = original.replace(b"Hombre", b"Hombrf", 1)
    assert alterado != original
    destino = tmp_path / "dataset_elpino.csv"
    destino.write_bytes(alterado)

    with pytest.raises(ValueError, match="SHA-256"):
        data.load_raw(destino)


def test_columna_extra_rechazada(tmp_path, raw):
    extra = raw.copy()
    extra["Columna Inventada"] = "x"
    destino = tmp_path / "dataset_elpino.csv"
    extra.to_csv(destino, sep=";", index=False, encoding="utf-8")

    with pytest.raises(ValueError, match="columnas"):
        data.load_raw(destino)


def test_load_raw_no_modifica_dataset():
    antes = hashlib.sha256(config.DATASET_CSV.read_bytes()).hexdigest()
    data.load_raw()
    despues = hashlib.sha256(config.DATASET_CSV.read_bytes()).hexdigest()
    assert antes == despues
