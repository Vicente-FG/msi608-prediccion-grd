"""Pruebas de ``grd.features``: guarda de fuga, vocabularios, bloques y persistencia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from grd import data, features


@pytest.fixture(scope="module")
def raw():
    return data.load_raw()


@pytest.fixture(scope="module")
def catalogs():
    return data.load_catalogs()


@pytest.fixture(scope="module")
def inputs(raw):
    return features.drop_target(raw)


@pytest.fixture(scope="module")
def fitted(inputs, catalogs):
    return features.FeatureSpec(catalogs=catalogs).fit(inputs)


def _cols(spec, prefix):
    return np.array([i for i, name in enumerate(spec.feature_names) if name.startswith(prefix)])


def _row(spec, matrix, prefix):
    return np.asarray(matrix[:, _cols(spec, prefix)].sum(axis=1)).ravel()


# --------------------------------------------------------------------------- #
# Guarda de fuga
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("column", sorted(features.FORBIDDEN_COLUMNS))
def test_leakage_guard_fit_and_transform(inputs, fitted, column):
    frame = inputs.iloc[:50].copy()
    frame[column] = "x"
    with pytest.raises(ValueError, match="fuga"):
        features.FeatureSpec().fit(frame)
    with pytest.raises(ValueError, match="fuga"):
        fitted.transform(frame)


def test_targets_frame_rejected(raw):
    with pytest.raises(ValueError, match="fuga"):
        features.FeatureSpec().fit(data.add_targets(raw).iloc[:50])


def test_input_allowlist(inputs, fitted):
    missing = inputs.iloc[:10].drop(columns=[data.AGE_COLUMN])
    with pytest.raises(ValueError, match="faltan"):
        fitted.transform(missing)
    extra = inputs.iloc[:10].copy()
    extra["Peso v31"] = 1.0
    with pytest.raises(ValueError, match="allowlist"):
        fitted.transform(extra)


def test_transform_before_fit(inputs):
    with pytest.raises(RuntimeError, match="fit"):
        features.FeatureSpec().transform(inputs.iloc[:5])


# --------------------------------------------------------------------------- #
# Forma, nombres y vocabularios
# --------------------------------------------------------------------------- #
def test_feature_count_and_names(fitted):
    names = fitted.feature_names
    assert 6600 <= len(names) <= 6800
    assert len(names) == len(set(names))
    assert names[0] == "num__age"
    assert sum(n.startswith("num__") for n in names) == 8
    assert sum(n.startswith("diag__") for n in names) == 3648
    assert sum(n.startswith("proced__") for n in names) == 903
    assert sum(n.startswith("diag01__") for n in names) == 1491
    assert sum(n.startswith("proced01__") for n in names) == 528
    assert sum(n.startswith("cie10_chapter__") for n in names) == 24
    assert sum(n.startswith("cie9_chapter__") for n in names) == 18
    assert sum(n.startswith("cie9_category__") for n in names) == 100


def test_leading_zero_codes_preserved(fitted, inputs):
    names = fitted.feature_names
    assert "proced__00.13" in names
    hits = inputs[data.PROCED_COLUMNS].apply(lambda s: s.map(data.split_code) == "00.13").any(axis=1)
    if not hits.any():  # pragma: no cover - el código existe en el catálogo de datos
        pytest.skip("ninguna fila contiene el código 00.13")
    row = inputs.loc[hits].iloc[[0]]
    matrix = fitted.transform(row)
    assert matrix[0, names.index("proced__00.13")] == 1.0


def test_transform_shape_type_and_finiteness(fitted, inputs):
    matrix = fitted.transform(inputs.iloc[:500])
    assert sparse.isspmatrix_csr(matrix)
    assert matrix.shape == (500, fitted.n_features_out_)
    assert matrix.dtype == np.float32
    assert not np.isnan(matrix.data).any()


# --------------------------------------------------------------------------- #
# Bloques
# --------------------------------------------------------------------------- #
def test_numeric_block(fitted, inputs, raw):
    frame = inputs.iloc[:200]
    matrix = fitted.transform(frame)
    names = fitted.feature_names
    demo = data.parse_demographics(raw.iloc[:200])
    n_diag = frame[data.DIAG_COLUMNS].apply(lambda s: s.map(data.split_code) != "").sum(axis=1)
    n_proced = frame[data.PROCED_COLUMNS].apply(lambda s: s.map(data.split_code) != "").sum(axis=1)

    assert np.array_equal(matrix[:, names.index("num__age")].toarray().ravel(), demo["age"].to_numpy())
    assert np.array_equal(matrix[:, names.index("num__sex_hombre")].toarray().ravel(), (demo["sex"] == "Hombre").to_numpy())
    assert np.array_equal(matrix[:, names.index("num__n_diag")].toarray().ravel(), n_diag.to_numpy())
    assert np.array_equal(matrix[:, names.index("num__n_proced")].toarray().ravel(), n_proced.to_numpy())
    assert np.array_equal(matrix[:, names.index("num__age_zero")].toarray().ravel(), (demo["age"] == 0).to_numpy())
    assert np.array_equal(matrix[:, names.index("num__age_gt100")].toarray().ravel(), (demo["age"] > 100).to_numpy())
    assert np.array_equal(matrix[:, names.index("num__diag_trunc")].toarray().ravel(), (n_diag == 35).to_numpy())
    assert np.array_equal(matrix[:, names.index("num__proc_trunc")].toarray().ravel(), (n_proced == 30).to_numpy())


def test_multi_hot_is_binary_and_counts_codes(fitted, inputs):
    frame = inputs.iloc[:300]
    matrix = fitted.transform(frame)
    distinct_diag = frame[data.DIAG_COLUMNS].apply(lambda s: s.map(data.split_code)).apply(
        lambda row: len({c for c in row if c}), axis=1
    ).to_numpy()
    distinct_proced = frame[data.PROCED_COLUMNS].apply(lambda s: s.map(data.split_code)).apply(
        lambda row: len({c for c in row if c}), axis=1
    ).to_numpy()

    # Multi-hot: una celda por código distinto presente en la fila (0/1).
    for prefix, expected in (("diag__", distinct_diag), ("proced__", distinct_proced)):
        block = matrix[:, _cols(fitted, prefix)]
        assert set(np.unique(block.data)) <= {1.0}
        assert np.array_equal(np.asarray(block.sum(axis=1)).ravel(), expected)

    for prefix in ("diag01__", "proced01__"):
        block = matrix[:, _cols(fitted, prefix)]
        assert set(np.unique(block.data)) <= {1.0}
        assert np.asarray(block.sum(axis=1)).max() <= 1.0


def test_chapter_counts_match_catalog(fitted, inputs, catalogs):
    frame = inputs.iloc[:300]
    matrix = fitted.transform(frame)
    n_diag = frame[data.DIAG_COLUMNS].apply(lambda s: s.map(data.split_code) != "").sum(axis=1).to_numpy()
    n_proced = frame[data.PROCED_COLUMNS].apply(lambda s: s.map(data.split_code) != "").sum(axis=1).to_numpy()

    # Todo código del dataset tiene capítulo en el catálogo (fallback U08.9/U09.9 incluido).
    assert np.array_equal(_row(fitted, matrix, "cie10_chapter__"), n_diag)
    assert np.array_equal(_row(fitted, matrix, "cie9_chapter__"), n_proced)

    # Conteo manual de una fila: el capítulo de su diagnóstico principal.
    row = frame.iloc[[0]]
    code = data.split_code(row[data.DIAG_COLUMNS[0]].iat[0])
    chapter = catalogs["cie10"][code]["chapter"]
    expected = sum(
        1
        for value in row[data.DIAG_COLUMNS].iloc[0]
        if data.split_code(value) and catalogs["cie10"][data.split_code(value)]["chapter"] == chapter
    )
    matrix_row = fitted.transform(row)
    assert matrix_row[0, fitted.feature_names.index(f"cie10_chapter__{chapter}")] == expected


def test_unseen_codes_are_ignored(inputs, catalogs):
    train = inputs.iloc[:200]
    spec = features.FeatureSpec(catalogs=catalogs).fit(train)
    row = inputs.iloc[[0]].copy()
    original = spec.transform(row)
    row[data.DIAG_COLUMNS[0]] = "ZZZ.999 - Diagnóstico inventado"
    transformed = spec.transform(row)

    assert transformed.shape == original.shape
    assert "diag__ZZZ.999" not in spec.feature_names
    assert "diag01__ZZZ.999" not in spec.feature_names
    assert _row(spec, transformed, "diag__")[0] == _row(spec, original, "diag__")[0] - 1


def test_blocks_subset(inputs, catalogs):
    numeric = features.FeatureSpec(blocks=("numeric",), catalogs=catalogs).fit(inputs)
    assert numeric.n_features_out_ == 8
    assert numeric.transform(inputs.iloc[:5]).shape == (5, 8)

    demo_diag = features.FeatureSpec(blocks=("numeric", "diag", "proced"), catalogs=catalogs).fit(inputs)
    assert demo_diag.n_features_out_ == 8 + 3648 + 903

    with pytest.raises(ValueError, match="bloques desconocidos"):
        features.FeatureSpec(blocks=("inventado",))


def test_invalid_values_rejected(fitted, inputs):
    bad_sex = inputs.iloc[:3].copy()
    bad_sex[data.SEX_COLUMN] = "Otro"
    with pytest.raises(ValueError, match="sexo"):
        fitted.transform(bad_sex)
    bad_age = inputs.iloc[:3].copy()
    bad_age[data.AGE_COLUMN] = "abc"
    with pytest.raises(ValueError, match="edad"):
        fitted.transform(bad_age)


# --------------------------------------------------------------------------- #
# Persistencia
# --------------------------------------------------------------------------- #
def test_save_load_roundtrip(fitted, inputs, tmp_path):
    path = fitted.save(tmp_path / "spec.joblib")
    loaded = features.FeatureSpec.load(path)
    frame = inputs.iloc[:250]
    before = fitted.transform(frame)
    after = loaded.transform(frame)

    assert loaded.feature_names == fitted.feature_names
    assert loaded.blocks == fitted.blocks
    assert (before != after).nnz == 0
    assert np.array_equal(before.indptr, after.indptr)


def test_load_rejects_other_objects(tmp_path):
    import joblib

    path = tmp_path / "otro.joblib"
    joblib.dump({"no": "es un spec"}, path)
    with pytest.raises(TypeError):
        features.FeatureSpec.load(path)
