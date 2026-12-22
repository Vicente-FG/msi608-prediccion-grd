"""Pruebas de los candidatos neuronales del proyecto MSI608 (M2 y M3).

Cubren el humo de entrenamiento (~300 filas, 2 épocas), la validez de los pares
(familia, severidad) predichos, el determinismo en CPU con la misma semilla,
las formas de las salidas, el rechazo de columnas prohibidas y la ejecución en
CPU cuando no hay CUDA (CI de GitHub en ``ubuntu-latest``).
"""

from __future__ import annotations

import numpy as np
import pytest

from grd import features, models, nn, train


@pytest.fixture(scope="module")
def dataset():
    return train.load_dataset()


@pytest.fixture(scope="module")
def small(dataset):
    """Subconjunto de ~300 filas con las tres familias más frecuentes."""
    families, counts = np.unique(dataset.family, return_counts=True)
    top = families[np.argsort(-counts)[:3]]
    idx = np.flatnonzero(np.isin(dataset.family, top))
    rng = np.random.RandomState(42)
    if len(idx) > 300:
        idx = np.sort(rng.choice(idx, size=300, replace=False))
    subset = train.subset_dataset(dataset, idx)
    assert len(subset) == len(idx)
    assert len(set(subset.family)) >= 3
    return subset


def _candidate(kind: str, params: dict, name: str) -> train.Candidate:
    return train.Candidate(name, kind, kind, f"smoke {name}", params=params)


def _mlp_params(**overrides) -> dict:
    params = {**train.MLP_PARAMS, "max_epochs": 2, "batch_size": 64, "device": "cpu"}
    params.update(overrides)
    return params


def _lstm_params(**overrides) -> dict:
    params = {**train.LSTM_PARAMS, "max_epochs": 2, "batch_size": 64, "device": "cpu"}
    params.update(overrides)
    return params


# --------------------------------------------------------------------------- #
# Registro en el protocolo
# --------------------------------------------------------------------------- #
def test_candidates_are_registered_in_the_protocol():
    candidates = train.default_candidates()
    assert set(candidates) == {"B0", "B1", "B2", "C1", "M1", "M2", "M3"}
    assert candidates["M2"].kind == "nn_mlp"
    assert candidates["M3"].kind == "nn_lstm"
    # M2 y M3 son jerárquicos (familia + severidad): no se/train como planos.
    assert train.HIERARCHICAL_KINDS == ("hierarchical", "nn_mlp", "nn_lstm")
    assert candidates["M2"].params["class_weight_sqrt"] is False
    assert candidates["M3"].params["class_weight_sqrt"] is False


def test_neural_kinds_are_kinds_and_not_candidate_names():
    """``NN_KINDS`` enumera tipos de candidato, no nombres: evita comparaciones ambiguas."""
    candidates = train.default_candidates()
    neural = [c for c in candidates.values() if c.kind in train.NN_KINDS]
    assert sorted(c.name for c in neural) == ["M2", "M3"]
    assert not (set(train.NN_KINDS) & set(candidates))


# --------------------------------------------------------------------------- #
# Humo de entrenamiento y predicción
# --------------------------------------------------------------------------- #
def test_mlp_smoke_train_and_predict(small):
    candidate = _candidate("nn_mlp", _mlp_params(), "M2")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    assert outcome.n_features > 0
    assert outcome.model.best_iterations_["family"] == 2
    assert outcome.model.best_iterations_["severity"] == 2

    block, pred = train.evaluate_model(outcome, small, np.arange(len(small)))
    assert block["n"] == len(small)
    assert 0.0 <= block["combined"]["exact_accuracy"] <= 1.0
    assert block["weight_mae"] is not None
    _assert_valid_pairs(small, pred)


def test_lstm_smoke_train_and_predict(small):
    candidate = _candidate("nn_lstm", _lstm_params(device="auto"), "M3")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    assert outcome.model.best_iterations_["family"] == 2
    # El tokenizador se ajusta solo con las filas de entrenamiento.
    assert outcome.input_spec.vocab_size_ > 1
    assert outcome.input_spec.seq_len_ == 65

    block, pred = train.evaluate_model(outcome, small, np.arange(len(small)))
    assert block["n"] == len(small)
    assert 0.0 <= block["combined"]["exact_accuracy"] <= 1.0
    _assert_valid_pairs(small, pred)


def _assert_valid_pairs(small, pred) -> None:
    """Todo GRD predicho debe ser un par (familia, severidad) observado."""
    pairs = {(str(f), int(s)) for f, s in small.valid_pairs}
    for code, family, severity in zip(pred["grd_pred"], pred["family_pred"], pred["severity_pred"]):
        assert len(code) == 6 and code.isdigit()
        assert code[:5] == family and code[5] == str(severity)
        assert (family, int(severity)) in pairs


def test_output_shapes(small):
    candidate = _candidate("nn_mlp", _mlp_params(), "M2")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    rows = np.arange(12)
    X = outcome.input_spec.transform(small.inputs.iloc[rows])
    pred = outcome.model.predict_all(X, family_true_idx=small.family_idx[rows])

    n = len(rows)
    assert pred["grd_pred"].shape == (n,)
    assert pred["family_pred"].shape == (n,)
    assert pred["severity_pred"].shape == (n,)
    assert pred["family_prob"].shape == (n,)
    assert pred["severity_prob"].shape == (n,)
    assert pred["grd_prob"].shape == (n,)
    assert pred["family_top3"].shape == (n, 3)
    assert pred["family_top5"].shape == (n, min(5, len(small.families)))
    assert pred["grd_top3"].shape == (n, 3)
    assert pred["sev_oracle"] is not None and pred["sev_oracle"].shape == (n,)
    assert (pred["family_prob"] >= 0).all() and (pred["family_prob"] <= 1).all()
    assert (pred["severity_prob"] >= 0).all() and (pred["severity_prob"] <= 1).all()


# --------------------------------------------------------------------------- #
# Determinismo
# --------------------------------------------------------------------------- #
def test_determinism_on_cpu_with_the_same_seed(small):
    def run() -> tuple[float, list[str]]:
        candidate = _candidate("nn_mlp", _mlp_params(seed=42), "M2")
        outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
        block, pred = train.evaluate_model(outcome, small, np.arange(len(small)))
        return float(block["combined"]["exact_accuracy"]), [str(c) for c in pred["grd_pred"]]

    first = run()
    second = run()
    assert first == second


def test_set_seed_is_reproducible():
    nn.set_seed(42)
    a = nn.torch.rand(5).tolist()
    nn.set_seed(42)
    b = nn.torch.rand(5).tolist()
    assert a == b


def _tiny_mlp(small, seed: int = 42):
    """M2 mínimo (pocas features) para comparar inicializaciones."""
    return nn.make_hierarchical_mlp(
        list(small.families),
        list(small.valid_pairs),
        n_features=24,
        hidden_sizes=(8, 4),
        severity_hidden=3,
        seed=seed,
        device="cpu",
    )


def _tiny_lstm(small, seed: int = 42):
    """M3 mínimo para comparar inicializaciones."""
    return nn.make_course_lstm(
        list(small.families),
        list(small.valid_pairs),
        vocab_size=17,
        seq_len=65,
        seed=seed,
        device="cpu",
    )


def _assert_same_state_dict(first, second) -> None:
    state_first = first.state_dict()
    state_second = second.state_dict()
    assert set(state_first) == set(state_second)
    for key in state_first:
        assert nn.torch.equal(state_first[key], state_second[key]), key


def test_initial_weights_depend_only_on_the_model_seed(small):
    """Los pesos iniciales no dependen del estado de la RNG global.

    La inicialización de ``nn.Linear`` consume la RNG global de torch: si la
    semilla se fija **después** de construir el modelo, dos procesos con la
    misma semilla arrancan con pesos distintos. Este test perturba la RNG
    global entre dos construcciones y exige el mismo ``state_dict`` inicial.
    """
    first = _tiny_mlp(small)
    nn.torch.manual_seed(1234)  # perturbación deliberada de la RNG global
    second = _tiny_mlp(small)
    _assert_same_state_dict(first, second)


def test_initial_weights_depend_only_on_the_model_seed_for_lstm(small):
    """Lo mismo para M3 (LSTM): la inicialización es reproducible."""
    first = _tiny_lstm(small)
    nn.torch.manual_seed(4321)
    second = _tiny_lstm(small)
    _assert_same_state_dict(first, second)


def test_trained_weights_are_reproducible_with_the_same_seed(small):
    """Dos entrenamientos con la misma semilla dan los mismos pesos.

    No basta con comparar predicciones: se comparan los pesos finales, que
    revelan cualquier divergencia en la inicialización.
    """
    candidate = _candidate("nn_mlp", _mlp_params(seed=42), "M2")
    first = train.fit_candidate(candidate, small, np.arange(len(small)))
    nn.torch.manual_seed(999)
    second = train.fit_candidate(candidate, small, np.arange(len(small)))
    _assert_same_state_dict(first.model, second.model)


def test_building_a_neural_model_does_not_perturb_the_global_rng(small):
    """Construir un modelo neuronal no debe alterar la RNG global de torch.

    La siembra de la inicialización va acotada al constructor: el resto del
    proceso (candidatos de árboles, que usan ``random_state`` propio) sigue
    viendo el mismo estado de la RNG que antes.
    """
    nn.torch.manual_seed(7)
    before = nn.torch.rand(4).tolist()
    nn.torch.manual_seed(7)
    _tiny_mlp(small)
    after = nn.torch.rand(4).tolist()
    assert before == after


# --------------------------------------------------------------------------- #
# Dispositivo
# --------------------------------------------------------------------------- #
def test_runs_on_cpu_when_cuda_is_unavailable(monkeypatch, small):
    monkeypatch.setattr(nn.torch.cuda, "is_available", lambda: False)
    assert nn.resolve_device("auto").type == "cpu"
    assert nn.resolve_device("cpu").type == "cpu"
    with pytest.raises(RuntimeError, match="cuda"):
        nn.resolve_device("cuda")
    with pytest.raises(ValueError):
        nn.resolve_device("gpu")

    candidate = _candidate("nn_lstm", _lstm_params(device="auto"), "M3")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    assert outcome.model.device_.type == "cpu"


def test_device_flag_is_explicit():
    assert nn.resolve_device("cpu").type == "cpu"
    if nn.torch.cuda.is_available():
        assert nn.resolve_device("auto").type == "cuda"
        assert nn.resolve_device("cuda").type == "cuda"


# --------------------------------------------------------------------------- #
# Fuga de objetivo
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("column", ["GRD", "grd_code", "grd_desc", "family", "severity"])
def test_forbidden_columns_are_rejected(small, column):
    frame = small.inputs.copy()
    frame[column] = "123456"
    with pytest.raises(ValueError, match="fuga de objetivo"):
        features.FeatureSpec.validate_frame(frame)
    with pytest.raises(ValueError):
        nn.CodeTokenizer().fit(frame)


def test_tokenizer_vocabulary_is_fitted_only_on_train(small):
    tokenizer = nn.CodeTokenizer().fit(small.inputs.iloc[:100])
    tokens = tokenizer.transform(small.inputs.iloc[100:])
    assert tokens.shape == (len(small) - 100, 65)
    assert tokens.min() >= 0
    assert tokens.max() < tokenizer.vocab_size_
    # Los códigos que no aparecen en el ajuste se mapean al token 0 (PAD/UNK).
    unseen = np.setdiff1d(np.unique(tokens), np.array([0]))
    assert unseen.max() < tokenizer.vocab_size_


# --------------------------------------------------------------------------- #
# Persistencia y compatibilidad de interfaz
# --------------------------------------------------------------------------- #
def test_bundle_round_trip(small, tmp_path):
    candidate = _candidate("nn_mlp", _mlp_params(), "M2")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    path = models.save_bundle(tmp_path / "bundle.joblib", outcome.model, outcome.input_spec, {"smoke": True})
    payload = models.load_bundle(path)
    assert payload["families"] == outcome.model.families
    assert payload["severities"] == [1, 2, 3]
    rows = np.arange(8)
    X = payload["spec"].transform(small.inputs.iloc[rows])
    pred = payload["model"].predict_all(X, family_true_idx=small.family_idx[rows])
    assert len(pred["grd_pred"]) == len(rows)


def test_feature_importance_adapter(small):
    """El adaptador expone la interfaz de LightGBM para la tabla de importancia."""
    candidate = _candidate("nn_mlp", _mlp_params(), "M2")
    outcome = train.fit_candidate(candidate, small, np.arange(len(small)))
    gain = outcome.model.family_estimator.booster_.feature_importance(importance_type="gain")
    split = outcome.model.family_estimator.booster_.feature_importance(importance_type="split")
    assert gain.shape == (outcome.model.n_features,)
    assert split.shape == (outcome.model.n_features,)
    assert (gain >= 0).all()
