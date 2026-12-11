"""Text Dataset metadata columns must not occupy model feature slots."""

import json

import numpy as np
import pytest

import lightgbm as lgb


@pytest.mark.parametrize("two_round", [False, True])
@pytest.mark.parametrize("column_mode", ["name", "index", "no_header"])
@pytest.mark.parametrize("layout", ["label_first", "metadata_first", "metadata_middle"])
@pytest.mark.parametrize("role", ["weight", "group", "both"])
def test_text_metadata_features(tmp_path, two_round, column_mode, layout, role):
    """Keep metadata separate while retaining equivalent predictions and persisted schemas."""
    rng = np.random.default_rng(6856)
    x = rng.normal(size=(120, 3))
    y = 2 * x[:, 0] - x[:, 2]
    w = np.linspace(0.25, 1.5, len(y))
    q = np.repeat(np.arange(12), 10)
    columns = {"label": y, "a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}
    if role in ("weight", "both"):
        columns["weight"] = w
    if role in ("group", "both"):
        columns["group"] = q
    metadata = [name for name in ("weight", "group") if name in columns]
    layouts = {
        "label_first": ["label", "a", "b", "c", *metadata],
        "metadata_first": [*metadata, "a", "label", "b", "c"],
        "metadata_middle": ["a", *metadata, "b", "c", "label"],
    }
    order = layouts[layout]
    raw_feature_order = [name for name in order if name != "label"]
    path = tmp_path / "train.csv"
    np.savetxt(
        path,
        np.column_stack([columns[name] for name in order]),
        delimiter=",",
        header=",".join(order) if column_mode != "no_header" else "",
        comments="",
    )
    params = {
        "header": column_mode != "no_header",
        "two_round": two_round,
        "min_data_in_leaf": 5,
        "label_column": "name:label" if column_mode == "name" else order.index("label"),
        "num_threads": 1,
        "verbosity": -1,
    }
    for name in metadata:
        params[name + "_column"] = f"name:{name}" if column_mode == "name" else raw_feature_order.index(name)
    train = lgb.Dataset(path, params=params).construct()
    assert train.num_feature() == x.shape[1]
    names = (
        ["a", "b", "c"]
        if column_mode != "no_header"
        else [f"Column_{raw_feature_order.index(name)}" for name in ("a", "b", "c")]
    )
    assert train.get_feature_name() == names
    if "weight" in metadata:
        np.testing.assert_allclose(train.get_weight(), w, rtol=1e-6)
    if "group" in metadata:
        np.testing.assert_array_equal(train.get_group(), np.full(12, 10))
    valid = train.create_valid(path, params=params).construct()
    assert valid.num_feature() == 3
    if "weight" in metadata:
        np.testing.assert_allclose(valid.get_weight(), w, rtol=1e-6)
    if "group" in metadata:
        np.testing.assert_array_equal(valid.get_group(), np.full(12, 10))
    model_params = {"objective": "regression", "num_threads": 1, "verbosity": -1, "min_data_in_leaf": 5}
    model = lgb.train(model_params, train, num_boost_round=5, valid_sets=[valid])
    reference = lgb.Dataset(x, label=y, weight=w if "weight" in metadata else None)
    expected = lgb.train(model_params, reference, num_boost_round=5)
    assert model.num_feature() == 3
    np.testing.assert_allclose(model.predict(x), expected.predict(x), rtol=1e-12, atol=1e-12)
    loaded_model = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(loaded_model.predict(x), model.predict(x))
    binary = tmp_path / "train.bin"
    train.save_binary(binary)
    restored = lgb.Dataset(binary, params={"verbosity": -1}).construct()
    assert restored.num_feature() == 3
    assert restored.get_feature_name() == names


@pytest.mark.parametrize("two_round", [False, True])
@pytest.mark.parametrize("linear_tree", [False, True])
def test_text_metadata_continued_training(tmp_path, two_round, linear_tree):
    """Preserve feature indices and initial scores when resuming text-backed training."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 3))
    x[:, 1] = rng.integers(0, 3, len(x))
    y = x[:, 0] - 2 * x[:, 2] + x[:, 1]
    w = np.linspace(0.2, 1.2, len(y))
    path = tmp_path / "train.csv"
    # Metadata before categorical and numeric columns exercises both index maps.
    np.savetxt(path, np.column_stack([y, w, x]), delimiter=",", header="y,w,a,b,c", comments="")
    forced = tmp_path / "bins.json"
    forced.write_text(json.dumps([{"feature": 1, "bin_upper_bound": [-0.5, 0.5]}]))
    data_params = {
        "header": True,
        "weight_column": "name:w",
        "categorical_feature": "name:b",
        "max_bin_by_feature": [31, 31, 31, 31],
        "forcedbins_filename": str(forced),
        "two_round": two_round,
        "linear_tree": linear_tree,
        "verbosity": -1,
        "num_threads": 1,
    }
    params = {"objective": "regression", "linear_tree": linear_tree, "verbosity": -1, "num_threads": 1}
    data = lgb.Dataset(path, params=data_params)
    first = lgb.train(params, data, num_boost_round=3, keep_training_booster=True)
    second = lgb.train(params, lgb.Dataset(path, params=data_params), num_boost_round=2, init_model=first)
    reference_params = {**data_params, "categorical_feature": [1], "max_bin_by_feature": [31, 31, 31]}
    reference_params.pop("header")
    reference_params.pop("weight_column")
    reference_params.pop("forcedbins_filename")
    array = lgb.Dataset(x, label=y, weight=w, categorical_feature=[1], params=reference_params, free_raw_data=False)
    # Same forced boundaries, now addressed in the metadata-free feature space.
    compact_forced = tmp_path / "compact_bins.json"
    compact_forced.write_text(json.dumps([{"feature": 0, "bin_upper_bound": [-0.5, 0.5]}]))
    array.params["forcedbins_filename"] = str(compact_forced)
    oracle_first = lgb.train(params, array, num_boost_round=3, keep_training_booster=True)
    oracle = lgb.train(params, array, num_boost_round=2, init_model=oracle_first)
    assert second.num_feature() == 3
    np.testing.assert_allclose(second.predict(x), oracle.predict(x), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("two_round", [False, True])
def test_text_metadata_preserves_ignored_feature_slots(tmp_path, two_round):
    """Keep ordinary ignored columns in the schema while removing metadata columns."""
    rng = np.random.default_rng(19)
    x = rng.normal(size=(120, 3))
    y = x[:, 0] + x[:, 2]
    w = np.linspace(0.3, 1.3, len(y))
    path = tmp_path / "ignored.csv"
    np.savetxt(path, np.column_stack([y, w, x]), delimiter=",", header="y,w,a,b,c", comments="")
    data = lgb.Dataset(
        path,
        params={
            "header": True,
            "weight_column": "name:w",
            "ignore_column": "name:b",
            "two_round": two_round,
            "verbosity": -1,
            "num_threads": 1,
        },
    ).construct()
    assert data.num_feature() == 3
    assert data.get_feature_name() == ["a", "b", "c"]
    params = {"objective": "regression", "verbosity": -1, "num_threads": 1}
    model = lgb.train(params, data, num_boost_round=5)
    reference = lgb.train(params, lgb.Dataset(x, label=y, weight=w, params={"ignore_column": 1}), num_boost_round=5)
    np.testing.assert_allclose(model.predict(x), reference.predict(x), rtol=1e-12, atol=1e-12)


def test_text_without_metadata_control(tmp_path):
    """Retain the existing schema for files without metadata columns."""
    x = np.arange(90, dtype=float).reshape(30, 3)
    path = tmp_path / "plain.csv"
    np.savetxt(path, np.column_stack([x[:, 0], x]), delimiter=",", header="y,a,b,c", comments="")
    data = lgb.Dataset(path, params={"header": True, "verbosity": -1, "num_threads": 1}).construct()
    assert data.num_feature() == 3
    assert data.get_feature_name() == ["a", "b", "c"]
