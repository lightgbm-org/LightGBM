"""Text Dataset metadata columns must not occupy model feature slots."""

import json
import subprocess
from pathlib import Path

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
    np.testing.assert_allclose(
        model.predict(path, data_has_header=params["header"]), model.predict(x), rtol=1e-12, atol=1e-12
    )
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


@pytest.mark.parametrize("two_round", [False, True])
@pytest.mark.parametrize("delimiter", [",", "\t"])
@pytest.mark.parametrize("role", ["weight", "group", "both"])
@pytest.mark.parametrize("layout", ["first", "middle", "last"])
def test_headerless_metadata_prediction_and_continuation(tmp_path, two_round, delimiter, role, layout):
    """Reuse the training layout for prediction, including after model and binary reloads."""
    rng = np.random.default_rng(106856)
    x = rng.normal(size=(120, 3))
    y = x[:, 0] - x[:, 2]
    columns = {"y": y, "a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}
    metadata = []
    if role in ("weight", "both"):
        columns["weight"] = np.linspace(0.2, 1.2, len(y))
        metadata.append("weight")
    if role in ("group", "both"):
        columns["group"] = np.repeat(np.arange(12), 10)
        metadata.append("group")
    orders = {
        "first": ["y", *metadata, "a", "b", "c"],
        "middle": ["a", *metadata, "y", "b", "c"],
        "last": ["a", "b", "c", *metadata, "y"],
    }
    order = orders[layout]
    feature_order = [name for name in order if name != "y"]
    path = tmp_path / "train.txt"
    np.savetxt(path, np.column_stack([columns[name] for name in order]), delimiter=delimiter)
    params = {
        "objective": "regression",
        "label_column": order.index("y"),
        "two_round": two_round,
        "verbosity": -1,
        "num_threads": 1,
    }
    params.update({name + "_column": feature_order.index(name) for name in metadata})
    dataset = lgb.Dataset(path)
    model = lgb.train(params, dataset, num_boost_round=3)
    expected = model.predict(x)
    np.testing.assert_allclose(model.predict(path), expected, rtol=1e-12, atol=1e-12)
    features_only = tmp_path / "features.txt"
    np.savetxt(features_only, x, delimiter=delimiter)
    np.testing.assert_allclose(model.predict(features_only), expected, rtol=1e-12, atol=1e-12)
    reloaded = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(reloaded.predict(path), expected, rtol=1e-12, atol=1e-12)
    for prediction_mode in ("raw_score", "pred_leaf", "pred_contrib"):
        np.testing.assert_allclose(
            reloaded.predict(path, **{prediction_mode: True}),
            reloaded.predict(x, **{prediction_mode: True}),
            rtol=1e-12,
            atol=1e-12,
        )
    resumed = lgb.train(params, lgb.Dataset(path), num_boost_round=2, init_model=reloaded)
    array_params = {"objective": "regression", "verbosity": -1, "num_threads": 1}
    array = lgb.Dataset(x, label=y, weight=columns.get("weight"), free_raw_data=False)
    first = lgb.train(array_params, array, num_boost_round=3)
    oracle = lgb.train(array_params, array, num_boost_round=2, init_model=first)
    np.testing.assert_allclose(resumed.predict(x), oracle.predict(x), rtol=1e-12, atol=1e-12)
    binary = tmp_path / "train.bin"
    dataset.save_binary(binary)
    binary_model = lgb.train(array_params, lgb.Dataset(binary), num_boost_round=3)
    np.testing.assert_allclose(binary_model.predict(path), expected, rtol=1e-12, atol=1e-12)
    assert model.dump_model()["weight_index"] == params.get("weight_column", -1)
    assert model.dump_model()["group_index"] == params.get("group_column", -1)
    invalid = tmp_path / "invalid.txt"
    np.savetxt(invalid, np.column_stack([y, x, x, x]), delimiter=delimiter)
    with pytest.raises(lgb.basic.LightGBMError, match="number of features"):
        model.predict(invalid)


def test_metadata_binary_per_feature_parameters(tmp_path):
    """Require compacted per-feature parameters when reloading a compacted binary schema."""
    rng = np.random.default_rng(15)
    x = rng.normal(size=(120, 3))
    path = tmp_path / "data.csv"
    np.savetxt(path, np.column_stack([x[:, 0], np.ones(len(x)), x]), delimiter=",")
    params = {"weight_column": 0, "max_bin_by_feature": [31] * 4, "verbosity": -1, "num_threads": 1}
    data = lgb.Dataset(path, params=params).construct()
    binary = tmp_path / "data.bin"
    data.save_binary(binary)
    compact = lgb.Dataset(binary, params={**params, "max_bin_by_feature": [31] * 3}).construct()
    assert compact.num_feature() == 3
    with pytest.raises(lgb.basic.LightGBMError, match="max_bin_by_feature"):
        lgb.Dataset(binary, params=params).construct()


def test_legacy_model_without_metadata_mapping(tmp_path):
    """Keep prediction behavior for wide models with no new optional mapping keys."""
    rng = np.random.default_rng(26)
    x = rng.normal(size=(120, 3))
    y = x[:, 0] - x[:, 2]
    wide = np.column_stack([np.ones(len(x)), x])
    model = lgb.train(
        {"objective": "regression", "ignore_column": 0, "num_threads": 1, "verbosity": -1},
        lgb.Dataset(wide, label=y),
        num_boost_round=3,
    )
    legacy_text = "\n".join(
        line for line in model.model_to_string().splitlines() if not line.startswith(("weight_index=", "group_index="))
    )
    legacy = lgb.Booster(model_str=legacy_text)
    path = tmp_path / "legacy.csv"
    np.savetxt(path, np.column_stack([y, wide]), delimiter=",")
    np.testing.assert_allclose(legacy.predict(path), model.predict(wide), rtol=1e-12, atol=1e-12)
    # Retaining wide trees while changing their input layout would silently shift splits.
    with pytest.raises(lgb.basic.LightGBMError, match="feature"):
        lgb.train(
            {"objective": "regression", "weight_column": 0, "num_threads": 1, "verbosity": -1},
            lgb.Dataset(path),
            num_boost_round=2,
            init_model=legacy,
        )


@pytest.mark.parametrize("two_round", [False, True])
def test_cli_metadata_continued_training(tmp_path, two_round):
    """Exercise native initial-score remapping and CLI file prediction end to end."""
    executable = Path(__file__).resolve().parents[2] / "lightgbm"
    if not executable.is_file():
        pytest.skip("Native CLI executable has not been built")
    rng = np.random.default_rng(31)
    x = rng.normal(size=(120, 3))
    y = x[:, 0] - 2 * x[:, 2]
    weights = np.linspace(0.2, 1.2, len(y))
    path = tmp_path / "cli.csv"
    np.savetxt(path, np.column_stack([y, weights, x]), delimiter=",")
    first_path = tmp_path / "first.txt"
    second_path = tmp_path / "second.txt"
    common = [
        str(executable),
        "task=train",
        f"data={path}",
        "objective=regression",
        "weight_column=0",
        "num_threads=1",
        "verbosity=-1",
        f"two_round={str(two_round).lower()}",
    ]
    subprocess.run([*common, "num_iterations=3", f"output_model={first_path}"], check=True, capture_output=True)
    subprocess.run(
        [*common, "num_iterations=2", f"input_model={first_path}", f"output_model={second_path}"],
        check=True,
        capture_output=True,
    )
    first = lgb.Booster(model_file=first_path)
    resumed = lgb.train(
        {"objective": "regression", "num_threads": 1, "verbosity": -1},
        lgb.Dataset(x, label=y, weight=weights),
        num_boost_round=2,
        init_model=first,
    )
    actual = lgb.Booster(model_file=second_path)
    np.testing.assert_allclose(actual.predict(x), resumed.predict(x), rtol=1e-12, atol=1e-12)
    result = tmp_path / "predictions.txt"
    subprocess.run(
        [
            str(executable),
            "task=predict",
            f"data={path}",
            f"input_model={second_path}",
            f"output_result={result}",
            "num_threads=1",
            "verbosity=-1",
        ],
        check=True,
        capture_output=True,
    )
    np.testing.assert_allclose(np.loadtxt(result), actual.predict(x), rtol=1e-12, atol=1e-12)
