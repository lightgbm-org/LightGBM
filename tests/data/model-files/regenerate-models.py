from sklearn.datasets import make_blobs, make_regression

import lightgbm as lgb

SHARED_PARAMS = {
    # --- deterministic output --- #
    "deterministic": True,
    "force_row_wise": True,
    "max_depth": 3,
    "num_thread": 1,
    "seed": 708,
    # --- small output --- #
    "min_data_in_bin": 5,
    "min_data_in_leaf": 5,
    "num_leaves": 7,
}

# --- binary classification --- #
X, y = make_blobs(n_samples=1_000, n_features=5, centers=2, random_state=773)
bst = lgb.train(
    params={
        "objective": "binary",
        **SHARED_PARAMS,
    },
    train_set=lgb.Dataset(X, label=y),
    num_boost_round=3,
)
bst.save_model("binary-classification.txt")

# --- multiclass classification --- #
X, y = make_blobs(n_samples=1_000, n_features=5, centers=4, random_state=773)
bst = lgb.train(
    params={
        "num_class": 4,
        "objective": "multiclass",
        **SHARED_PARAMS,
    },
    train_set=lgb.Dataset(X, label=y),
    num_boost_round=3,
)
bst.save_model("multiclass-classification.txt")

# --- regression --- #
X, y = make_regression(n_samples=1_000, n_features=5, random_state=773)
bst = lgb.train(
    params={
        "objective": "regression",
        **SHARED_PARAMS,
    },
    train_set=lgb.Dataset(X, label=y),
    num_boost_round=3,
)
bst.save_model("regression.txt")

# --- regression (0-tree stub) --- #
X, y = make_regression(n_samples=100, n_features=3, random_state=773)
bst = lgb.train(
    params={
        "objective": "regression",
        "min_data_in_leaf": X.shape[0] + 1,
    },
    train_set=lgb.Dataset(X, label=y),
    num_boost_round=1,
)
bst.save_model("regression-stub.txt")
