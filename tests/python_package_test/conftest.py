from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="function")
def rng():
    return np.random.default_rng()


@pytest.fixture(scope="function")
def rng_fixed_seed():
    return np.random.default_rng(seed=42)


@pytest.fixture(scope="session")
def model_file_dir() -> Path:
    return (Path(__file__).absolute().parents[1] / "data" / "model-files").resolve()


@pytest.fixture(scope="session")
def model_filepath_binary_classification(model_file_dir: Path) -> Path:
    return model_file_dir / "binary-classification.txt"


@pytest.fixture(scope="session")
def model_text_binary_classification(model_filepath_binary_classification) -> str:
    with open(model_filepath_binary_classification) as f:
        return f.read()


@pytest.fixture(scope="session")
def model_filepath_multiclass_classification(model_file_dir: Path) -> Path:
    return model_file_dir / "multiclass-classification.txt"


@pytest.fixture(scope="session")
def model_text_multiclass_classification(model_filepath_multiclass_classification) -> str:
    with open(model_filepath_multiclass_classification) as f:
        return f.read()


@pytest.fixture(scope="session")
def model_filepath_regression(model_file_dir: Path) -> Path:
    return model_file_dir / "regression.txt"


@pytest.fixture(scope="session")
def model_text_regression(model_filepath_regression) -> str:
    with open(model_filepath_regression) as f:
        return f.read()
