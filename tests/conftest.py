import pytest

_DEVICE_PARAMS = {
    "cpu": {
        "device_type": "cpu",
    },
    "gpu": {
        "device_type": "gpu",
    },
    # gpu_use_dp=False is the default for efficiency. Use True for exact results in tests.
    "cuda": {
        "device_type": "cuda",
        "gpu_use_dp": True,
    },
}


def pytest_addoption(parser):
    """Add custom options to 'pytest' invocation."""

    parser.addoption(
        "--lgb-device",
        action="store",
        default="cpu",
        choices=sorted(_DEVICE_PARAMS),
        help="Device LightGBM should use in tests that request the 'device_params' fixture.",
    )


@pytest.fixture(scope="session")
def lgb_device(request: pytest.FixtureRequest) -> str:
    return request.config.getoption("--lgb-device")


@pytest.fixture(scope="function", autouse=True)
def device_params(lgb_device: str) -> dict:
    """Parameters that differ by 'device'.

    Returns a copy every time so tests are can safely mutate it.
    """
    return dict(_DEVICE_PARAMS[lgb_device])

@pytest.fixture(scope="function", autouse=True)
def deterministic_params() -> dict:
    """
    Parameters to force deterministic behavior of Dataset loading, model training, etc.
    """
    return {
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "seed": 708,
    }
