from pathlib import Path

import numpy as np
import pytest

from app.inference import InferenceInterface


FIXTURES = Path(__file__).parent / "fixtures"


def make_agent() -> InferenceInterface:
    return InferenceInterface(
        str(FIXTURES / "dut_spec.md"),
        str(FIXTURES / "covergroup.svh"),
    )


def test_predict_returns_official_shape_and_dtype():
    action = make_agent().predict(
        np.zeros(4, dtype=np.float32),
        step=0,
        max_steps=100,
    )

    assert isinstance(action, np.ndarray)
    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.all(action == 0.0)


def test_predict_accepts_binary_coverage_state():
    agent = make_agent()
    state = np.array([1, 0, 1, 0], dtype=np.float32)
    action = agent.predict(state, step=3, max_steps=10)
    assert action.shape == (3,)


@pytest.mark.parametrize(
    "state",
    [np.zeros((2, 2), dtype=np.float32), np.array([0.0, 0.5], dtype=np.float32)],
)
def test_predict_rejects_invalid_coverage_state(state):
    with pytest.raises(ValueError):
        make_agent().predict(state, step=0, max_steps=10)


def test_predict_rejects_invalid_step():
    with pytest.raises(ValueError):
        make_agent().predict(np.zeros(4, dtype=np.float32), step=10, max_steps=10)
