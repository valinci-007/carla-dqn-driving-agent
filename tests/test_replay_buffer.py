import numpy as np
import pytest

from carla_dqn.replay_buffer import ReplayBuffer


def _frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_capacity_drops_oldest():
    buf = ReplayBuffer(capacity=3, seed=0)
    for i in range(5):
        buf.add(_frame(i), 0, 1.0, _frame(i + 1), False)
    assert len(buf) == 3


def test_sample_shapes_and_dtypes():
    buf = ReplayBuffer(capacity=10, seed=0)
    for i in range(6):
        buf.add(_frame(i), i % 3, float(i), _frame(i + 1), i == 5)
    states, actions, rewards, next_states, terminals = buf.sample(4)
    assert states.shape == (4, 4, 4, 3) and states.dtype == np.uint8
    assert next_states.shape == (4, 4, 4, 3)
    assert actions.shape == rewards.shape == terminals.shape == (4,)


def test_sample_more_than_available_raises():
    buf = ReplayBuffer(capacity=10)
    buf.add(_frame(0), 0, 0.0, _frame(1), False)
    with pytest.raises(ValueError):
        buf.sample(2)
