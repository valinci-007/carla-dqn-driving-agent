import numpy as np
import pytest

from carla_dqn.observation import FrameStack


def _frame(value: int) -> np.ndarray:
    return np.full((2, 3, 1), value, dtype=np.uint8)


def test_reset_fills_stack_with_the_first_frame():
    stack = FrameStack(4)
    obs = stack.reset(_frame(7))
    assert obs.shape == (2, 3, 4)
    assert (obs == 7).all()


def test_push_drops_the_oldest_frame_and_keeps_order():
    stack = FrameStack(3)
    stack.reset(_frame(0))
    stack.push(_frame(1))
    obs = stack.push(_frame(2))
    assert [int(obs[0, 0, i]) for i in range(3)] == [0, 1, 2]
    obs = stack.push(_frame(3))
    assert [int(obs[0, 0, i]) for i in range(3)] == [1, 2, 3]


def test_push_before_reset_is_an_error():
    with pytest.raises(RuntimeError):
        FrameStack(2).push(_frame(1))
