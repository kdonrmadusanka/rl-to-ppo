import numpy as np
import pytest

from rl.envs import CartPole, CliffWalking, FrozenLake, RocketLander1D


@pytest.mark.parametrize("env", [FrozenLake(), CliffWalking(), CartPole(), RocketLander1D(),
                                 RocketLander1D(continuous=False)])
def test_env_api(env):
    """Every env follows the Gymnasium API: reset -> (obs, info), step -> 5-tuple."""
    obs, info = env.reset(seed=0)
    assert isinstance(info, dict)
    for _ in range(5):
        out = env.step(env.action_space.sample(np.random.default_rng(0)))
        assert len(out) == 5
        if out[2] or out[3]:
            break


def test_cartpole_truncates_not_terminates():
    env = CartPole(max_steps=3)
    env.reset(seed=0)
    for a in [0, 1, 0]:
        _, _, term, trunc, _ = env.step(a)
    assert trunc and not term


def test_frozenlake_model_probabilities_sum_to_one():
    env = FrozenLake()
    for s in env.P:
        for a in env.P[s]:
            assert abs(sum(p for p, *_ in env.P[s][a]) - 1.0) < 1e-9


def test_cliff_sends_back_to_start():
    env = CliffWalking()
    env.reset()
    s, r, term, _, _ = env.step(1)   # step right from the start = into the cliff
    assert (s, r, term) == (env.start, -100.0, False)