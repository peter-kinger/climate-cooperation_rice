"""Verify the capital experiment without changing the model calibration files."""
import numpy as np
import pytest
from rice import Rice
from rllib_cpu.env import RiceEnv


def test_default_and_zero_are_identical():
    original = Rice()
    explicit = Rice(capital_redistribution_lambda=0)
    assert original.rice_constant == explicit.rice_constant
    a, b = original.reset(), explicit.reset()
    for region in a:
        for key in a[region]:
            np.testing.assert_array_equal(a[region][key], b[region][key])


@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_conservation_and_per_capita_gap(weight):
    original = Rice()
    scenario = Rice(capital_redistribution_lambda=weight)
    capital = np.array(original.rice_constant["xK_0"])
    population = np.array(original.rice_constant["xL_0"])
    updated = np.array(scenario.rice_constant["xK_0"])
    np.testing.assert_allclose(updated.sum(), capital.sum())
    mean = capital.sum() / population.sum()
    np.testing.assert_allclose(updated / population - mean,
                               (1 - weight) * (capital / population - mean), atol=1e-15)
    for key in original.rice_constant:
        if key != "xK_0":
            assert original.rice_constant[key] == scenario.rice_constant[key]
    scenario.reset()
    np.testing.assert_allclose(scenario.get_global_state("capital_all_regions"), updated, rtol=1e-6)
    scenario.reset()
    np.testing.assert_allclose(scenario.get_global_state("capital_all_regions"), updated, rtol=1e-6)


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="capital_redistribution_lambda"):
        Rice(capital_redistribution_lambda=weight)


@pytest.mark.parametrize("negotiation", [False, True])
def test_complete_redistributed_episode(negotiation):
    env = RiceEnv({"capital_redistribution_lambda": 0.5, "negotiation_on": negotiation})
    obs, _ = env.reset()
    rng = np.random.default_rng(42)
    for _ in range(env.env.episode_length):
        actions = {}
        for region, item in obs.items():
            masks = np.split(item["action_mask"], np.cumsum(env.action_spaces[region].nvec)[:-1])
            actions[region] = np.array([rng.choice(np.flatnonzero(mask)) for mask in masks])
        obs, rewards, done, _, _ = env.step(actions)
        assert all(np.isfinite(value) for value in rewards.values())
        if done["__all__"]:
            break
    assert done["__all__"]
    assert env.env.current_year == 2115
