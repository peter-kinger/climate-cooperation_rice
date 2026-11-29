"""Social reward changes the learning target, not raw economic utility."""
import numpy as np
import pytest
from rice import Rice


@pytest.mark.parametrize("negotiation", [False, True])
def test_social_reward_and_unchanged_dynamics(negotiation):
    baseline = Rice(negotiation_on=negotiation, social_preference_beta=0)
    social = Rice(negotiation_on=negotiation, social_preference_beta=0.5)
    baseline.reset()
    social.reset()
    rng = np.random.default_rng(42)
    for _ in range(baseline.episode_length):
        obs = baseline.generate_observation()
        actions = {}
        for i, item in obs.items():
            masks = np.split(item["action_mask"], np.cumsum(baseline.action_space[i].nvec)[:-1])
            actions[i] = np.array([rng.choice(np.flatnonzero(mask)) for mask in masks])
        _, base_reward, _, _ = baseline.step(actions)
        _, social_reward, done, _ = social.step(actions)
        utilities = social.get_global_state("utility_all_regions")
        if not negotiation or social.stage == 0:
            for i in range(social.num_regions):
                np.testing.assert_equal(base_reward[i], utilities[i])
                other = [utilities[j] for j in range(social.num_regions) if j != i]
                np.testing.assert_allclose(social_reward[i], utilities[i] + 0.5 * np.mean(other), rtol=1e-6)
            np.testing.assert_allclose(sum(social_reward.values()), 1.5 * utilities.sum(), rtol=1e-6)
        else:
            assert all(value == 0 for value in social_reward.values())
        # 固定相同动作，所有非奖励状态（包括原始效用和福利）必须完全一致。
        for key in baseline.global_state:
            if key != "reward_all_regions":
                np.testing.assert_array_equal(baseline.get_global_state(key), social.get_global_state(key))
        if done["__all__"]:
            break
    assert done["__all__"]
    social.reset()
    assert np.all(social.get_global_state("reward_all_regions") == 0)


@pytest.mark.parametrize("beta", [-0.1, float("nan"), float("inf")])
def test_invalid_beta(beta):
    with pytest.raises(ValueError, match="social_preference_beta"):
        Rice(social_preference_beta=beta)
