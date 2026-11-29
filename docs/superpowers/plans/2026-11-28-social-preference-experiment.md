# Social Preference Experiment Implementation Plan

> Execute task-by-task and track completion.

**Goal:** Implement r_i = u_i + beta * mean(u_other), preserving raw utility and baseline behavior.

**Architecture:** Add an env parameter, compute rewards only after all regional utilities exist, export both raw utility and mixed reward, and prepare matched C0/C1 configs.

**Tech Stack:** Existing Rice, NumPy, RLlib CPU, YAML, pytest.

## Global Constraints
- Default beta=0; finite beta>=0.
- Preserve get_utility, social_welfare, capital calibration and negotiation rules.
- Negotiation steps retain zero rewards; same beta for every region.
- Do not start long training or overwrite user experiments.

## Tasks
- [x] In rice.py add social_preference_beta and validation; replace per-region reward assignment with a second pass after all utilities are computed, using others_mean=(utilities.sum()-utilities)/(num_regions-1).
- [x] In evaluate.py export reward_all_regions separately, aggregate training_reward, and add mean_total_utility beside mean_total_reward for cross-condition economic comparison.
- [x] Create experiment03 beta=0.5 configurations from experiment01 long configs with capital lambda explicitly zero.
- [x] Test beta=0 equivalence, formula, unchanged economic states under fixed actions, zero negotiation reward and invalid beta. Verify short training, checkpoint reload and reward/utility CSV identity.
