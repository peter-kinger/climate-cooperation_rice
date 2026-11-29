# Initial Capital Experiment Implementation Plan

> Execute task-by-task and track completion.

**Goal:** Add one global redistribution intensity and runnable experiment-two configurations.

**Architecture:** Apply a deterministic population-weighted redistribution immediately after loading parameters, before merging constants. Preserve source YAMLs and default behavior. Evaluation receives the same env configuration saved by training.

**Tech Stack:** Existing NumPy / YAML / Rice / RLlib CPU pipeline.

## Global Constraints
- One shared lambda in [0,1], default 0.
- Preserve total initial capital and all non-capital parameters.
- Do not modify original regional YAMLs or existing user edits.

## Tasks
- [x] Add `capital_redistribution_lambda=0.0` to Rice.__init__ and apply `new=(1-lambda)*capital+lambda*capital.sum()*population/population.sum()` after set_rice_params and before all_constants construction.
- [x] Create matched off/on configurations under configs/experiment02 using experiment-one long configs, setting lambda=0.5. Export an initial-capital inspection CSV with region filenames and old/new values.
- [x] Test zero-lambda compatibility, conservation, equalization at one, half-gap reduction at 0.5, unchanged non-capital constants, reset, and full episodes with both negotiation settings. Run a one-iteration training and separate-process checkpoint evaluation for the new configuration.
