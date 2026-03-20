# N4 NES Trainer

## Goal

Implement the first EvoTorch-backed NES outer loop for the canonical powered compositive path.

## What Was Added

- [nes.py](/data/vedant/learned-registration-optimizer/lopt/trainers/nes.py)
- [test_nes.py](/data/vedant/learned-registration-optimizer/tests/test_nes.py)

The current trainer is now built on EvoTorch:

- `evotorch.neuroevolution.NEProblem`
- `evotorch.algorithms.SNES`

The trainer:

- wraps the canonical powered registration rollout in an EvoTorch
  `network_eval_func`
- seeds the SNES center from the current PyTorch model parameters
- optimizes reward defined as negative final registration loss
- restores the best network found by EvoTorch back into the provided model

## Pilot Results

The first pilot used a one-parameter gradient-scaling model:

- `g_i = scale * raw_gradient`

Synthetic powered-registration pilot:

- rollout: `2` outer iterations, `update_power=4`, `update_composition="recursive"`
- pre-training loss: `0.0028771085`
- post-training loss: `0.0013498359`
- learned scale: `-0.9429988`
- reward means by epoch:
  - `[-0.002842, -0.002715, -0.002836, -0.002572, -0.002401, -0.002269, -0.003336, -0.002660]`

Single-pair OASIS pilot:

- pair: `OASIS_OAS1_0001_MR1 <- OASIS_OAS1_0002_MR1`
- rollout: `2` outer iterations, `update_power=16`, `update_composition="recursive"`
- pre-training loss: `0.0089062518`
- post-training loss: `0.0029697123`
- identity Dice: `0.4975073151`
- pre-training Dice: `0.4975073151`
- post-training Dice: `0.7100247890`
- learned scale: `-0.0534998`
- reward means by epoch:
  - `[-0.009838, -0.010062, -0.007140, -0.006438, -0.008228, -0.008082]`

These are only pilot numbers, but they confirm that the EvoTorch-based SNES
loop can improve the canonical powered rollout reward on both synthetic and
real 2D slice data.

## Status

N4 is complete as the first minimal NES implementation for the canonical path.
