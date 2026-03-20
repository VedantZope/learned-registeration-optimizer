# N4 NES Trainer

## Goal

Implement the first NES outer loop for the canonical powered compositive path.

## What Was Added

- [nes.py](/data/vedant/learned-registration-optimizer/lopt/trainers/nes.py)
- [test_nes.py](/data/vedant/learned-registration-optimizer/tests/test_nes.py)

The current trainer:

- flattens model parameters into a single vector
- samples Gaussian perturbations, with antithetic sampling enabled by default
- evaluates each perturbation through the canonical powered registration path
- uses normalized rewards to estimate the parameter update
- restores the best-performing parameter vector seen during training

## Pilot Results

The first pilot used a one-parameter gradient-scaling model:

- `g_i = scale * raw_gradient`

Synthetic powered-registration pilot:

- rollout: `2` outer iterations, `update_power=4`, `update_composition="recursive"`
- pre-training loss: `0.0028771085`
- post-training loss: `0.0003341988`
- learned scale: `-5.7691336`

Single-pair OASIS pilot:

- pair: `OASIS_OAS1_0001_MR1 <- OASIS_OAS1_0002_MR1`
- rollout: `2` outer iterations, `update_power=16`, `update_composition="recursive"`
- pre-training loss: `0.0089062518`
- post-training loss: `0.0069976836`
- learned scale: `-2.0240355`

These are only pilot numbers, but they confirm that the NES loop can improve
the canonical powered rollout reward on both synthetic and real 2D slice data.

## Status

N4 is complete as the first minimal NES implementation for the canonical path.
