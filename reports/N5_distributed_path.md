# N5 Distributed NES Path

## Goal

Add a real experiment entrypoint for the canonical 2D OASIS NES runs and expose
EvoTorch's distributed-evaluation knobs for later multi-GPU pilots.

## What Was Added

- [run_nes_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/run_nes_oasis_2d.py)
- updated [scripts/README.md](/data/vedant/learned-registration-optimizer/scripts/README.md)

The script:

- loads 2D OASIS image slices and segmentation labels
- runs the canonical powered registration path before and after NES
- reports image loss and foreground Dice
- exposes:
  - `--num-actors`
  - `--num-gpus-per-actor`

These map directly to EvoTorch's distributed evaluation controls on
`NEProblem`.

## Smoke-Test Result

Local single-process smoke test:

- pair: `OASIS_OAS1_0001_MR1 <- OASIS_OAS1_0002_MR1`
- model type: `gradient_scale`
- loss: `mse`
- epochs: `2`
- population size: `4`
- `update_power=16`, `update_composition="recursive"`

Result:

- identity loss: `0.0089062555`
- pre-training loss: `0.0089062518`
- post-training loss: `0.0030421892`
- identity Dice: `0.4975073151`
- pre-training Dice: `0.4975073151`
- post-training Dice: `0.7051995248`
- learned scale: `-0.0347895`

This does not complete N5 as a distributed validation milestone, but it does
establish the runnable path we will use for the first actual multi-GPU pilot.

## Status

N5 now has a working experiment entrypoint and launch surface. The next step is
to run it with nontrivial `num_actors` / `num_gpus_per_actor` settings on the
available GPUs.
