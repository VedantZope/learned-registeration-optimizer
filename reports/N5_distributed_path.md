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

## Distributed Pilot Result

First successful distributed pilot:

- pair: `OASIS_OAS1_0001_MR1 <- OASIS_OAS1_0002_MR1`
- model type: `gradient_scale`
- loss: `mse`
- epochs: `6`
- population size: `8`
- `update_power=16`, `update_composition="recursive"`
- `num_actors=4`
- `num_gpus_per_actor=1`

Result:

- identity loss: `0.0089062555`
- pre-training loss: `0.0089062518`
- post-training loss: `0.0029502779`
- identity Dice: `0.4975073151`
- pre-training Dice: `0.4975073151`
- post-training Dice: `0.7097436190`
- learned scale: `-0.0486337`
- reward means:
  - `[-0.009839, -0.013728, -0.008896, -0.009921, -0.008134, -0.005456]`

This completes N5 as the first successful multi-GPU validation of the canonical
2D OASIS NES path.

## Status

N5 is complete. The next step is N6: compare the learned powered-update path
against FireANTs update baselines on real data.
