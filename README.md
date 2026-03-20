# Learned Registration Optimizer

Research codebase for learning scale-aware optimizer updates for deformable image registration.

## Core Idea

Instead of fixing the registration optimizer and only learning image features, this project learns a context-aware update rule:

- Raw registration gradient:
  - `g_t = grad_phi C(F, M o phi_t)`
- Learned local update:
  - `u_t = f_theta(F, M o phi_t, g_t, u_{t-1}, phi_t, scale, t)`
- Compositive warp update:
  - `phi_{t+1} = phi_t o (Id + u_t)`

The goal is to learn better optimizer steps while keeping optimization in the loop.

Current implementation convention:

- images are stored as `[B, C, *spatial]`
- vector fields are stored as `[B, *spatial, dims]`
- dense warps are represented as normalized displacement fields compatible with `torch.nn.functional.grid_sample`
- the main optimizer-learning path targets FireANTs-style compositive local updates rather than SVF outputs
- supported similarity/evaluation losses now include `ssd`/`mse`, local `ncc`, and soft `dice`

## Current Status

The repository now has two tracks:

- `M0`-`M7`: prototype milestones that validated compositive learned updates through imitation, short unrolled fine-tuning, and reduced-forward-pass tests
- `N0+`: the current canonical direction, where the learned updater is trained directly under a powered compositive rule such as `phi_{t+1} = phi_t o (Id + g_t)^16` and is intended to be optimized with NES

The old prototype path is still kept because it provides useful regression tests, OASIS evaluation utilities, and sanity checks. The new powered-compositive + NES path is the intended main method going forward.

The canonical NES implementation now uses EvoTorch's `SNES` rather than a
repo-local hand-rolled optimizer.

The current NES implementation uses EvoTorch's `NEProblem` and `SNES` APIs.
The EvoTorch import path is configured to use a writable `/tmp` matplotlib
cache directory inside the trainer to avoid the earlier cache-path warning.

## Milestones

| Milestone | Goal | Status | Evidence |
| --- | --- | --- | --- |
| M0 | Formalize the method and constraints | done | `theory/formulation.md` |
| M1 | Build minimal warp and integration primitives | done | `lopt/transforms/`, `tests/test_scaffold.py` |
| M2 | Reproduce a classical baseline loop | done | `lopt/registration/loop.py`, `tests/test_classical_registration.py` |
| M3 | Log teacher trajectories | done | `lopt/data/trajectory.py`, `tests/test_classical_registration.py` |
| M4 | Train a small learned update net by imitation | done | `lopt/models/`, `lopt/trainers/`, `tests/test_imitation.py` |
| M5 | Replace the update rule inside the loop | done | `lopt/registration/loop.py`, `tests/test_learned_loop.py` |
| M6 | Fine-tune with truncated unrolling | done | `lopt/trainers/unrolled.py`, `tests/test_unrolled_finetuning.py` |
| M7 | Reduce iteration count without losing quality | done | `tests/test_reduced_schedule.py`, `reports/M7_reduced_schedule.md` |

## Canonical Next Milestones

| Milestone | Goal | Status |
| --- | --- | --- |
| N0 | Freeze the prototype track and document the canonical powered-compositive method | in progress |
| N1 | Implement exact recursive self-composition in the main loop | in progress |
| N2 | Add a learned rollout path with powered updates from the start | done |
| N3 | Build OASIS-backed canonical evaluation | done |
| N4 | Implement NES training | done |
| N5 | Add multi-GPU population evaluation | done |
| N6 | Compare against FireANTs update baselines on real data | in progress |

## Project Layout

```text
theory/       Mathematical formulation, decisions, and ablations
lopt/         Core library code
experiments/  Versioned experiment configs
reports/      Short milestone and experiment summaries
scripts/      Data collection and training entrypoints
tests/        Unit and integration tests
```

## Environment

Use the project Conda environment before running any commands:

```bash
conda activate lopt
```

If the environment does not exist yet, create it from the checked-in spec:

```bash
conda env create -f environment.yml
conda activate lopt
pip install -e . --no-deps
```

Run tests through the environment interpreter:

```bash
python -m pytest -q
```

## Workflow Rules

- Activate `lopt` before running project commands.
- Update the relevant docs when the mathematical formulation, milestones, or implementation surface changes.
- Run `python -m pytest -q` in the `lopt` environment after changes and before committing.
- Keep milestone progress reflected in `README.md` and `theory/decisions.md`.

## Initial Development Rules

- Keep learned updates aligned with the direct compositive FireANTs update path.
- Keep scale as an explicit part of the optimizer state.
- Separate registration state updates from loss computation.
- Prefer small, local convolutional update networks over large direct-prediction models.
- Treat the imitation/unrolled path as a prototype validation track rather than the final training strategy.
- Prefer the powered compositive deployment rule as the canonical method when adding new training code.
