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
- Start with imitation before considering ES/NES.
