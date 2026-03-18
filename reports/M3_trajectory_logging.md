# M3 Trajectory Logging

## Goal

Add a teacher-trajectory path to the classical baseline so imitation learning has a concrete supervised target.

## What Was Added

- `TrajectorySample` in [trajectory.py](/data/vedant/learned-registration-optimizer/lopt/data/trajectory.py)
- optional trajectory logging in [loop.py](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)
- trajectory serialization via `torch.save`

Each logged sample contains:

- fixed image at the current scale
- moved image at the current scale
- current transform
- raw registration gradient
- handcrafted local update field
- scale
- iteration
- loss

## Result

The classical loop can now emit a per-step teacher trajectory and save it to disk for later imitation training.

This is verified by [test_classical_registration.py](/data/vedant/learned-registration-optimizer/tests/test_classical_registration.py), which checks:

- the expected number of samples are logged
- the tensor shapes are correct
- the trajectory file is written
- the saved file contains the expected sample list

## Status

M3 is complete as a minimal logging layer for teacher-supervised imitation.
