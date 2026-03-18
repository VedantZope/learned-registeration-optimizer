# M7 Reduced Schedule

## Goal

Test the hypothesis that a learned compositive local update can be applied more aggressively so that fewer outer iterations are needed.

## What Was Added

- `compose_update_power()` in [loop.py](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)
- `update_power` support for classical and learned compositive rollouts

The current experiment applies the same learned local update multiple times per outer iteration, which corresponds to composing `(Id + u_t)` repeatedly.

## Result

The test in [test_reduced_schedule.py](/data/vedant/learned-registration-optimizer/tests/test_reduced_schedule.py) verifies that:

- a learned updater can be evaluated with the standard schedule
- the same learned updater can be evaluated with fewer outer iterations and higher per-step composition power
- the reduced-iteration rollout stays within a loose loss bound of the standard learned rollout on the toy task

## Status

M7 is complete as the first reduced-forward-pass hypothesis test for compositive learned updates.
