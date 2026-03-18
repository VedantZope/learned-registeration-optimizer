# M5 Learned Loop

## Goal

Run the trained imitation model inside the registration loop and verify that replacing the handcrafted update rule does not break the optimization pipeline.

## What Was Added

- pluggable update-rule interface in [loop.py](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)
- handcrafted update-rule wrapper
- learned update-rule wrapper that builds the model input state and predicts a direct local update field in-loop

## Result

The learned updater can now be inserted into the same registration loop used by the handcrafted baseline.

The test in [test_learned_loop.py](/data/vedant/learned-registration-optimizer/tests/test_learned_loop.py) verifies that:

- a tiny imitation model can be trained from logged teacher trajectories
- the trained model can be used as the loop update rule
- the learned updater still reduces registration loss from identity initialization
- the learned updater remains within a loose loss bound relative to the handcrafted baseline on the same toy task

## Status

M5 is complete as the first in-loop learned-update replacement test.
