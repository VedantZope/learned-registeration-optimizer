# M4 Imitation

## Goal

Train the first learned update network to imitate the handcrafted teacher local update field from logged teacher trajectories.

## Setup

Inputs to the model:

- fixed image
- moved image
- current transform
- raw gradient
- scale channel
- iteration channel

Target:

- teacher local update field

The current implementation uses a small 2D convolutional network and a plain MSE loss on the teacher local update field.

## Result

The initial M4 success criterion is a tiny-overfit test, not generalization.

The test in [test_imitation.py](/data/vedant/learned-registration-optimizer/tests/test_imitation.py) verifies that:

- logged teacher trajectories can be converted into a dataset
- the input and target tensor shapes match the update net interface
- the update net can overfit a tiny synthetic teacher set and drive the training loss down

## Status

M4 is complete as a minimal imitation-learning path over synthetic teacher trajectories.
