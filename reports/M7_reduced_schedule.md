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

The follow-up test in [test_reduced_schedule_oasis.py](/data/vedant/learned-registration-optimizer/tests/test_reduced_schedule_oasis.py) validates the same idea on real 2D OASIS slices with segmentation labels:

- fixed and moving images come from `slice_norm_2d.nii.gz`
- evaluation labels come from `slice_seg4_2d.nii.gz`
- the learned updater is trained by imitation and M6 fine-tuning on each pair
- the standard learned rollout uses `6` outer iterations with `update_power=1`
- the reduced learned rollout uses `3` outer iterations with `update_power=2`
- evaluation compares both final SSD loss and mean foreground Dice after warping the moving segmentation

On the current two-pair OASIS check, the reduced rollout stays very close to the standard learned rollout:

- mean loss ratio `reduced / standard` is below `1.1`
- mean foreground Dice change `reduced - standard` stays above `-0.01`

This is a stronger M7 validation than the toy Gaussian case because it checks anatomical label overlap in addition to image similarity.

## Status

M7 is complete as the first reduced-forward-pass hypothesis test for compositive learned updates on both toy data and real 2D OASIS slices.
