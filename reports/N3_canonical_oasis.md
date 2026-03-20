# N3 Canonical OASIS Evaluation

## Goal

Validate the canonical powered compositive registration path on real 2D OASIS
slices before introducing NES.

## What Was Added

- [test_powered_learned_registration_oasis.py](/data/vedant/learned-registration-optimizer/tests/test_powered_learned_registration_oasis.py)
- evaluation on real 2D OASIS slice pairs using:
  - `slice_norm_2d.nii.gz` for images
  - `slice_seg4_2d.nii.gz` for segmentation labels
- direct use of the canonical learned entrypoint
  [run_powered_learned_registration](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)

## Evaluation Setup

- the learned model is a deterministic gradient-driven stub rather than an
  imitation-trained updater
- this keeps N3 aligned with the N-track method story instead of borrowing the
  M-track training path
- the canonical deployment rule is:
  - `2` outer iterations
  - `update_power=16`
  - `update_composition="recursive"`

## Result

On the current two-pair OASIS check:

- mean loss ratio `powered / identity` is below `0.6`
- mean foreground Dice gain `powered - identity` is above `0.1`

This confirms that the canonical powered compositive path is wired correctly on
real data and can already improve both image similarity and anatomical overlap
with a simple gradient-driven updater.

## Status

N3 is complete as the first real-data evaluation milestone for the canonical
powered compositive path.
