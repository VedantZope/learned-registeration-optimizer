# M2 Baseline

## Goal

Establish a minimal classical deformable registration baseline in the new repo before introducing any learned update rule.

## What Was Implemented

- Transform backend from M1:
  - velocity integration with scaling-and-squaring
  - dense displacement composition
  - image warping
- Classical update loop:
  - start from identity displacement
  - warp moving image with current transform
  - compute similarity loss
  - compute `g_t = grad_phi C(F, M o phi_t)`
  - use handcrafted update `v_t = -alpha g_t`
  - integrate `v_t` into an incremental warp
  - compose into the current warp
- Synthetic 2D test pair:
  - Gaussian blob
  - translated moving image

## Result

The current evidence for M2 is the end-to-end test in [test_classical_registration.py](/data/vedant/learned-registration-optimizer/tests/test_classical_registration.py), which verifies:

- the registration loop runs from identity initialization
- the loop records per-iteration metrics
- the final loss is lower than the initial loss on a translated synthetic pair

## Current Limitation

M2 currently has test-backed verification, but not a standalone experiment script that writes metrics or images to disk. The next useful extension is to add an `experiments/` or `scripts/` entrypoint that saves:

- initial loss
- final loss
- per-iteration loss curve
- final displacement summary
- qualitative images

## Status

M2 is complete as a minimal verified baseline.
