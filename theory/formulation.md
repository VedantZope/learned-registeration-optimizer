# Formulation

## Goal

Learn an optimizer update rule for image registration instead of only learning image features or directly predicting a deformation field.

## State

At optimization step `t`, define the registration state:

`s_t = (F, M o phi_t, g_t, u_{t-1}, phi_t, scale, t)`

where:

- `F` is the fixed image or fixed feature volume
- `M o phi_t` is the moved image or moved feature volume under the current warp
- `g_t = grad_phi C(F, M o phi_t)` is the raw registration gradient
- `u_{t-1}` is the previous optimizer update
- `phi_t` is the current transform
- `scale` is the multiscale pyramid level
- `t` is the iteration index

## Learned Optimizer

The learned optimizer maps the state to a local near-identity update field:

`u_t = f_theta(s_t)`

This project now targets the compositive FireANTs-style update, where `u_t` is a
small direct warp increment rather than an SVF that must be exponentiated.

## Warp Update

The preferred update rule is a compositive near-identity step:

`phi_{t+1} = phi_t o (Id + u_t)`

In code, this is represented by direct composition of dense displacement-style
increments with the current warp.

## Current Canonical Direction

The prototype milestones in this repository validated compositive learned
updates with imitation and short unrolled fine-tuning. The current main
research direction is now the powered compositive update used in the lab
prototype:

`phi_{t+1} = phi_t o (Id + g_t)^(K)`

where:

- `g_t = f_theta(F, M o phi_t, grad_phi C(F, M o phi_t), phi_t, scale, t)`
- `K` is a fixed recursive composition depth such as `16`
- `(Id + g_t)^(K)` means repeated self-composition of the same local update

This is not the SVF exponential-map formulation. It is a direct compositive
update whose magnitude is amplified by recursive self-composition before being
composed into the running warp.

## Representation Convention

For the current implementation:

- `u_t` is a dense local update field
- `phi_t` is the current warp
- dense vector fields are represented as normalized `grid_sample` displacements
- tensor shape convention for vector fields is `[B, *spatial, dims]`
- tensor shape convention for images is `[B, C, *spatial]`

So in code, the learned output is directly interpreted as the local update field
that gets composed into the current warp.

## Training Stages

### Prototype Track

1. Classical baseline with a fixed handcrafted update rule
2. Teacher trajectory logging
3. Imitation learning for `f_theta`
4. Truncated unrolled fine-tuning on final registration objectives
5. Reduced-forward-pass evaluation by repeated composition

### Canonical Track

1. Implement the powered compositive rule directly in the main loop
2. Train the learned updater under the same powered deployment rule
3. Optimize network parameters with NES rather than long-horizon unrolling
4. Scale population evaluation across multiple GPUs

The repository now exposes a canonical learned rollout entrypoint for this path:

- [run_powered_learned_registration](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)

This rollout uses recursive self-composition by default so that powered
compositive updates are part of the deployment rule itself rather than an
after-the-fact evaluation trick.

The first real-data canonical evaluation now uses 2D OASIS slices and checks
both image similarity and segmentation Dice under this powered rollout, without
depending on the earlier imitation-based prototype track.

The repository now also includes a first minimal NES trainer for this path in:

- [nes.py](/data/vedant/learned-registration-optimizer/lopt/trainers/nes.py)

The current implementation uses EvoTorch's `NEProblem` and `SNES` abstractions
instead of a repo-local NES optimizer loop.

## Constraints

- The learned module should remain a learned optimizer, not a direct deformation predictor.
- The update rule should be scale-aware and history-aware.
- The method should support strong update regularization.
- The baseline and learned systems should be compared under matched data and losses.
- The registration loop should support multiple loss surfaces, including `ssd`/`mse`, `ncc`, and `dice`.
