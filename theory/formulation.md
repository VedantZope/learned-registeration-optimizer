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

1. Classical baseline with a fixed handcrafted update rule
2. Teacher trajectory logging
3. Imitation learning for `f_theta`
4. Truncated unrolled fine-tuning on final registration objectives
5. Optional ES or NES only after a stable differentiable setup exists

## Constraints

- The learned module should remain a learned optimizer, not a direct deformation predictor.
- The update rule should be scale-aware and history-aware.
- The method should support strong update regularization.
- The baseline and learned systems should be compared under matched data and losses.
