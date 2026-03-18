# Decisions Log

This file records design choices so the project remains scientifically consistent over time.

## Fixed Decisions

- The learned update output is a velocity field.
- Diffeomorphic composition is the primary transform update path.
- The current dense warp backend stores warps as normalized displacement fields in `grid_sample` coordinates.
- Dense vector fields use the shape convention `[B, *spatial, dims]`.
- Imitation learning is the first training stage.
- ES or NES is deferred until a stable baseline and differentiable training path exist.
- The first optimizer network should be small and convolutional.
- Documentation should be updated when milestones, conventions, or method details change.
- Tests should be rerun in the `lopt` environment after changes and before commits.
- Teacher trajectories should log the per-step state needed for imitation: fixed image, moved image, current transform, raw gradient, handcrafted velocity, scale, iteration, and loss.
- The first imitation model uses fixed image, moved image, current transform, raw gradient, scale, and iteration as inputs, with teacher velocity as the target.
- The registration loop should accept a pluggable update rule so handcrafted and learned updaters can be compared under the same transform and loss pipeline.
- Truncated unrolling fine-tunes the learned updater on final registration similarity loss rather than teacher-velocity MSE.
- The current M6 implementation uses a first-order unrolled approximation by detaching the raw registration gradient input to avoid unsupported second-order derivatives through the sampler stack.

## Open Questions

- Which baseline loss should be used first: SSD, NCC, or feature-space similarity?
- Should the first prototype be 2D for speed or 3D for fidelity?
- How much of the current warp `phi_t` should be provided directly to the update net?
- Should the first training target imitate the exact teacher update or a smoothed teacher velocity?

## Milestone Checklist

- [x] M0: Write formulation and initial rules
- [x] M1: Implement transform primitives
- [x] M2: Build a reproducible classical baseline
- [x] M3: Log teacher trajectories
- [x] M4: Train a learned update rule by imitation
- [x] M5: Run the learned optimizer inside the loop
- [x] M6: Fine-tune with truncated unrolling
- [ ] M7: Validate reduced iteration schedules
