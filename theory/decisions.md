# Decisions Log

This file records design choices so the project remains scientifically consistent over time.

## Fixed Decisions

- The learned update output is a direct local compositive update field aligned with the default FireANTs path.
- Compositive near-identity warp composition is the primary transform update path.
- The current dense warp backend stores warps as normalized displacement fields in `grid_sample` coordinates.
- Dense vector fields use the shape convention `[B, *spatial, dims]`.
- The M0-M7 imitation and unrolled-training path is retained as a prototype track, not the final training direction.
- The current canonical method is the powered compositive rule `phi_{t+1} = phi_t o (Id + g_t)^K`.
- The powered update should support the exact recursive self-composition style used in the lab `adam-net.py` prototype.
- EvoTorch `NEProblem + SNES` is now the default NES implementation for the canonical track.
- The first optimizer network should be small and convolutional.
- Documentation should be updated when milestones, conventions, or method details change.
- Tests should be rerun in the `lopt` environment after changes and before commits.
- Teacher trajectories should log the per-step state needed for imitation: fixed image, moved image, current transform, raw gradient, handcrafted update field, scale, iteration, and loss.
- The first imitation model uses fixed image, moved image, current transform, raw gradient, scale, and iteration as inputs, with the teacher local update field as the target.
- The registration loop should accept a pluggable update rule so handcrafted and learned updaters can be compared under the same transform and loss pipeline.
- Truncated unrolling fine-tunes the learned updater on final registration similarity loss rather than teacher-update MSE.
- The current M6 implementation uses a first-order unrolled approximation by detaching the raw registration gradient input to avoid unsupported second-order derivatives through the sampler stack.
- The repository keeps SVF/scaling-and-squaring utilities for reference and experiments, but the main optimizer-learning path is now compositive.
- Reduced-forward-pass experiments are evaluated by composing the same learned local update multiple times per outer iteration, i.e. compositive update power.
- M7 validation now includes real 2D OASIS slice pairs and checks both image similarity and warped-label Dice, not only toy synthetic loss.
- The registration API now resolves named losses for `ssd`/`mse`, local `ncc`, and soft `dice`.
- The first N6 FireANTs comparison should use FireANTs' default compositive path rather than the SVF/geodesic backend.

## Literature Note

- Full higher-order backpropagation through unrolled optimization is standard in principle, but often too expensive or unstable in practice for long or large inner problems.
- Learned-optimizer papers commonly rely on truncated backpropagation through time or first-order approximations rather than long exact higher-order unrolling.
- This makes the current M6 choice defensible as a practical approximation, not a conceptual deviation from the literature.
- If 3D unrolling becomes too expensive, the literature-backed alternatives are shorter truncations, first-order approximations, implicit differentiation, or ES/PES-style gradient estimators.

### Relevant References

- Andrychowicz et al., *Learning to learn by gradient descent by gradient descent* (NeurIPS 2016)
- Wichrowska et al., *Learned Optimizers that Scale and Generalize* (ICML 2017)
- Metz et al., *Understanding and correcting pathologies in the training of learned optimizers* (ICML 2019)
- Vicol et al., *Unbiased Gradient Estimation in Unrolled Computation Graphs with Persistent Evolution Strategies* (ICML 2021)
- Vicol, *Low-Variance Gradient Estimation in Unrolled Computation Graphs with ES-Single* (ICML 2023)
- Maclaurin et al., *Gradient-based Hyperparameter Optimization through Reversible Learning* (ICML 2015)
- Lorraine et al., *Optimizing Millions of Hyperparameters by Implicit Differentiation* (AISTATS 2020)
- Nichol et al., *On First-Order Meta-Learning Algorithms* (2018)

## Open Questions

- Which baseline loss should be used first for the canonical NES track: SSD, NCC, Dice, or a weighted combination?
- Should the first powered-compositive NES experiments stay in 2D OASIS slices or move directly to 3D crops?
- Should `K` be fixed to `16` from the start or swept over `{2, 4, 8, 16}` first?
- How much optimizer state beyond `(fixed, moved, gradient)` should be given to the learned update net?

## Milestone Checklist

- [ ] N0: Document the powered compositive + NES method as canonical
- [ ] N1: Implement exact recursive self-composition in the main loop
- [x] N2: Add a powered-compositive learned rollout path with `K=16`
- [x] N3: Build OASIS-backed evaluation around the canonical path
- [x] N4: Implement the NES outer loop
- [x] N5: Add multi-GPU population evaluation
- [ ] N6: Compare against FireANTs update baselines on real data

## Prototype Milestones

- [x] M0: Write formulation and initial rules
- [x] M1: Implement transform primitives
- [x] M2: Build a reproducible classical baseline
- [x] M3: Log teacher trajectories
- [x] M4: Train a learned update rule by imitation
- [x] M5: Run the learned optimizer inside the loop
- [x] M6: Fine-tune with truncated unrolling
- [x] M7: Validate reduced iteration schedules
