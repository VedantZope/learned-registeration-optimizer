# M6 Unrolled Fine-Tuning

## Goal

Move beyond teacher imitation by fine-tuning the learned updater on final registration similarity loss through a short differentiable rollout.

## What Was Added

- differentiable learned rollout helper in [loop.py](/data/vedant/learned-registration-optimizer/lopt/registration/loop.py)
- unrolled fine-tuning trainer in [unrolled.py](/data/vedant/learned-registration-optimizer/lopt/trainers/unrolled.py)

The training objective now uses final rollout similarity loss instead of teacher-velocity MSE.

Current implementation note:

- this is a first-order unrolled variant
- the raw registration gradient is detached before being fed into the learned updater
- this avoids unsupported second-order derivatives through the sampler path while still fine-tuning on final rollout behavior

## Result

The test in [test_unrolled_finetuning.py](/data/vedant/learned-registration-optimizer/tests/test_unrolled_finetuning.py) verifies that:

- an imitation-initialized model can be fine-tuned with truncated unrolling
- the unrolled training loss decreases over fine-tuning epochs
- the final rollout loss after fine-tuning is lower than before fine-tuning on the toy task

## Status

M6 is complete as a minimal truncated-unroll fine-tuning path.

## Literature Context

This design follows the practical pattern used in learned-optimizer and meta-learning work:

- full higher-order unrolling is possible in principle
- truncated unrolling is common in practice
- first-order approximations are often used when exact higher-order gradients are too expensive or unsupported

The most relevant references for this design choice are:

- Andrychowicz et al. (2016)
- Wichrowska et al. (2017)
- Metz et al. (2019)
- Vicol et al. (2021)
- Vicol (2023)
