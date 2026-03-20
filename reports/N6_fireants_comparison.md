# N6 FireANTs Comparison

## Goal

Compare the canonical learned powered-update path against an actual FireANTs
compositive baseline on the same real 2D OASIS slice pair.

## Pair

- fixed: `OASIS_OAS1_0001_MR1`
- moving: `OASIS_OAS1_0002_MR1`

## Learned Powered Path Reference

From the first successful distributed canonical NES pilot:

- model type: `gradient_scale`
- loss: `mse`
- epochs: `6`
- population size: `8`
- outer iterations: `2`
- `update_power=16`
- `update_composition="recursive"`
- `num_actors=4`
- `num_gpus_per_actor=1`

Result:

- post-training loss: `0.0029502779`
- post-training Dice: `0.7097436190`

## FireANTs Baseline

FireANTs was run with its direct compositive path:

- deformation type: `compositive`
- optimizer: `adam`
- scales: `[4, 2, 1]`
- iterations: `[20, 20, 10]`
- `optimizer_lr=0.5`
- `cc_kernel_size=7`
- `smooth_grad_sigma=1.0`
- `smooth_warp_sigma=0.5`

Result:

- MSE: `0.0026627092`
- mean Dice: `0.7815419436`
- Dice per label:
  - `0.7460026145`
  - `0.7778497338`
  - `0.8891371489`
  - `0.7131782770`

## Comparison

- FireANTs MSE is lower by `0.0002875687`
- FireANTs mean Dice is higher by `0.0717983246`
- learned/FireANTs MSE ratio: `1.1080`

So on this first real-pair N6 comparison, the learned powered-update path is
competitive in image loss but still behind the FireANTs compositive baseline,
especially on Dice.

## Interpretation

This is the right current conclusion:

- the canonical learned method is working and materially improves over identity
- the distributed NES path is valid
- but the learned optimizer is not yet outperforming a normal FireANTs baseline
  on this pair

That means the next N6 work should focus on:

- more than one OASIS pair
- stronger learned models than the one-parameter `gradient_scale` stub
- loss choices beyond plain MSE
