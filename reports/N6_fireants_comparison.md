# N6 FireANTs Comparison

## Goal

Compare the canonical learned powered-update path against an actual FireANTs
compositive baseline on real 2D OASIS slice pairs.

## Settings

Learned powered path:

- model type: `gradient_scale`
- loss: `mse`
- epochs: `6`
- population size: `8`
- outer iterations: `2`
- `update_power=16`
- `update_composition="recursive"`
- `num_actors=4`, `num_gpus_per_actor=1` for pair 1
- single-process evaluation for pair 2 in this repo session

FireANTs baseline:

FireANTs was run with its direct compositive path:

- deformation type: `compositive`
- optimizer: `adam`
- scales: `[4, 2, 1]`
- iterations: `[20, 20, 10]`
- `optimizer_lr=0.5`
- `cc_kernel_size=7`
- `smooth_grad_sigma=1.0`
- `smooth_warp_sigma=0.5`
- baseline numbers recorded here were run on CPU in this session; the script now defaults to `--device cuda`

## Pair Results

Pair 1: `OASIS_OAS1_0001_MR1 <- OASIS_OAS1_0002_MR1`

- learned post-training MSE: `0.0029502779`
- learned post-training Dice: `0.7097436190`
- FireANTs MSE: `0.0026627092`
- FireANTs mean Dice: `0.7815419436`
- learned/FireANTs MSE ratio: `1.1080`
- FireANTs Dice advantage: `0.0717983246`

Pair 2: `OASIS_OAS1_0003_MR1 <- OASIS_OAS1_0004_MR1`

- learned post-training MSE: `0.0030472390`
- learned post-training Dice: `0.7564005256`
- FireANTs MSE: `0.0020365170`
- FireANTs mean Dice: `0.7730355859`
- learned/FireANTs MSE ratio: `1.4963`
- FireANTs Dice advantage: `0.0166350603`

## Aggregate Comparison

Across the two pairs:

- mean learned MSE: `0.0029987585`
- mean FireANTs MSE: `0.0023496131`
- mean learned Dice: `0.7330720723`
- mean FireANTs Dice: `0.7772887647`
- mean learned/FireANTs MSE ratio: `1.3021`
- mean FireANTs Dice advantage: `0.0442166924`

## Interpretation

This is the right current conclusion:

- the canonical learned method is working and materially improves over identity
- the distributed NES path is valid
- but the learned optimizer is not yet outperforming a normal FireANTs baseline
  on these first two OASIS pairs

That means the next N6 work should focus on:

- stronger learned models than the one-parameter `gradient_scale` stub
- loss choices beyond plain MSE
- a small fixed benchmark set rather than only two pairs
