# Scripts

Available scripts:

- trajectory logging from a teacher optimizer
- imitation training
- truncated unroll fine-tuning
- evaluation under reduced iteration schedules
- canonical 2D OASIS NES pilot: [run_nes_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/run_nes_oasis_2d.py)
- FireANTs 2D OASIS baseline: [run_fireants_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/run_fireants_oasis_2d.py)

Run it with:

```bash
conda activate lopt
python scripts/run_nes_oasis_2d.py \
  --fixed-id OASIS_OAS1_0001_MR1 \
  --moving-id OASIS_OAS1_0002_MR1 \
  --model-type gradient_scale \
  --loss mse \
  --epochs 6 \
  --population-size 8 \
  --update-power 16 \
  --update-composition recursive
```

For distributed EvoTorch evaluation, also pass:

```bash
--num-actors <N> --num-gpus-per-actor <G>
```

For the FireANTs baseline, use the FireANTs environment:

```bash
conda activate fireants_latest
python scripts/run_fireants_oasis_2d.py \
  --fixed-id OASIS_OAS1_0001_MR1 \
  --moving-id OASIS_OAS1_0002_MR1
```

To force a CPU fallback, pass:

```bash
--device cpu
```
