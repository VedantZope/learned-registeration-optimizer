# Scripts

Available scripts:

- trajectory logging from a teacher optimizer
- imitation training
- truncated unroll fine-tuning
- evaluation under reduced iteration schedules
- canonical 2D OASIS NES pilot: [run_nes_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/run_nes_oasis_2d.py)
- FireANTs 2D OASIS baseline: [run_fireants_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/run_fireants_oasis_2d.py)
- Ray sweep for conv NES configs: [sweep_nes_oasis_2d.py](/data/vedant/learned-registration-optimizer/scripts/sweep_nes_oasis_2d.py)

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

For the convolutional updater, you can shrink the first NES search with:

```bash
--model-type conv --hidden-channels 4
```

For a Ray-backed conv hyperparameter sweep on one pair:

```bash
conda activate lopt
python scripts/sweep_nes_oasis_2d.py \
  --fixed-id OASIS_OAS1_0001_MR1 \
  --moving-id OASIS_OAS1_0002_MR1 \
  --initial-scale -0.04645 \
  --sigma-values 0.001 0.002 0.005 \
  --population-values 8 16 \
  --epoch-values 6 12 \
  --trial-gpus 1 \
  --output-dir reports/sweeps/oasis_0001_0002_conv
```

The sweep writes:

- `results.jsonl`
- `results.csv`
- `summary.md`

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
