# How to Run Scripts

## Requirements

- `game-of-arrows1` and `game-of-arrows2` Conda environments
- Public model weights
- Fine-tuned checkpoints and recovery datasets
- Two available GPUs.

## Run

From the repository root:

```bash
GPUS="2 3" bash App/run_parallel_gpus.sh
```

Results are written to `App/results/one_sided_matrix/` and `App/results/end_to_end/`. Logs are written to `App/results/logs/`.

To rebuild summary tables from existing JSON files:

```bash
python App/run_one_sided_matrix_eval.py --summarize-only
python App/run_goa_end_to_end.py --summarize-only
```
