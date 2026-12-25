#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TEXT_PYTHON="/home/wpl/anaconda3/envs/game-of-arrows1/bin/python"
VIT_PYTHON="/home/wpl/anaconda3/envs/game-of-arrows2/bin/python"
read -r -a GPU_LIST <<< "${GPUS:-2 3}"
if [[ "${#GPU_LIST[@]}" -ne 2 ]]; then
  echo 'Set GPUS to exactly two GPU IDs, for example GPUS="2 3".' >&2
  exit 2
fi
for executable in "$TEXT_PYTHON" "$VIT_PYTHON"; do
  if [[ ! -x "$executable" ]]; then
    echo "Python executable not found: $executable" >&2
    exit 2
  fi
done

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

OUT_STEP1="$SCRIPT_DIR/results/one_sided_matrix"
OUT_STEP2="$SCRIPT_DIR/results/end_to_end"
LOG_DIR="$SCRIPT_DIR/results/logs"
mkdir -p "$OUT_STEP1" "$OUT_STEP2" "$LOG_DIR"
RUN_STARTED=$(date +%s)

run_architecture() {
  local architecture="$1" gpu="$2" python_bin="$3"
  local log_file="$LOG_DIR/${architecture}_gpu${gpu}.log"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    "$python_bin" -c 'import sys, torch; print("Python:", sys.prefix, "PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), flush=True)'
    echo "[$architecture] Matrix recovery on GPU $gpu"
    "$python_bin" -u "$SCRIPT_DIR/run_one_sided_matrix_eval.py" \
      --root "$REPO_ROOT" --architecture "$architecture" --output-dir "$OUT_STEP1"
    echo "[$architecture] End-to-end recovery and fine-tuning on GPU $gpu"
    case "$architecture" in
      bert)
        "$python_bin" -u "$SCRIPT_DIR/run_goa_end_to_end.py" \
          --root "$REPO_ROOT" --architecture bert --output-dir "$OUT_STEP2" \
          --train-batch-size 32 --eval-batch-size 32 ;;
      gpt2)
        "$python_bin" -u "$SCRIPT_DIR/run_goa_end_to_end.py" \
          --root "$REPO_ROOT" --architecture gpt2 --output-dir "$OUT_STEP2" \
          --train-batch-size 32 --eval-batch-size 32 ;;
      gpt2-xl)
        "$python_bin" -u "$SCRIPT_DIR/run_goa_end_to_end.py" \
          --root "$REPO_ROOT" --architecture gpt2-xl --output-dir "$OUT_STEP2" \
          --train-batch-size 4 --eval-batch-size 4 ;;
      vit)
        "$python_bin" -u "$SCRIPT_DIR/run_goa_end_to_end.py" \
          --root "$REPO_ROOT" --architecture vit --output-dir "$OUT_STEP2" \
          --train-batch-size 32 --eval-batch-size 64 \
          --vit-epochs 10 --vit-lr 1e-3 ;;
    esac
  ) > "$log_file" 2>&1
}

(
  run_architecture bert "${GPU_LIST[0]}" "$TEXT_PYTHON"
  run_architecture gpt2-xl "${GPU_LIST[0]}" "$TEXT_PYTHON"
) &
pid_first=$!
(
  run_architecture gpt2 "${GPU_LIST[1]}" "$TEXT_PYTHON"
  run_architecture vit "${GPU_LIST[1]}" "$VIT_PYTHON"
) &
pid_second=$!

status=0
wait "$pid_first" || status=1
wait "$pid_second" || status=1
if [[ "$status" -ne 0 ]]; then
  echo "An experiment failed; inspect $LOG_DIR/*.log" >&2
  exit 1
fi

"$TEXT_PYTHON" - "$OUT_STEP1" "$OUT_STEP2" "$RUN_STARTED" <<'PY'
import json
import pathlib
import sys

expected = {
    *(('bert', task) for task in ('mnli', 'qqp', 'sst2', 'qnli')),
    *(('gpt2', task) for task in ('mnli', 'qqp', 'sst2', 'qnli')),
    ('gpt2-xl', 'sst2'),
    *(('vit', task) for task in ('cifar_10', 'cifar_100', 'food101')),
}
started = int(sys.argv[3])
for root in map(pathlib.Path, sys.argv[1:3]):
    found = set()
    for path in root.glob('*.json'):
        if path.name == 'summary.json':
            continue
        if path.stat().st_mtime < started:
            continue
        result = json.loads(path.read_text())
        found.add((result['architecture'], result['dataset']))
    missing = expected - found
    if missing:
        raise SystemExit(f'{root}: missing experiments {sorted(missing)}')
    print(f'{root}: all {len(expected)} experiments completed')
PY

"$TEXT_PYTHON" "$SCRIPT_DIR/run_one_sided_matrix_eval.py" \
  --root "$REPO_ROOT" --output-dir "$OUT_STEP1" --summarize-only
"$TEXT_PYTHON" "$SCRIPT_DIR/run_goa_end_to_end.py" \
  --root "$REPO_ROOT" --output-dir "$OUT_STEP2" --summarize-only
