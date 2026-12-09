#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 4 || ( "$1" != grpo && "$1" != bluepen ) ]]; then
    echo "Usage: bash train.sh {bluepen|grpo} {mediq|bookrec|exercisepred} CASES CHECKPOINT_DIR" >&2
    exit 2
fi
export BLUEPEN_TRAIN_METHOD="$1"
: "${SLIME_ROOT:?Set SLIME_ROOT to your Slime checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the Qwen2.5-7B-Instruct checkpoint}"
: "${REF_LOAD:?Set REF_LOAD to its converted Megatron distributed checkpoint}"
: "${BLUEPEN_EXTERNAL_URL:?Set the external chat endpoint URL including /v1}"
: "${BLUEPEN_EXTERNAL_MODEL:?Set the simulator/evaluator model name}"
if [[ -e "$4" ]]; then
    echo "Choose a new checkpoint directory: $4" >&2
    exit 2
fi
# This recipe uses a single Ray node so the driver and workers share these files.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python -m bluepen.training.online.prepare "$2" "$3" > "$work/cases.jsonl"
if [[ "$1" == bluepen ]]; then
    patch_path="$(cd "$(dirname "$0")" && pwd)/slime-metadata.patch"
    git -C "$SLIME_ROOT" apply --reverse --check "$patch_path" || {
        echo "Apply the metadata patch from the online training guide first." >&2
        exit 2
    }
fi
source "${SLIME_ROOT}/scripts/models/qwen2.5-7B.sh"
python - "$work/runtime.json" <<'PY'
import json, os, sys
keys = ("BLUEPEN_TRAIN_METHOD", "BLUEPEN_EXTERNAL_MODEL", "BLUEPEN_EXTERNAL_URL",
        "BLUEPEN_EXTERNAL_KEY", "PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS")
with open(sys.argv[1], "w") as out:
    json.dump({"env_vars": {k: os.environ[k] for k in keys if k in os.environ}}, out)
PY
gpus=${GPUS:-2}
tp=${TP:-1}
cases=${CASES_PER_UPDATE:-8}
samples=${SAMPLES_PER_CASE:-8}
objective=()
if [[ "$1" == bluepen ]]; then
    objective+=(--custom-reward-post-process-path bluepen.training.online.objective.normalize
        --loss-type custom_loss --custom-loss-function-path bluepen.training.online.objective.loss)
fi
ray job submit --address "${RAY_JOB_ADDRESS:-http://127.0.0.1:8265}" \
    --runtime-env "$work/runtime.json" -- python "$SLIME_ROOT/train.py" \
    "${MODEL_ARGS[@]}" \
    --actor-num-nodes 1 --actor-num-gpus-per-node "$gpus" --rollout-num-gpus "$gpus" --colocate \
    --hf-checkpoint "$HF_CHECKPOINT" --ref-load "$REF_LOAD" --save "$(python -c 'import os,sys;print(os.path.abspath(sys.argv[1]))' "$4")" \
    --save-interval "${SAVE_INTERVAL:-5}" --num-rollout "${UPDATES:-100}" \
    --prompt-data "$work/cases.jsonl" --input-key prompt --label-key label --metadata-key metadata --rollout-shuffle \
    --custom-generate-function-path bluepen.training.online.rollout.generate \
    --custom-rm-path bluepen.training.online.rollout.reward \
    --rollout-batch-size "$cases" --n-samples-per-prompt "$samples" --global-batch-size "$((cases * samples))" \
    --num-steps-per-rollout 1 --rollout-temperature 0.7 --rollout-seed 1234 --rollout-max-response-len 4096 \
    --tensor-model-parallel-size "$tp" --context-parallel-size 1 --rollout-num-gpus-per-engine "$tp" \
    --sglang-mem-fraction-static 0.7 --sglang-server-concurrency 16 \
    --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-8192}" \
    --attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 \
    --attention-backend flash --accumulate-allreduce-grads-in-fp32 \
    --optimizer adam --lr 5e-7 --lr-decay-style constant --weight-decay 0 --adam-beta1 0.9 --adam-beta2 0.95 \
    --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.001 --kl-loss-type low_var_kl \
    --entropy-coef 0.0001 --eps-clip 0.2 --eps-clip-high 0.2 "${objective[@]}"
