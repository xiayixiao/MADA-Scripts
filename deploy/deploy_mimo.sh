#!/usr/bin/env bash
set -Eeuo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd -- "$script_dir/../.." && pwd)"

# ==================== 模型与 GPU 拓扑 ====================
MODEL_PATH="${MODEL_PATH:-$root_dir/models/MiMo-V2.6-Flash-MOPD}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DP="${DP:-1}"
TP="${TP:-8}"
# vLLM 在启用专家并行时，EP 规模由 DP × TP 决定。
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ && "$TP" =~ ^[1-9][0-9]*$ && "$DP" =~ ^[1-9][0-9]*$ ]] ||
  { echo 'GPUS 须为逗号分隔的 GPU 编号，TP/DP 须为正整数' >&2; exit 2; }
IFS=, read -ra devices <<< "$GPUS"
available="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)"
declare -A seen=()
for device in "${devices[@]}"; do
  if [[ -v "seen[$device]" ]] || ! grep -Fxq "$device" <<< "$available"; then
    echo "GPU $device 重复或不可用" >&2; exit 2
  fi
  seen[$device]=1
done
(( ${#devices[@]} == TP * DP )) || { echo 'GPU 数量须等于 DP × TP' >&2; exit 2; }

# ==================== DFlash 与标准拒绝采样 ====================
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-$MODEL_PATH/dflash}"
for path in "$MODEL_PATH" "$DRAFT_MODEL_PATH"; do
  [[ -r "$path/config.json" ]] || { echo "无法读取 $path/config.json" >&2; exit 2; }
done
spec_config="$(python3 -c 'import json, sys
print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=7,
                      rejection_sample_method="standard")))' "$DRAFT_MODEL_PATH")"

# ==================== 调度、显存、前缀缓存 ====================
MAX_MODEL_LEN="${MAX_MODEL_LEN:-500000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"

# ==================== OpenAI 兼容 API ====================
export CUDA_VISIBLE_DEVICES="$GPUS"
export VLLM_USE_RUST_FRONTEND=0
cmd=(vllm serve "$MODEL_PATH"
  --host "${HOST:-127.0.0.1}" --port "${PORT:-19000}"
  --served-model-name "${SERVED_MODEL_NAME:-MiMo-V2.6-Flash-MOPD}"
  --data-parallel-size "$DP" --tensor-parallel-size "$TP"
  --enable-expert-parallel --no-enable-eplb
  --enable-prefix-caching --speculative-config "$spec_config"
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --trust-remote-code --generation-config vllm
  --reasoning-parser mimo --tool-call-parser mimo --enable-auto-tool-choice)
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p -- "$script_dir/logs"
  log_file="$(mktemp "$script_dir/logs/vllm-mimo-XXXXXX.log")"
  echo "vLLM 日志：$log_file" >&2
  exec > >(tee -a -- "$log_file") 2>&1
fi
printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${cmd[@]}"; printf '\n'
[[ "${DRY_RUN:-0}" == 1 ]] || exec "${cmd[@]}"
