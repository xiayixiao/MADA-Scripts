#!/usr/bin/env bash
set -Eeuo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pkg="${MADA_OPENCODE_ROOT:-$script_dir/../../opencode}/packages/opencode"
base_url="${BASE_URL:-http://127.0.0.1:${PORT:-19000}/v1}"
model="${SERVED_MODEL_NAME:-MiMo-V2.6-Flash-MOPD}"
bun_bin="${BUN_BIN:-$(command -v bun || true)}"
if [[ -z "$bun_bin" ]]; then
  bun_bin="$HOME/.bun/bin/bun"
  [[ -x "$bun_bin" ]] || bun_bin="$HOME/.local/bin/bun"
fi
[[ -x "$bun_bin" ]] || { echo "请安装 Bun 1.3.11 或设置 BUN_BIN" >&2; exit 1; }
[[ -d "$pkg/node_modules/@opentui/solid" ]] || {
  echo "请在 MADA/opencode 下运行 bun install --no-save --filter './packages/opencode'" >&2
  exit 1
}
export PATH="$(dirname -- "$bun_bin"):$PATH"

# 从服务发现上下文长度，同时确认客户端请求的模型已加载。
models="$(curl --fail --silent --show-error --connect-timeout 4 --max-time 15 "${base_url%/}/models")"
config="$(python3 -c 'import json, sys
url, name = sys.argv[1:]
models = json.load(sys.stdin)["data"]
entry = next((item for item in models if item["id"] == name), None)
if entry is None:
    sys.exit(f"服务未加载模型 {name}")
context = entry["max_model_len"]
model_id = "mada/" + name
provider = {
    "npm": "@ai-sdk/openai-compatible",
    "name": "MADA vLLM",
    "options": {"baseURL": url.rstrip("/")},
    "models": {name: {"name": name, "tool_call": True,
                      "limit": {"context": context, "output": min(16384, context // 2)}}},
}
print(json.dumps({"provider": {"mada": provider}, "model": model_id, "small_model": model_id}))
' "$base_url" "$model" <<< "$models")"
export OPENCODE_CONFIG_CONTENT="$config"
export OPENCODE_DISABLE_MODELS_FETCH="${OPENCODE_DISABLE_MODELS_FETCH:-1}"
# 使用仓库内的 TUI 预加载器，工作目录保留为调用者的目录。
preload="$(cd "$pkg" && "$bun_bin" -p 'Bun.resolveSync("@opentui/solid/preload", process.cwd())')"
exec "$bun_bin" run --conditions=browser --preload "$preload" "$pkg/src/index.ts" "$@"
