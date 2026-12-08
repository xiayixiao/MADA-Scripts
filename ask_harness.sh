#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher="$script_dir/deploy/opencode_mimo.sh"
export PATH="$PATH:$script_dir/../../.local/bin"

questions=(
  '你是什么harness框架'
  '你是什么模型驱动的'
  '请介绍什么是harness'
)

# 每次运行独立保存第一轮的 ID，并发执行脚本也能各自续接自己的会话。
session_file="$(mktemp)"
trap 'rm -- "$session_file"' EXIT

for question in "${questions[@]}"; do
  args=(run --format json)
  if [[ -s "$session_file" ]]; then
    args+=(--session "$(<"$session_file")")
  fi

  printf '\n提问：%s\n' "$question"
  "$launcher" "${args[@]}" <<< "$question" | python3 -c '
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
session_id = path.read_text().strip()
answered = False
for line in sys.stdin:
    if not line.strip():
        continue
    event = json.loads(line)
    if event["type"] == "error":
        sys.exit("OpenCode 返回错误：" + str(event["error"]))
    if not session_id:
        session_id = event["sessionID"]
        path.write_text(session_id)
        print(f"会话 ID：{session_id}", flush=True)
    elif event["sessionID"] != session_id:
        sys.exit("OpenCode 返回的 sessionID 与第一轮不一致")
    if event["type"] == "text" and event["part"]["text"].strip():
        print(event["part"]["text"], flush=True)
        answered = True
if not answered:
    sys.exit("本轮未收到模型的文本回答")
' "$session_file"
done
