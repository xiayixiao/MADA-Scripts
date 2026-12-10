#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$script_dir/../harness2/.venv/bin/python"
[[ -x "$python" ]] || { echo "未找到 Harness² 虚拟环境：$python" >&2; exit 1; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  printf '用法：%s [--] [问题 ...]\n逐问运行 Harness²，默认使用 ask_harness.sh 的三道题。\n' "${0##*/}"
  exit 0
fi
if [[ ${1:-} == -- ]]; then
  shift
fi
if (( $# == 0 )); then
  set -- '你是什么harness框架' '你是什么模型驱动的' '请介绍什么是harness'
fi
for question in "$@"; do
  [[ "$question" =~ [^[:space:]] ]] || { echo "问题不能为空" >&2; exit 2; }
done

run_dir="$("$python" -c 'import tempfile
from harness2.config import RUNS
RUNS.mkdir(parents=True, exist_ok=True)
print(tempfile.mkdtemp(prefix="ask-", dir=RUNS))')"
printf '运行目录：%s\n' "$run_dir" >&2
for question in "$@"; do
  "$python" -u "$script_dir/ask_harness2.py" --run-dir "$run_dir" -- "$question"
done
