# MADA 模型部署、OpenCode 调用与 AppWorld 评估

在 MADA 容器中运行以下命令。每个新终端先进入项目目录，并将已安装的 Bun 加入 `PATH`。

```bash
cd /host/MADA
export PATH="/host/.local/bin:$PATH"
```

## 1. 模型部署

如果 MiMo 已部署，先查询模型列表。响应中出现 `MiMo-V2.6-Flash-MOPD` 后，可以直接进入第 2 节。

```bash
curl -fsS http://127.0.0.1:19000/v1/models | python3 -m json.tool
```

首次启动服务时，显式指定本机权重目录。脚本默认从 `MADA/models/` 查找权重，当前机器的权重位于 `/host/models/`。

```bash
export MODEL_PATH=/host/models/MiMo-V2.6-Flash-MOPD
DRY_RUN=1 ./scripts/deploy/deploy_mimo.sh   # 检查 GPU 和模型路径，打印 vLLM 启动命令
./scripts/deploy/deploy_mimo.sh              # 在当前终端运行服务
```

部署默认使用 GPU `0,1,2,3,4,5,6,7`、`TP=8`、`DP=1` 和 `MAX_MODEL_LEN=500000`。可通过 `GPUS`、`TP`、`DP` 调整并行配置，选中的 GPU 数量须等于 `TP × DP`。DFlash 草稿模型默认取自 `$MODEL_PATH/dflash`，可用 `DRAFT_MODEL_PATH` 指定其他目录。保持服务运行，在另一个终端调用 OpenCode。启动日志写入 `scripts/deploy/logs/vllm-mimo-*.log`。[部署脚本](deploy/deploy_mimo.sh)

## 2. OpenCode 调用方式

使用 `scripts/deploy/opencode_mimo.sh` 调用当前仓库的 OpenCode。启动器先访问 `$BASE_URL/models`（默认 `BASE_URL=http://127.0.0.1:19000/v1`），再用 Bun 直接执行 `opencode/packages/opencode/src/index.ts`。OpenCode 通过 `POST /v1/chat/completions` 请求模型。改动本地 harness 后，下次调用就会加载新源码。[OpenCode 启动器](deploy/opencode_mimo.sh)

如果部署时改了 `PORT` 或 `SERVED_MODEL_NAME`，在调用端也设置相应值。连接其他地址时，设置包含 `/v1` 的 `BASE_URL`。

**在终端发送题目和追问**

```bash
oc=./scripts/deploy/opencode_mimo.sh
"$oc" run "请记住本轮测试代号 MADA-42。"
"$oc" run --continue "刚才的测试代号是什么？"
```

`--continue` 继续最近的会话。同时进行多个对话时，先运行 `"$oc" session list` 查看 ID，再用 `"$oc" run --session "$sid" "继续上一题"` 指定目标会话，其中 `sid` 是选中的完整 ID。若需要交互界面，直接运行 `"$oc"`。

**在 Python 中通过 `Popen` 进行多轮对话**

每轮启动一个 CLI 进程，调用一次 `communicate(prompt)`。它把题目写入标准输入，然后关闭输入并等待进程退出。第一轮的 JSON 事件带有 OpenCode 创建的 `sessionID`，下一轮通过 `--session` 传回该 ID，即可继续使用先前的对话历史。

```python
import json
import subprocess

launcher = "/host/MADA/scripts/deploy/opencode_mimo.sh"

def ask(prompt, session_id=None):
    cmd = [launcher, "run", "--format", "json"]
    if session_id:
        cmd.extend(["--session", session_id])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    stdout, _ = proc.communicate(prompt)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    if not events:
        raise RuntimeError("OpenCode 未返回会话事件")
    for event in events:
        if event["type"] == "error":
            raise RuntimeError(event["error"])
        if event["type"] == "text":
            print(event["part"]["text"])
    return events[0]["sessionID"]

sid = ask("请记住本轮测试代号 MADA-42。")
ask("刚才的测试代号是什么？", sid)
```

**用 Harness² 逐轮提问**

在 `MADA` 下运行。默认使用 `ask_harness.sh` 的三道题，也可以把每轮问题分别作为一个参数传入。

```bash
./scripts/ask_harness2.sh
./scripts/ask_harness2.sh "请记住代号 MADA-42。" "刚才的代号是什么？"
```

脚本沿用 `BASE_URL`、`PORT` 和 `SERVED_MODEL_NAME`。每个问题单独运行一次 Harness²（`agg`，`k=1`），本轮采用的回答打印后才提交下一问。首轮的 `agg1` 建立主会话。后续每轮的 `base1`、`inv1` 和 `dom1` 各自从主会话分支试答，`agg1` 在主会话里续答。[运行入口](ask_harness2.sh)

启动时显示的运行目录中，`conversation.json` 保存已交付的问答和主会话 ID。`runs/ask-oc-agg1/turn-*/summary.json` 分别记录每轮的试跑和采用结果，各候选的回答及事件保存在 `rollouts/ask-oc-agg1/turn-*/`。[逐问执行与会话续接](ask_harness2.py)

## 3. AppWorld 评估方式

在模型服务运行时执行以下命令。默认评估 dev 集的 Spotify 任务 `6bdbc26_1`，开放 `supervisor` 和 `spotify` 两个应用。脚本使用容器内的 `/opt/mada/appworld/.venv/bin/python` 和 `MADA/appworld/data/` 中的任务数据。[OpenCode 评测脚本](eva/evaluate_opencode.py)

```bash
./scripts/eva/evaluate_opencode.py
```

每次运行评估一道题。可以从 `appworld/data/datasets/<split>.txt` 选择任务，用 `--apps` 指定模型可调用的应用，`supervisor` 始终可用。下面给出了默认任务的显式写法，`--timeout` 的单位为秒。

```bash
./scripts/eva/evaluate_opencode.py --split dev --task-id 6bdbc26_1 \
  --apps spotify --model MiMo-V2.6-Flash-MOPD \
  --base-url http://127.0.0.1:19000/v1 --timeout 900
```

评测脚本向 AppWorld 环境服务发送 `POST /initialize` 获取题目，把题目和提交要求通过 stdin 交给一次 `opencode run`。模型请求工具时，OpenCode 通过本地 `appworld_eval` MCP 子进程调用 AppWorld 应用 API，并把结果带入同一会话的下一轮。题目要求模型通过 `supervisor__complete_task` 提交答案。OpenCode 正常结束后，脚本保存并关闭环境，再由 AppWorld 官方评分器检查保存后的状态。[任务初始化与评分实现](eva/evaluate_codex.py)

运行开始时，终端会打印本次独立的 `outputs/opencode-<任务ID>-<时间戳>-<随机后缀>/` 目录。退出码 `0` 表示通过，`1` 表示评分未通过，`2` 表示配置或执行出错。

| 要查看的内容 | 本次输出目录中的文件 |
| --- | --- |
| 评测状态、通过检查数、工具调用次数 | `result.json` |
| 发给 OpenCode 的完整题目、提交的答案或最终回复 | `prompt.txt`、`answer.txt` |
| 会话 ID、模型步骤、工具调用与返回值 | `opencode.jsonl` |
| 官方逐项评分 | `evaluations/on_only_<任务ID>.json` |
| CLI、AppWorld 服务与评分日志 | `opencode.stderr.log`、`apis.log`、`environment.log`、`evaluation.log` |

本机已完成的这次 MiMo 评测调用了 7 次工具，两项检查均通过。[单题实测结果](../outputs/opencode-6bdbc26_1-20261208T085710Z-53a01e4a35/result.json)

需要对照 Codex 基线时，可在已配置 Codex CLI 的环境中运行 `./scripts/eva/evaluate_codex.py`。它使用 Codex CLI 的模型配置，评估同一道 dev 题并复用相同的 AppWorld 评分流程。

### 用 OpenCode 和 MiMo 评估完整 dev 集

在 `/host/MADA` 下运行以下命令。脚本读取 `appworld/data/datasets/dev.txt`，为每道题启动独立环境，统一开放所有 AppWorld MCP 应用。默认同时运行 4 道题，`--timeout` 控制每道题的 OpenCode 运行时限（秒）。

```bash
./scripts/eva/evaluate_opencode_dev.py --jobs 4 --timeout 900
```

终端会打印本次 `outputs/opencode-dev-*/` 路径。`summary.json` 随任务完成更新，`<task_id>/` 保存会话、答案和官方评分，`logs/<task_id>.log` 保存运行日志。全部任务结束后，汇总给出任务完成率和场景完成率。一个场景的所有变体都通过才计为完成。执行错误单独列为 `error`，计算完成率时计入总数。退出码 `0` 表示全部通过，`1` 表示有评分未通过，`2` 表示有执行错误。

### 用 Harness² 和 MiMo 评估完整 dev 集

在 `/host/MADA` 下运行以下命令。它与 OpenCode 基线读取同一份 dev 清单，使用相同的模型、题目提示、AppWorld MCP 工具和官方评分器。`--jobs 8` 对齐已有的 OpenCode dev 实验。[Harness² 批量评测入口](eva/evaluate_harness2_dev.py)

```bash
./scripts/eva/evaluate_harness2_dev.py --jobs 8 --timeout 900
```

每道题独立运行 Harness² 的一轮并行优化（`agg`，`k=1`）。先执行 `base1`，再根据它的轨迹提出并分别执行 `inv1` 和 `dom1`，最后合成指令并执行 `agg1`。四次执行各有独立的初始 AppWorld 状态和 OpenCode 会话。优化器可以修改 Markdown 指令和技能，答题时只开放 AppWorld MCP。各题独立保存经验，`--timeout` 按每次答题或优化调用计时。官方评分器只检查 `agg1` 保存的状态。[单题实现](eva/evaluate_harness2.py)

批量结果写入 `outputs/harness2-dev-*/summary.json`。每题的 `result.json` 给出采用的候选和官方检查数，`rollouts/<候选>/` 保存该次执行的题目、指令和会话日志，`harness2/` 保存调度记录。优化器回退时，`fallback_stages` 记录对应阶段。若最终候选仍成功完成，就对其保存的状态评分。要单独运行一道题，可执行 `./scripts/eva/evaluate_harness2.py --task-id 6bdbc26_1`。

### 用 Codex 评估完整 dev 集

在 `/host/MADA` 下运行以下命令。Codex 使用本机 CLI 的登录和模型提供方，与 OpenCode 共用 dev 任务清单、AppWorld 工具范围、题目提示和评分流程。`--model` 和 `--reasoning-effort` 均可省略，省略时使用 CLI 配置。

```bash
./scripts/eva/evaluate_codex_dev.py --jobs 8 --timeout 900 --model gpt-6.2-astra --reasoning-effort xhigh
```

本次输出位于 `outputs/codex-dev-*/`。查看 `summary.json` 获取汇总和逐题状态，查看 `<task_id>/codex.jsonl` 回溯 Codex 工具调用。
