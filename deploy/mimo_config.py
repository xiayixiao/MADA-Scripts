"""Build the MADA OpenCode provider configuration from the running vLLM service."""

import json
import os
from urllib.error import URLError
from urllib.request import urlopen


def mimo_config(base_url=None, name=None):
    port = os.environ.get("PORT") or "19000"
    url = (base_url or os.environ.get("BASE_URL") or f"http://127.0.0.1:{port}/v1").rstrip("/")
    name = name or os.environ.get("SERVED_MODEL_NAME") or "MiMo-V2.6-Flash-MOPD"
    try:
        with urlopen(f"{url}/models", timeout=15) as response:
            models = json.load(response)["data"]
    except (URLError, TimeoutError, KeyError, ValueError) as exc:
        raise RuntimeError(f"无法从 {url}/models 获取模型列表：{exc}") from exc
    entry = next((item for item in models if item["id"] == name), None)
    if entry is None:
        raise ValueError(f"{url} 未提供模型 {name}")
    context = entry.get("max_model_len")
    if not isinstance(context, int) or context < 2:
        raise ValueError(f"模型 {name} 未返回有效的 max_model_len")
    model_id = f"mada/{name}"
    provider = {
        "name": "MADA vLLM",
        "npm": "@ai-sdk/openai-compatible",
        "options": {"baseURL": url},
        "models": {name: {"name": name, "tool_call": True,
                          "limit": {"context": context, "output": min(16384, context // 2)}}},
    }
    return {"provider": {"mada": provider}, "model": model_id, "small_model": model_id}
