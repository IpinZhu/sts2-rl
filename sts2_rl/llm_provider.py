"""LLM 决策 provider —— 纯 HTTP 脚本，兼容任意 Anthropic / OpenAI 兼容的第三方端点。

不依赖 anthropic / openai SDK，直接用 requests 发 HTTP，可自由指定 base_url，
适合各类 Claude / OpenAI 中转站或自建兼容端点（如火山方舟 Ark、各类聚合站）。

配置（环境变量；也可在 make_provider 时传参覆盖）：
  STS2_LLM_PROVIDER   claude / openai（默认 claude）
  STS2_LLM_BASE_URL   第三方端点 base url
                      claude 默认 https://api.anthropic.com
                      openai 默认 https://api.openai.com
                      （末尾是否带 /v1、/v3 等 version 段均可，脚本自动处理）
  STS2_LLM_API_KEY    API key（回退到 ANTHROPIC_API_KEY / OPENAI_API_KEY）
  STS2_LLM_MODEL      模型名（claude 默认 claude-sonnet-4-5，openai 默认 gpt-5）
  STS2_LLM_TIMEOUT    请求超时秒（默认 60）

接口：
  provider = make_provider()
  provider = make_provider(base_url=..., api_key=..., model=..., max_tokens=4096)
  idx, reasoning = provider.choose(prompt, n_legal)   # 返回 (下标, 模型思考文本)

回复解析：要求模型先写一句理由、最后一行写整数下标。取文本里最后一个落在
[0, n_legal) 的整数作为答案（理由里提到的数字通常在答案之前）。推理模型若返回
message.reasoning_content，优先显示它（更完整的思考），否则显示 content（含理由）。
"""

from __future__ import annotations

import os
import re

import requests


class LLMProvider:
    name = "base"

    def choose(self, prompt: str, n_legal: int) -> tuple[int, str]:  # noqa: D401
        raise NotImplementedError


def _extract_index(text: str, n_legal: int) -> int | None:
    """取文本里最后一个落在 [0, n_legal) 的整数（理由在前、答案在后）。"""
    matches = list(re.finditer(r"-?\d+", text or ""))
    for m in reversed(matches):
        v = int(m.group())
        if 0 <= v < n_legal:
            return v
    return None


def _join_base(base: str, path: str) -> str:
    """拼接 base_url + version 段 + path。/v1 /v2 /v3 结尾则不重复加。"""
    base = (base or "").rstrip("/")
    if re.search(r"/v\d+$", base):
        return base + path
    return base + "/v1" + path


_CLAUDE_SYS = (
    "You are an expert Slay the Spire 2 player. Given the current game state and a numbered "
    "list of legal actions, pick the single best action. Think briefly about HP, block, "
    "enemy intents, card efficiency, and long-term value. First write ONE short sentence "
    "(Chinese) explaining your choice, then on a NEW final line write ONLY the integer index "
    "of the chosen action."
)

_OPENAI_SYS = (
    "You are an expert Slay the Spire 2 player. Pick the single best legal action. "
    "First write ONE short sentence (Chinese) explaining your choice (HP/enemy intent/card value), "
    "then on a NEW final line write ONLY the integer index of the chosen action."
)


class _HTTPProvider(LLMProvider):
    """公共：持有 session、重试逻辑、key 校验。"""

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, max_tokens: int = 2048,
                 timeout: float | None = None, retries: int = 3):
        self.base_url = base_url or self._default_base_url()
        self.api_key = api_key or os.environ.get("STS2_LLM_API_KEY") or self._fallback_key()
        if not self.api_key:
            raise RuntimeError(self._missing_key_msg())
        self.model = model or os.environ.get("STS2_LLM_MODEL", self._default_model())
        self.max_tokens = max_tokens
        self.timeout = timeout or float(os.environ.get("STS2_LLM_TIMEOUT", "60"))
        self.retries = retries
        self._session = requests.Session()

    # 子类覆盖
    def _default_base_url(self) -> str: return ""
    def _default_model(self) -> str: return ""
    def _fallback_key_env(self) -> str: return ""
    def _missing_key_msg(self) -> str: return "缺少 API key"
    def _endpoint_path(self) -> str: return ""

    def _fallback_key(self) -> str | None:
        env = self._fallback_key_env()
        return os.environ.get(env) if env else None

    def _post(self, body: dict) -> tuple[int, dict | None, str]:
        """返回 (http_status, parsed_json_or_None, raw_text)。"""
        url = _join_base(self.base_url, self._endpoint_path())
        resp = self._session.post(url, headers=self._headers(), json=body, timeout=self.timeout)
        raw = resp.text
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} @ {url}: {raw[:300]}")
        try:
            data = resp.json()
        except ValueError:
            data = None
        return resp.status_code, data, raw

    def _headers(self) -> dict:
        raise NotImplementedError


class ClaudeProvider(_HTTPProvider):
    """Anthropic Messages API（POST /v1/messages）。兼容任何 Anthropic 兼容端点。"""

    name = "claude"

    def _default_base_url(self): return "https://api.anthropic.com"
    def _default_model(self): return "claude-sonnet-4-5"
    def _fallback_key_env(self): return "ANTHROPIC_API_KEY"
    def _missing_key_msg(self):
        return "缺少 API key：设 STS2_LLM_API_KEY 或 ANTHROPIC_API_KEY 环境变量。"
    def _endpoint_path(self): return "/messages"
    def _headers(self):
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                "content-type": "application/json"}

    def _parse_text(self, data: dict) -> str:
        text = ""
        for block in data.get("content", []) or []:
            if block.get("type") == "text":
                text += block.get("text", "")
        return text

    def choose(self, prompt: str, n_legal: int) -> tuple[int, str]:
        last_err = None
        for attempt in range(self.retries):
            try:
                if attempt == 0:
                    messages = [{"role": "user", "content": prompt}]
                else:
                    messages = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "（上一次回复无法解析）"},
                        {"role": "user", "content": f"请在最后一行只回复一个 0 到 {n_legal - 1} 的整数。"},
                    ]
                body = {"model": self.model, "max_tokens": self.max_tokens,
                        "system": _CLAUDE_SYS, "messages": messages}
                status, data, raw = self._post(body)
                if data is None:
                    last_err = f"响应不是 JSON (status={status}): {raw[:200]}"
                    continue
                if "choices" in data and "content" not in data:
                    last_err = (f"响应是 OpenAI 格式(含 choices)，但你用的是 claude provider。"
                                f"该端点很可能要 --provider openai。raw: {raw[:200]}")
                    continue
                stop = data.get("stop_reason")
                text = self._parse_text(data)
                if stop == "max_tokens" and not text.strip():
                    last_err = (f"回复被 max_tokens={self.max_tokens} 截断(stop_reason=max_tokens)，"
                                f"模型没输出完整答案。用 --max-tokens 调大。raw: {raw[:200]}")
                    continue
                idx = _extract_index(text, n_legal)
                if idx is not None:
                    return idx, text
                last_err = f"无法解析回复: {text!r} (raw: {raw[:200]})"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
        raise RuntimeError(f"Claude provider {self.retries} 次重试后仍失败: {last_err}")


class OpenAIProvider(_HTTPProvider):
    """OpenAI Chat Completions（POST /v1/chat/completions）。兼容任何 OpenAI 兼容端点
    （含火山方舟 Ark、各类聚合中转）。推理模型的思考读 message.reasoning_content。"""

    name = "openai"

    def _default_base_url(self): return "https://api.openai.com"
    def _default_model(self): return "gpt-5"
    def _fallback_key_env(self): return "OPENAI_API_KEY"
    def _missing_key_msg(self):
        return "缺少 API key：设 STS2_LLM_API_KEY 或 OPENAI_API_KEY 环境变量。"
    def _endpoint_path(self): return "/chat/completions"
    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"}

    def _parse_fields(self, data: dict) -> tuple[str, str, str]:
        """返回 (content, reasoning_content, finish_reason)。"""
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        finish = choice.get("finish_reason") or ""
        return content, reasoning, finish

    def choose(self, prompt: str, n_legal: int) -> tuple[int, str]:
        last_err = None
        for attempt in range(self.retries):
            try:
                messages = [{"role": "system", "content": _OPENAI_SYS},
                            {"role": "user", "content": prompt}]
                body = {"model": self.model, "max_tokens": self.max_tokens, "messages": messages}
                status, data, raw = self._post(body)
                if data is None:
                    last_err = f"响应不是 JSON (status={status}): {raw[:200]}"
                    continue
                if "content" in data and "choices" not in data and isinstance(data.get("content"), list):
                    last_err = (f"响应是 Anthropic 格式(含 content)，但你用的是 openai provider。"
                                f"该端点可能要 --provider claude。raw: {raw[:200]}")
                    continue
                content, reasoning, finish = self._parse_fields(data)
                # 先从最终答案 content 解析；找不到再从思考 reasoning_content 兜底
                idx = _extract_index(content, n_legal)
                if idx is None:
                    idx = _extract_index(reasoning, n_legal)
                if idx is not None:
                    # 显示文本：推理模型优先 reasoning_content，否则用含理由的 content
                    return idx, (reasoning or content)
                if finish == "length" and not content.strip():
                    last_err = (f"回复被 max_tokens={self.max_tokens} 截断(finish_reason=length)，"
                                f"推理模型把预算用在了思考上没出答案。用 --max-tokens 调大"
                                f"（如 --max-tokens 4096）。raw: {raw[:200]}")
                else:
                    last_err = f"无法解析回复: content={content!r} reasoning={reasoning[:120]!r} (raw: {raw[:200]})"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
        raise RuntimeError(f"OpenAI provider {self.retries} 次重试后仍失败: {last_err}")


def make_provider(name: str | None = None, *, base_url: str | None = None,
                  api_key: str | None = None, model: str | None = None,
                  **kw) -> LLMProvider:
    """按 name 构造 provider；base_url/api_key/model 优先用参数，其次环境变量。"""
    name = (name or os.environ.get("STS2_LLM_PROVIDER") or "claude").lower()
    common = {}
    if base_url is not None:
        common["base_url"] = base_url
    if api_key is not None:
        common["api_key"] = api_key
    if model is not None:
        common["model"] = model
    common.update(kw)
    if name == "claude":
        return ClaudeProvider(**common)
    if name == "openai":
        return OpenAIProvider(**common)
    raise ValueError(f"未知 provider: {name}（支持 claude / openai）")
