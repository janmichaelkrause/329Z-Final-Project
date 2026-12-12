"""Thin chat client over OpenAI-compatible and Anthropic APIs, with tool calling and token counts.

Providers:
    openrouter  OpenRouter via the OpenAI SDK (OPENROUTER_API_KEY). Model names carry a
                provider prefix, e.g. "openai/gpt-6-luna". Reports the real cost of each call.
    openai      OpenAI, or any OpenAI-compatible endpoint set in OPENAI_BASE_URL (OPENAI_API_KEY)
    anthropic   Anthropic API (ANTHROPIC_API_KEY)

Tools are declared once in a neutral format:
    {"name": ..., "description": ..., "parameters": <JSON schema>}
and converted per provider. Agents keep a provider-native message list and use
`assistant_message` / `tool_result_messages` to extend it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    raw: object = field(default=None, repr=False)
    cost: float | None = None  # USD, when the provider reports it (OpenRouter does)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def infer_provider(model: str) -> str:
    """claude-* -> anthropic; "vendor/model" -> openrouter (unless OPENAI_BASE_URL is set); else openai."""
    if model.startswith("claude"):
        return "anthropic"
    if "/" in model and not os.getenv("OPENAI_BASE_URL"):
        return "openrouter"
    return "openai"


class LLMClient:
    def __init__(
        self,
        model: str,
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        extra_params: dict | None = None,
        max_retries: int = 4,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.provider = provider or infer_provider(model)
        # OpenRouter only. Default from WIKIAGENT_REASONING_EFFORT, else "low"; "none" sends no reasoning field.
        effort = None
        if self.provider == "openrouter":
            effort = reasoning_effort or os.getenv("WIKIAGENT_REASONING_EFFORT") or "low"
            effort = None if effort.lower() in ("none", "off") else effort
        self.reasoning_effort = effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_params = extra_params or {}
        self.max_retries = max_retries
        if self.provider == "anthropic":
            import anthropic

            self.client = anthropic.Anthropic()
        elif self.provider == "openai":
            from openai import OpenAI

            self.client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        elif self.provider == "openrouter":
            from openai import OpenAI

            key = os.getenv("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is empty. Paste your key into .env at the repo root.")
            self.client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key, timeout=120)
        else:
            raise ValueError(f"Unknown provider '{self.provider}'")

    # ----------------------------------------------------------------- calls
    def chat(self, system: str, messages: list, tools: list[dict] | None = None) -> LLMResponse:
        for attempt in range(self.max_retries):
            try:
                if self.provider == "anthropic":
                    return self._chat_anthropic(system, messages, tools)
                return self._chat_openai(system, messages, tools)  # also OpenRouter
            except Exception as e:  # rate limits, timeouts, transient 5xx
                if attempt == self.max_retries - 1 or not _retryable(e):
                    raise
                time.sleep(2 ** attempt * 5)
        raise RuntimeError("unreachable")

    def _chat_anthropic(self, system, messages, tools):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools
            ]
        kwargs.update(self.extra_params)
        resp = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls, resp.usage.input_tokens, resp.usage.output_tokens, resp)

    def _chat_openai(self, system, messages, tools):
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
        )
        if self.provider == "openrouter":
            kwargs["max_tokens"] = self.max_tokens
            body = {"usage": {"include": True}}  # puts the call's cost in resp.usage
            if self.reasoning_effort:
                body["reasoning"] = {"effort": self.reasoning_effort}
            kwargs["extra_body"] = body
        else:
            kwargs["max_completion_tokens"] = self.max_tokens
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
                }
                for t in tools
            ]
        kwargs.update(self.extra_params)
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = resp.usage  # occasionally missing from a provider's response; count it as zero then
        cost = getattr(usage, "cost", None)
        return LLMResponse(msg.content or "", calls, getattr(usage, "prompt_tokens", 0) or 0,
                           getattr(usage, "completion_tokens", 0) or 0, resp,
                           cost=float(cost) if cost is not None else None)

    def describe(self) -> dict:
        """Settings worth recording in run configs."""
        return {"model": self.model, "provider": self.provider,
                "reasoning_effort": getattr(self, "reasoning_effort", None)}

    # ------------------------------------------------------- message helpers
    @staticmethod
    def user_message(text: str) -> dict:
        return {"role": "user", "content": text}

    def assistant_message(self, resp: LLMResponse) -> dict:
        if self.provider == "anthropic":
            return {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.raw.content]}
        msg = {"role": "assistant", "content": resp.text or None}
        if resp.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                for c in resp.tool_calls
            ]
        return msg

    def tool_result_messages(self, results: list[tuple[str, str]]) -> list[dict]:
        """results: (tool_call_id, content) pairs, in call order."""
        if self.provider == "anthropic":
            return [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": cid, "content": content} for cid, content in results],
                }
            ]
        return [{"role": "tool", "tool_call_id": cid, "content": content} for cid, content in results]


def _retryable(e: Exception) -> bool:
    name = type(e).__name__
    status = getattr(e, "status_code", None)
    return name in {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError", "OverloadedError"} or (
        status is not None and (status == 429 or status >= 500)
    )
