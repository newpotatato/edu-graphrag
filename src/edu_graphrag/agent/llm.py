"""LLM backends behind one small interface.

The agent needs two things from a model: "given the conversation and the tool schemas, answer
or call tools" (`complete`) and "pick one of these labels" (`choose`, used by the router in
multi-agent mode). An OpenAI-compatible HTTP client and an offline keyword planner both
implement them, so the agent loop, the API and the tests do not depend on the backend.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

import httpx

from edu_graphrag.agent.config import AgentSettings

Message = dict[str, Any]
ToolSpec = dict[str, Any]


class LLMError(RuntimeError):
    """The model could not be reached or returned something unusable."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMReply:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()

    def as_message(self) -> Message:
        """The assistant turn as the Chat Completions API expects it back in the history."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return message


class LLM(Protocol):
    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        """Answer (no tool calls) or request tool calls. Empty `tools` forces an answer."""
        ...

    async def choose(self, question: str, options: Mapping[str, str]) -> str:
        """Return one key of `options` (label -> description)."""
        ...


class OpenAICompatibleLLM:
    """Chat Completions with function calling. Works with OpenAI and the many servers that
    implement the same API, so switching provider is `AGENT_LLM_BASE_URL`, not code."""

    def __init__(self, settings: AgentSettings, client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._client = client

    async def _chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {}
        key = self._settings.llm_api_key.get_secret_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = self._settings.llm_base_url.rstrip("/") + "/chat/completions"
        body = {"model": self._settings.llm_model, "temperature": 0, **payload}
        try:
            response = await self._client.post(
                url, json=body, headers=headers, timeout=self._settings.llm_timeout
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"LLM returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM is unreachable: {type(exc).__name__}") from exc
        except ValueError as exc:
            raise LLMError("LLM returned invalid JSON") from exc
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response has no choices") from exc
        if not isinstance(message, dict):
            raise LLMError("LLM response has no message")
        return message

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        payload: dict[str, Any] = {"messages": list(messages)}
        if tools:
            payload["tools"] = [{"type": "function", "function": spec} for spec in tools]
            payload["tool_choice"] = "auto"
        message = await self._chat(payload)
        calls = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = None
            calls.append(
                ToolCall(
                    id=str(raw.get("id") or uuid4().hex),
                    name=str(function.get("name", "")),
                    # A malformed call still gets a tool result: the tool reports bad
                    # arguments and the model can retry, instead of the loop crashing.
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
        return LLMReply(str(message.get("content") or ""), tuple(calls))

    async def choose(self, question: str, options: Mapping[str, str]) -> str:
        listing = "\n".join(f"- {name}: {description}" for name, description in options.items())
        message = await self._chat(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "Classify the request. Reply with exactly one label from "
                        "the list and nothing else.\n" + listing,
                    },
                    {"role": "user", "content": question},
                ]
            }
        )
        text = str(message.get("content") or "").strip().lower()
        for name in options:
            if name in text:
                return name
        return next(iter(options))


# ---------------------------------------------------------------- offline planner

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
TRACE_ID_RE = re.compile(r"\b[0-9a-f]{32}\b", re.I)
_NUMBER_RE = re.compile(r"\b(\d{1,6})\b")
_QUOTED_RE = re.compile(r"[\"«“]([^\"»”]{1,2000})[\"»”]")
_ACTION_WORDS = (
    "отправ",
    "создай",
    "добавь задач",
    "submit",
    "постав",
    "установ",
    "измени",
    "смени",
    "очист",
    "purge",
)
DEFAULT_TASK_TEXT = "linear combination of basis vectors"


def _has(text: str, *words: str) -> bool:
    return any(word in text for word in words)


def is_action_request(question: str) -> bool:
    return _has(question.lower(), *_ACTION_WORDS)


def plan(question: str) -> list[ToolCall]:
    """Keyword rules -> tool calls. Mirrors what a real model is expected to do."""
    q = question.lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    task = UUID_RE.search(q)
    trace_id = TRACE_ID_RE.search(q)
    number = _NUMBER_RE.search(q)
    if q.startswith("promql:"):
        calls.append(("promql", {"query": question.split(":", 1)[1].strip()}))
    elif _has(q, "отправ", "создай задач", "добавь задач", "submit"):
        quoted = _QUOTED_RE.search(question)
        calls.append(("submit_task", {"text": quoted.group(1) if quoted else DEFAULT_TASK_TEXT}))
    elif _has(q, "лимит", "limit") and number and is_action_request(q):
        calls.append(("set_queue_limit", {"max_length": int(number.group(1))}))
    elif "dlq" in q and _has(q, "очист", "purge"):
        calls.append(("purge_dlq", {}))
    elif _has(q, "dlq", "dead letter", "мёртв", "мертв"):
        calls += [("queue_stats", {}), ("peek_dlq", {"count": 5})]
    elif trace_id:
        calls.append(("get_trace", {"trace_id": trace_id.group(0)}))
    elif task:
        calls += [
            ("get_task", {"task_id": task.group(0)}),
            ("search_logs", {"task_id": task.group(0), "minutes": 60}),
        ]
    elif _has(q, "ошиб", "error", "упал", "fail", "исключ"):
        calls.append(("search_logs", {"level": "error", "minutes": 15}))
    elif _has(q, "лог", "log"):
        calls.append(("search_logs", {"minutes": 15}))
    else:
        calls += [("pipeline_overview", {}), ("queue_stats", {})]
    return [ToolCall(f"offline-{i}", name, args) for i, (name, args) in enumerate(calls)]


class OfflineLLM:
    """Deterministic stand-in for a model: keyword rules choose the tools, the answer lists what
    they returned. It is not "intelligent"; it keeps the system demonstrable and testable
    without a key and shows which tool calls a real model is expected to make."""

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        if messages and messages[-1].get("role") == "tool":
            return LLMReply(self._summarize(messages))
        if not tools:
            return LLMReply("Офлайн-режим: без инструментов ответить нечем.")
        question = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        available = {spec["name"] for spec in tools}
        calls = tuple(call for call in plan(question) if call.name in available)
        if not calls:
            return LLMReply(
                "Офлайн-режим: для этого запроса у меня нет подходящего инструмента. "
                "Доступно: " + ", ".join(sorted(available)) + "."
            )
        return LLMReply("", calls)

    async def choose(self, question: str, options: Mapping[str, str]) -> str:
        if is_action_request(question) and "operator" in options:
            return "operator"
        return next((name for name in options if name != "operator"), next(iter(options)))

    @staticmethod
    def _summarize(messages: Sequence[Message]) -> str:
        names: dict[str, str] = {}
        results: list[tuple[str, str]] = []
        for message in messages:
            for call in message.get("tool_calls") or []:
                names[call["id"]] = call["function"]["name"]
            if message.get("role") == "tool":
                name = names.get(message.get("tool_call_id", ""), "tool")
                results.append((name, str(message.get("content", ""))))
        lines = ["Офлайн-режим (без LLM). Что вернули инструменты:"]
        confirm = False
        for name, content in results:
            confirm = confirm or "confirmation_required" in content
            short = content if len(content) <= 1500 else content[:1500] + "…"
            lines.append(f"\n• {name}: {short}")
        if confirm:
            lines.append(
                "\nДействие не выполнено: нужно подтверждение. Повторите запрос с "
                "allow_actions=true (в CLI — флаг --yes)."
            )
        return "\n".join(lines)


def build_llm(settings: AgentSettings, client: httpx.AsyncClient) -> LLM:
    if settings.llm == "openai":
        return OpenAICompatibleLLM(settings, client)
    return OfflineLLM()
