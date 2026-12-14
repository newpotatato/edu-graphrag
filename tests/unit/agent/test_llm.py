import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from edu_graphrag.agent.llm import (
    DEFAULT_TASK_TEXT,
    LLMError,
    LLMReply,
    OfflineLLM,
    OpenAICompatibleLLM,
    ToolCall,
    build_llm,
    plan,
)
from tests.unit.agent.helpers import agent_settings

TOOLS: list[dict[str, Any]] = [
    {"name": n, "description": "", "parameters": {}} for n in ("queue_stats", "get_task")
]


def openai(handler: Any, *, key: str = "secret") -> OpenAICompatibleLLM:
    settings = agent_settings(
        llm="openai",
        llm_base_url="http://llm.test/v1/",
        llm_api_key=SecretStr(key),
        llm_model="test-model",
    )
    return OpenAICompatibleLLM(settings, httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def chat(message: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def test_complete_sends_tools_and_parses_calls() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(
            url=str(request.url),
            auth=request.headers.get("authorization"),
            body=json.loads(request.content),
        )
        return chat(
            {
                "content": None,
                "tool_calls": [
                    {"id": "c1", "function": {"name": "queue_stats", "arguments": "{}"}},
                    {"function": {"name": "get_task", "arguments": "not json"}},
                    {"id": "c3", "function": {"name": "get_task", "arguments": "[1]"}},
                ],
            }
        )

    reply = await openai(handler).complete([{"role": "user", "content": "hi"}], TOOLS)

    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["tool_choice"] == "auto"
    assert seen["body"]["tools"][0] == {"type": "function", "function": TOOLS[0]}
    assert reply.content == ""
    assert reply.tool_calls[0] == ToolCall("c1", "queue_stats", {})
    # Malformed arguments become {}: the tool then reports what is missing.
    assert reply.tool_calls[1].name == "get_task"
    assert reply.tool_calls[1].arguments == {}
    assert reply.tool_calls[1].id
    assert reply.tool_calls[2].arguments == {}


async def test_complete_without_tools_and_without_key() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(auth=request.headers.get("authorization"), body=json.loads(request.content))
        return chat({"content": "готово"})

    reply = await openai(handler, key="").complete([{"role": "user", "content": "hi"}], [])

    assert reply == LLMReply("готово")
    assert "tools" not in seen["body"]
    assert seen["auth"] is None


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": "text"}]}),
    ],
)
async def test_complete_errors(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        await openai(lambda _: response).complete([], [])


async def test_unreachable_llm() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="unreachable"):
        await openai(handler).complete([], [])


@pytest.mark.parametrize(("content", "expected"), [("Operator.", "operator"), ("???", "analyst")])
async def test_choose(content: str, expected: str) -> None:
    llm = openai(lambda _: chat({"content": content}))
    assert await llm.choose("q", {"analyst": "read", "operator": "act"}) == expected


def test_as_message() -> None:
    assert LLMReply("hi").as_message() == {"role": "assistant", "content": "hi"}
    message = LLMReply("", (ToolCall("1", "x", {"a": "б"}),)).as_message()
    assert message["tool_calls"][0]["function"] == {"name": "x", "arguments": '{"a": "б"}'}


TASK = "a036b3f2-ec4e-44f0-bfe4-852478b78f3a"
TRACE = "0af7651916cd43dd8448eb211c80319c"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("promql: up", [("promql", {"query": "up"})]),
        ('Отправь задачу "hello"', [("submit_task", {"text": "hello"})]),
        ("отправь задачу", [("submit_task", {"text": DEFAULT_TASK_TEXT})]),
        ("Поставь лимит очереди 50", [("set_queue_limit", {"max_length": 50})]),
        ("Очисти DLQ", [("purge_dlq", {})]),
        ("Что лежит в DLQ?", [("queue_stats", {}), ("peek_dlq", {"count": 5})]),
        (f"разбери трейс {TRACE}", [("get_trace", {"trace_id": TRACE})]),
        (
            f"что с задачей {TASK}",
            [("get_task", {"task_id": TASK}), ("search_logs", {"task_id": TASK, "minutes": 60})],
        ),
        ("какие ошибки были?", [("search_logs", {"level": "error", "minutes": 15})]),
        ("покажи логи", [("search_logs", {"minutes": 15})]),
        ("как нагрузка?", [("pipeline_overview", {}), ("queue_stats", {})]),
    ],
)
def test_plan(question: str, expected: list[tuple[str, dict[str, Any]]]) -> None:
    assert [(c.name, c.arguments) for c in plan(question)] == expected


async def test_offline_calls_tools_then_summarizes() -> None:
    llm = OfflineLLM()
    user = {"role": "user", "content": "что в DLQ?"}

    first = await llm.complete([user], [*TOOLS, {"name": "peek_dlq"}])
    assert [c.name for c in first.tool_calls] == ["queue_stats", "peek_dlq"]

    history = [
        user,
        first.as_message(),
        {"role": "tool", "tool_call_id": "offline-0", "content": '{"messages": 2}'},
        {"role": "tool", "tool_call_id": "offline-1", "content": "x" * 2000},
    ]
    final = await llm.complete(history, TOOLS)
    assert not final.tool_calls
    assert "queue_stats" in final.content
    assert '{"messages": 2}' in final.content
    assert "…" in final.content


async def test_offline_asks_for_confirmation() -> None:
    history = [
        {"role": "user", "content": "очисти dlq"},
        {"role": "tool", "tool_call_id": "x", "content": '{"status": "confirmation_required"}'},
    ]
    final = await OfflineLLM().complete(history, [])
    assert "allow_actions=true" in final.content


async def test_offline_without_suitable_tools() -> None:
    llm = OfflineLLM()
    reply = await llm.complete([{"role": "user", "content": "очисти dlq"}], TOOLS)
    assert not reply.tool_calls
    assert "queue_stats" in reply.content
    reply = await llm.complete([{"role": "user", "content": "привет"}], [])
    assert "без инструментов" in reply.content


async def test_offline_choose() -> None:
    llm = OfflineLLM()
    routes = {"analyst": "", "operator": ""}
    assert await llm.choose("Очисти DLQ", routes) == "operator"
    assert await llm.choose("как дела", routes) == "analyst"
    assert await llm.choose("как дела", {"operator": ""}) == "operator"


async def test_build_llm() -> None:
    async with httpx.AsyncClient() as client:
        assert isinstance(build_llm(agent_settings(), client), OfflineLLM)
        assert isinstance(build_llm(agent_settings(llm="openai"), client), OpenAICompatibleLLM)
