from collections.abc import Mapping, Sequence
from typing import Any

from edu_graphrag.agent.core import Agent, Router, build_assistant
from edu_graphrag.agent.llm import LLMReply, Message, ToolCall, ToolSpec
from tests.unit.agent.helpers import agent_settings, make_toolbox


class ScriptedLLM:
    """Returns prepared replies in order and records what the agent sent."""

    def __init__(self, *replies: LLMReply, route: str = "analyst") -> None:
        self.replies = list(replies)
        self.route = route
        self.options: dict[str, str] = {}
        self.calls: list[tuple[list[Message], list[str]]] = []

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        self.calls.append((list(messages), [t["name"] for t in tools]))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    async def choose(self, question: str, options: Mapping[str, str]) -> str:
        self.options = dict(options)
        return self.route


def tool_reply(name: str, **arguments: Any) -> LLMReply:
    return LLMReply("", (ToolCall(f"id-{name}", name, arguments),))


async def test_agent_calls_tools_and_answers() -> None:
    toolbox, _ = make_toolbox()
    llm = ScriptedLLM(tool_reply("queue_stats"), LLMReply("В очереди 10 задач."))
    history = [{"role": "user", "content": "раньше"}, {"role": "assistant", "content": "ок"}]

    result = await Agent("sre", llm, toolbox).run("сколько задач?", history=history)

    assert result.answer == "В очереди 10 задач."
    assert result.agent == "sre"
    assert [s.name for s in result.steps] == ["queue_stats"]
    assert result.pending_actions == []
    first_messages, first_tools = llm.calls[0]
    assert first_messages[0]["role"] == "system"
    assert first_messages[1:3] == history
    assert "purge_dlq" in first_tools
    second_messages, _ = llm.calls[1]
    assert second_messages[-2]["tool_calls"][0]["function"]["name"] == "queue_stats"
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "id-queue_stats"


async def test_agent_reports_pending_actions() -> None:
    toolbox, fake = make_toolbox()
    llm = ScriptedLLM(tool_reply("purge_dlq"), LLMReply("Подтвердите очистку DLQ."))
    result = await Agent("sre", llm, toolbox).run("очисти dlq")
    assert result.pending_actions == [{"tool": "purge_dlq", "arguments": {}}]
    assert fake.requests == []


async def test_agent_step_limit_forces_final_answer() -> None:
    toolbox, _ = make_toolbox()
    llm = ScriptedLLM(tool_reply("queue_stats"))
    result = await Agent("sre", llm, toolbox, max_steps=2).run("loop")
    assert len(result.steps) == 2
    # The last call carries no tools, so the model has to answer.
    assert llm.calls[-1][1] == []
    assert result.answer == "Достигнут лимит шагов, ответа нет."


async def test_agent_only_sees_its_tools() -> None:
    toolbox, fake = make_toolbox()
    llm = ScriptedLLM(tool_reply("purge_dlq"), LLMReply("нельзя"))
    agent = Agent("analyst", llm, toolbox, tools=["queue_stats"])
    result = await agent.run("очисти", allow_actions=True)
    assert llm.calls[0][1] == ["queue_stats"]
    assert result.steps[0].result == {"error": "unknown tool"}
    assert fake.requests == []


async def test_router_picks_specialist() -> None:
    toolbox, _ = make_toolbox()
    llm = ScriptedLLM(LLMReply("готово"), route="operator")
    analyst = Agent("analyst", llm, toolbox)
    operator = Agent("operator", llm, toolbox)
    router = Router(llm, {"analyst": analyst, "operator": operator})

    assert (await router.run("сделай")).agent == "operator"
    assert set(llm.options) == {"analyst", "operator"}
    llm.route = "nonsense"
    assert (await router.run("сделай")).agent == "analyst"


def test_build_assistant_modes() -> None:
    toolbox, _ = make_toolbox()
    llm = ScriptedLLM(LLMReply(""))
    single = build_assistant(agent_settings(), llm, toolbox)
    assert isinstance(single, Agent)
    assert single.name == "sre"

    multi = build_assistant(agent_settings(mode="multi"), llm, toolbox)
    assert isinstance(multi, Router)
    agents = multi._agents
    assert agents["analyst"]._tools == toolbox.names(actions=False)
    assert agents["operator"]._tools == [
        "submit_task",
        "set_queue_limit",
        "purge_dlq",
        "queue_stats",
        "get_task",
    ]
