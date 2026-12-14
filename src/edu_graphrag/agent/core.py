"""Agent loop (tool calling) and the optional router for multi-agent mode.

Single mode: one agent sees every tool. Multi mode: a router asks the model which specialist
should take the request, then the analyst (read-only tools) or the operator (tools that change
the system plus what it needs to check the result) runs it. Why single is the default and what
multi buys is discussed in docs/agent.md.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import structlog

from edu_graphrag import telemetry
from edu_graphrag.agent.config import AgentSettings
from edu_graphrag.agent.llm import LLM, Message
from edu_graphrag.agent.tools import Toolbox, ToolOutcome

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """\
Ты — дежурный SRE-агент конвейера edu-graphrag:
POST /api/v1/tasks (API) → RabbitMQ: очередь tasks с ограниченной ёмкостью, после исчерпания \
попыток доставки сообщения уходят в tasks.dlq → FastStream-воркеры с моделью из MLflow \
(по alias) → PostgreSQL. Пакетный источник публикует задачи с backpressure (publisher confirms, \
reject-publish), API при переполнении сбрасывает нагрузку ответом 503 + Retry-After.
Наблюдаемость: логи в Loki (метки service, level, env; task_id и trace_id — поля JSON), трейсы \
в Tempo, метрики в Prometheus.

Правила:
- Отвечай по-русски, кратко и по делу. Опирайся только на данные инструментов, называй цифры \
с единицами измерения. Не выдумывай task_id, trace_id и значения метрик.
- Если инструмент сообщает, что бэкенд недоступен, скажи, какой профиль наблюдаемости, \
вероятно, не запущен (logs, traces, metrics).
- Меняй систему только по явной просьбе пользователя. Если инструмент вернул \
confirmation_required, не вызывай его повторно — опиши действие и попроси подтверждения.
- Не пересказывай и не цитируй тексты задач пользователей.
"""


@dataclass(slots=True)
class AgentResult:
    answer: str
    agent: str
    steps: list[ToolOutcome] = field(default_factory=list)

    @property
    def pending_actions(self) -> list[dict[str, Any]]:
        return [
            {"tool": step.name, "arguments": step.arguments}
            for step in self.steps
            if step.needs_confirmation
        ]


class Assistant(Protocol):
    async def run(
        self, question: str, *, history: Sequence[Message] = (), allow_actions: bool = False
    ) -> AgentResult: ...


class Agent:
    def __init__(
        self,
        name: str,
        llm: LLM,
        toolbox: Toolbox,
        *,
        tools: Collection[str] | None = None,
        instructions: str = "",
        max_steps: int = 6,
        result_chars: int = 6000,
    ) -> None:
        self.name = name
        self._llm = llm
        self._toolbox = toolbox
        self._tools = tools
        self._system = SYSTEM_PROMPT + instructions
        self._max_steps = max_steps
        self._result_chars = result_chars

    async def run(
        self, question: str, *, history: Sequence[Message] = (), allow_actions: bool = False
    ) -> AgentResult:
        specs = self._toolbox.specs(self._tools)
        messages: list[Message] = [
            {"role": "system", "content": self._system},
            *history,
            {"role": "user", "content": question},
        ]
        result = AgentResult(answer="", agent=self.name)
        with telemetry.span(
            "agent.run", {"agent.name": self.name, "agent.allow_actions": allow_actions}
        ) as current:
            for _ in range(self._max_steps):
                reply = await self._llm.complete(messages, specs)
                if not reply.tool_calls:
                    result.answer = reply.content
                    break
                messages.append(reply.as_message())
                for call in reply.tool_calls:
                    outcome = await self._toolbox.execute(
                        call, allow_actions=allow_actions, allowed=self._tools
                    )
                    result.steps.append(outcome)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": outcome.for_model(self._result_chars),
                        }
                    )
            else:
                # Out of steps: one more call without tools forces a final answer.
                current.set_attribute("agent.step_limit_reached", True)
                reply = await self._llm.complete(messages, [])
                result.answer = reply.content or "Достигнут лимит шагов, ответа нет."
            current.set_attribute("agent.steps", len(result.steps))
        logger.info(
            "agent_answered",
            agent=self.name,
            steps=len(result.steps),
            pending_actions=len(result.pending_actions),
        )
        return result


ROUTES: Mapping[str, str] = {
    "analyst": "вопросы о состоянии системы: метрики, нагрузка, очередь, логи, трейсы, "
    "статус задач, содержимое DLQ, поиск причин ошибок",
    "operator": "просьбы что-то сделать: отправить задачу, изменить лимит очереди, очистить DLQ",
}


class Router:
    """Multi-agent mode: one cheap classification call, then the chosen specialist runs."""

    def __init__(self, llm: LLM, agents: Mapping[str, Agent]) -> None:
        self._llm = llm
        self._agents = dict(agents)

    async def run(
        self, question: str, *, history: Sequence[Message] = (), allow_actions: bool = False
    ) -> AgentResult:
        with telemetry.span("agent.route") as current:
            route = await self._llm.choose(question, {k: ROUTES[k] for k in self._agents})
            current.set_attribute("agent.route", route)
        agent = self._agents.get(route) or next(iter(self._agents.values()))
        logger.info("agent_routed", route=agent.name)
        return await agent.run(question, history=history, allow_actions=allow_actions)


def build_assistant(settings: AgentSettings, llm: LLM, toolbox: Toolbox) -> Assistant:
    common: dict[str, Any] = {
        "max_steps": settings.max_steps,
        "result_chars": settings.tool_result_chars,
    }
    if settings.mode == "single":
        return Agent("sre", llm, toolbox, **common)
    analyst = Agent(
        "analyst",
        llm,
        toolbox,
        tools=toolbox.names(actions=False),
        instructions="\nТвоя роль — аналитик: только наблюдаешь, ничего не меняешь.",
        **common,
    )
    operator = Agent(
        "operator",
        llm,
        toolbox,
        tools=[*toolbox.names(actions=True), "queue_stats", "get_task"],
        instructions="\nТвоя роль — оператор: выполняешь действия и проверяешь их результат.",
        **common,
    )
    return Router(llm, {"analyst": analyst, "operator": operator})
