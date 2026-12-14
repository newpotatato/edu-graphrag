"""Fakes for the agent: HTTP backends via httpx.MockTransport, RabbitMQ via a fake transport."""

from collections.abc import Callable
from typing import Any

import httpx
from pydantic import SecretStr

from edu_graphrag.agent.config import AgentSettings
from edu_graphrag.agent.tools import Backends, Toolbox, build_tools
from edu_graphrag.config import PipelineSettings, RabbitSettings
from edu_graphrag.pipeline.admin import ApiRequest, ManagementClient

QUEUE = "/api/queues/%2F/tasks"
DLQ = "/api/queues/%2F/tasks.dlq"
NOW = 1_800_000_000.0


def agent_settings(**overrides: Any) -> AgentSettings:
    values: dict[str, Any] = {
        "llm": "offline",
        "api_url": "http://api.test",
        "prometheus_url": "http://prom.test",
        "loki_url": "http://loki.test",
        "tempo_url": "http://tempo.test",
        "log_level": "INFO",
        "log_json": True,
    }
    return AgentSettings(**(values | overrides))


def queue(messages: int) -> dict[str, Any]:
    return {
        "messages": messages,
        "messages_ready": messages,
        "messages_unacknowledged": 0,
        "consumers": 1,
        "message_stats": {"publish_details": {"rate": 2.5}},
    }


class FakeRabbit:
    """Management API double: answers by path, records every request."""

    def __init__(self, responses: dict[str, Any] | None = None, *, fail: bool = False) -> None:
        self.requests: list[ApiRequest] = []
        self.fail = fail
        self.responses: dict[str, Any] = {
            QUEUE: queue(10),
            DLQ: queue(2),
            "/api/nodes": [{"name": "rabbit@1", "mem_used": 1, "mem_limit": 2, "mem_alarm": False}],
            **(responses or {}),
        }

    def __call__(self, request: ApiRequest) -> Any:
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("management API is down")
        return self.responses.get(request.path)


def management(fake: FakeRabbit) -> ManagementClient:
    return ManagementClient(RabbitSettings(password=SecretStr("pw")), transport=fake)


Handler = Callable[[httpx.Request], httpx.Response]


def not_found(_: httpx.Request) -> httpx.Response:
    return httpx.Response(404)


def make_toolbox(
    handler: Handler = not_found, rabbit: FakeRabbit | None = None
) -> tuple[Toolbox, FakeRabbit]:
    fake = rabbit or FakeRabbit()
    backends = Backends(
        agent_settings(),
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        management(fake),
        PipelineSettings(delivery_limit=3),
        clock=lambda: NOW,
    )
    return Toolbox(build_tools(backends)), fake


def prom_vector(*series: tuple[dict[str, str], str]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [{"metric": m, "value": [NOW, v]} for m, v in series],
            },
        },
    )
