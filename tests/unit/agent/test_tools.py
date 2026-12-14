import json
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from edu_graphrag.agent.llm import ToolCall
from edu_graphrag.agent.tools import OVERVIEW_QUERIES, ToolOutcome
from tests.unit.agent.helpers import DLQ, NOW, FakeRabbit, make_toolbox, prom_vector, queue

TASK = "a036b3f2-ec4e-44f0-bfe4-852478b78f3a"
TRACE = "0af7651916cd43dd8448eb211c80319c"


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall("1", name, arguments)


def query_of(request: httpx.Request) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlparse(str(request.url)).query).items()}


# ---------------------------------------------------------------- toolbox


async def test_unknown_and_disallowed_tools() -> None:
    toolbox, _ = make_toolbox()
    assert (await toolbox.execute(call("rm_rf"), allow_actions=True)).result == {
        "error": "unknown tool"
    }
    outcome = await toolbox.execute(call("queue_stats"), allow_actions=True, allowed={"promql"})
    assert not outcome.ok


def test_names_and_specs() -> None:
    toolbox, _ = make_toolbox()
    assert toolbox.names(actions=True) == ["submit_task", "set_queue_limit", "purge_dlq"]
    assert "pipeline_overview" in toolbox.names(actions=False)
    assert [s["name"] for s in toolbox.specs({"promql"})] == ["promql"]
    assert len(toolbox.specs()) == len(toolbox.names())


def test_outcome_truncation() -> None:
    outcome = ToolOutcome("x", {}, True, {"text": "a" * 100})
    assert outcome.for_model(1000).startswith('{"text"')
    assert outcome.for_model(20).endswith("…(truncated)")


# ---------------------------------------------------------------- prometheus


async def test_pipeline_overview() -> None:
    answers = {
        OVERVIEW_QUERIES["queue_saturation"]: prom_vector(({}, "0.95")),
        OVERVIEW_QUERIES["dlq_messages"]: prom_vector(({}, "2")),
        OVERVIEW_QUERIES["inference_p95_s"]: prom_vector(({}, "NaN")),
        OVERVIEW_QUERIES["workers_ok_per_s_by_instance"]: prom_vector(
            ({"instance": "w1"}, "10"), ({"instance": "w2"}, "9.5")
        ),
        OVERVIEW_QUERIES["api_503_share"]: httpx.Response(400, json={"error": "bad"}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/query"
        return answers.get(query_of(request)["query"], prom_vector())

    toolbox, _ = make_toolbox(handler)
    outcome = await toolbox.execute(call("pipeline_overview"), allow_actions=False)

    assert outcome.ok
    result = outcome.result
    assert result["queue_saturation"] == 0.95
    assert result["dlq_messages"] == 2.0
    assert result["inference_p95_s"] is None
    assert result["queue_ready"] is None
    assert result["workers_ok_per_s_by_instance"][1] == {"labels": {"instance": "w2"}, "value": 9.5}
    assert result["api_503_share"] == {"error": "ToolError"}
    assert result["alerts"] == ["queue_above_90_percent", "dlq_not_empty"]


async def test_pipeline_overview_without_prometheus() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    toolbox, _ = make_toolbox(handler)
    outcome = await toolbox.execute(call("pipeline_overview"), allow_actions=False)
    assert not outcome.ok
    assert "metrics profile" in outcome.result["error"]


async def test_promql() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if query_of(request)["query"] == "1+1":
            return httpx.Response(
                200, json={"data": {"resultType": "scalar", "result": [NOW, "2"]}}
            )
        return httpx.Response(400, json={"error": "parse error"})

    toolbox, _ = make_toolbox(handler)
    ok = await toolbox.execute(call("promql", query="1+1"), allow_actions=False)
    assert ok.result == {
        "query": "1+1",
        "series": [{"labels": {}, "value": 2.0}],
        "total_series": 1,
    }
    bad = await toolbox.execute(call("promql", query="sum("), allow_actions=False)
    assert bad.result == {"error": "PromQL error: parse error"}
    missing = await toolbox.execute(call("promql"), allow_actions=False)
    assert missing.result == {"error": "query is required"}


# ---------------------------------------------------------------- loki


def loki_answer(*lines: tuple[int, str]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": {
                "result": [
                    {"stream": {}, "values": [[str(ts), line] for ts, line in lines[:1]]},
                    {"stream": {}, "values": [[str(ts), line] for ts, line in lines[1:]]},
                ]
            }
        },
    )


async def test_search_logs_builds_logql_and_parses_lines() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/loki/api/v1/query_range"
        seen.update(query_of(request))
        return loki_answer(
            (1, json.dumps({"event": "old", "logger": "x", "span_id": "s"})),
            (3, json.dumps({"event": "new", "detail": "y" * 400})),
            (2, "plain text"),
            (4, "[1, 2]"),
        )

    toolbox, _ = make_toolbox(handler)
    outcome = await toolbox.execute(
        call(
            "search_logs",
            service="worker",
            level="error",
            task_id=TASK.upper(),
            trace_id=TRACE,
            event="task_failed|dead_letter_.*",
            contains='say "hi"',
            minutes=5,
            limit=4,
        ),
        allow_actions=False,
    )

    assert outcome.ok, outcome.result
    assert seen["query"] == (
        '{service="edu-worker",level=~"error|critical"} |= "say \\"hi\\"" | json | __error__=""'
        f' | task_id="{TASK}" | trace_id="{TRACE}" | event=~"task_failed|dead_letter_.*"'
    )
    assert seen["limit"] == "4"
    assert seen["direction"] == "backward"
    assert int(seen["end"]) - int(seen["start"]) == 5 * 60 * 10**9
    entries = outcome.result["entries"]
    assert [e.get("event", e.get("line")) for e in entries] == ["new", "plain text", "old"]
    assert entries[0]["detail"].endswith("…")
    assert "logger" not in entries[2]
    assert "span_id" not in entries[2]


async def test_search_logs_defaults() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(query_of(request))
        return loki_answer()

    toolbox, _ = make_toolbox(handler)
    outcome = await toolbox.execute(call("search_logs"), allow_actions=False)
    assert outcome.result["count"] == 0
    assert seen["query"] == '{service=~"edu-(api|source|worker|agent)"} | json | __error__=""'
    assert seen["limit"] == "20"


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"service": "db"}, "service must be"),
        ({"level": "fatal"}, "level must be"),
        ({"task_id": 'x"} |= "'}, "task_id must be a UUID"),
        ({"trace_id": "xyz"}, "trace_id must be"),
        ({"event": 'a"b'}, "event must be"),
        ({"contains": "x" * 101}, "contains must be"),
        ({"minutes": 0}, "minutes must be in"),
        ({"limit": "many"}, "limit must be an integer"),
        ({"limit": True}, "limit must be an integer"),
        ({"limit": [1]}, "limit must be an integer"),
    ],
)
async def test_search_logs_validation(arguments: dict[str, Any], error: str) -> None:
    toolbox, _ = make_toolbox()
    outcome = await toolbox.execute(call("search_logs", **arguments), allow_actions=False)
    assert not outcome.ok
    assert outcome.result["error"].startswith(error)


async def test_search_logs_rejected_by_loki() -> None:
    toolbox, _ = make_toolbox(lambda _: httpx.Response(400, text="parse error"))
    outcome = await toolbox.execute(call("search_logs"), allow_actions=False)
    assert outcome.result == {"error": "LogQL error: parse error"}


# ---------------------------------------------------------------- tempo


def otlp_span(name: str, start: int, end: int, **extra: Any) -> dict[str, Any]:
    return {"name": name, "startTimeUnixNano": str(start), "endTimeUnixNano": str(end), **extra}


async def test_get_trace() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/api/traces/{TRACE}"
        resource = {"attributes": [{"key": "service.name", "value": {"stringValue": "edu-worker"}}]}
        return httpx.Response(
            200,
            json={
                "batches": [
                    {
                        "resource": resource,
                        "scopeSpans": [
                            {
                                "spans": [
                                    otlp_span(
                                        "inference",
                                        3_000_000,
                                        203_000_000,
                                        parentSpanId="p",
                                        attributes=[
                                            {"key": "model.version", "value": {"intValue": "4"}},
                                            {"key": "noise", "value": {"stringValue": "n"}},
                                            {"key": "odd", "value": {}},
                                        ],
                                    ),
                                    otlp_span(
                                        "process",
                                        1_000_000,
                                        210_000_000,
                                        status={"code": 2},
                                        events=[{"name": "exception"}],
                                    ),
                                ]
                            }
                        ],
                    },
                    {"resource": {}, "instrumentationLibrarySpans": [{"spans": []}]},
                ]
            },
        )

    toolbox, _ = make_toolbox(handler)
    outcome = await toolbox.execute(call("get_trace", trace_id=TRACE), allow_actions=False)

    result = outcome.result
    assert result["span_count"] == 2
    assert result["total_ms"] == 209.0
    assert result["errors"] == 1
    assert result["services"] == ["edu-worker"]
    process, inference = result["spans"]
    assert process["root"]
    assert process["events"] == ["exception"]
    assert inference["start_offset_ms"] == 2.0
    assert inference["duration_ms"] == 200.0
    assert inference["attributes"] == {"model.version": "4"}


@pytest.mark.parametrize(
    ("response", "arguments", "error"),
    [
        (httpx.Response(404), {"trace_id": TRACE}, "trace not found"),
        (httpx.Response(200, json={"batches": []}), {"trace_id": TRACE}, "trace has no spans"),
        (httpx.Response(404), {}, "trace_id is required"),
        (httpx.Response(404), {"trace_id": "short"}, "trace_id must be"),
    ],
)
async def test_get_trace_errors(
    response: httpx.Response, arguments: dict[str, Any], error: str
) -> None:
    toolbox, _ = make_toolbox(lambda _: response)
    outcome = await toolbox.execute(call("get_trace", **arguments), allow_actions=False)
    assert outcome.result["error"].startswith(error)


# ---------------------------------------------------------------- API and RabbitMQ


async def test_get_task() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/v1/tasks/{TASK}":
            return httpx.Response(200, json={"task_id": TASK, "status": "done"})
        return httpx.Response(404)

    toolbox, _ = make_toolbox(handler)
    done = await toolbox.execute(call("get_task", task_id=TASK), allow_actions=False)
    assert done.result["status"] == "done"
    other = "00000000-0000-0000-0000-000000000000"
    missing = await toolbox.execute(call("get_task", task_id=other), allow_actions=False)
    assert missing.result == {"error": f"task {other} not found"}
    empty = await toolbox.execute(call("get_task"), allow_actions=False)
    assert empty.result == {"error": "task_id is required"}


async def test_api_down_is_reported_not_raised() -> None:
    toolbox, _ = make_toolbox(lambda _: httpx.Response(500))
    outcome = await toolbox.execute(call("get_task", task_id=TASK), allow_actions=False)
    assert outcome.result == {"error": "backend unavailable: HTTPStatusError"}


async def test_queue_stats() -> None:
    toolbox, _ = make_toolbox()
    outcome = await toolbox.execute(call("queue_stats"), allow_actions=False)
    assert outcome.result["queues"]["tasks.dlq"]["messages"] == 2
    assert outcome.result["queues"]["tasks"]["publish_rate"] == 2.5


async def test_rabbit_down() -> None:
    toolbox, _ = make_toolbox(rabbit=FakeRabbit(fail=True))
    outcome = await toolbox.execute(call("queue_stats"), allow_actions=False)
    assert outcome.result == {"error": "backend unavailable: RuntimeError"}


async def test_peek_dlq_returns_metadata_only() -> None:
    dead = [
        {
            "payload": json.dumps({"task_id": TASK, "text": "secret homework"}),
            "payload_bytes": 60,
            "properties": {
                "headers": {
                    "x-first-death-reason": "delivery_limit",
                    "x-first-death-queue": "tasks",
                    "x-death": [{"count": 4, "reason": "delivery_limit", "queue": "tasks"}],
                }
            },
        },
        {"payload": "{broken", "properties": {"correlation_id": "c-1"}},
    ]
    toolbox, fake = make_toolbox(rabbit=FakeRabbit({f"{DLQ}/get": dead}))
    outcome = await toolbox.execute(call("peek_dlq", count=2), allow_actions=False)

    assert fake.requests[0].method == "POST"
    assert fake.requests[0].body == {"count": 2, "ackmode": "ack_requeue_true", "encoding": "auto"}
    first, second = outcome.result["messages"]
    assert first == {
        "task_id": TASK,
        "reason": "delivery_limit",
        "from_queue": "tasks",
        "deaths": 4,
        "payload_bytes": 60,
    }
    assert second["task_id"] == "c-1"
    assert "secret homework" not in json.dumps(outcome.result)


async def test_submit_task() -> None:
    responses = iter(
        [
            httpx.Response(202, json={"task_id": TASK, "status_url": f"/api/v1/tasks/{TASK}"}),
            httpx.Response(503, headers={"Retry-After": "2"}, json={"title": "full"}),
            httpx.Response(201, json={}),
        ]
    )
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return next(responses)

    toolbox, _ = make_toolbox(handler)
    # Submitting is an ordinary client action: no confirmation needed.
    accepted = await toolbox.execute(call("submit_task", text="x"), allow_actions=False)
    assert accepted.result["status_code"] == 202
    shed = await toolbox.execute(call("submit_task", text="x"), allow_actions=False)
    assert shed.result["retry_after"] == "2"
    odd = await toolbox.execute(call("submit_task", text="x"), allow_actions=False)
    assert odd.result == {"error": "unexpected status 201"}
    assert bodies == [{"text": "x"}] * 3


async def test_actions_need_confirmation() -> None:
    toolbox, fake = make_toolbox()
    for name, arguments in (("set_queue_limit", {"max_length": 50}), ("purge_dlq", {})):
        outcome = await toolbox.execute(call(name, **arguments), allow_actions=False)
        assert outcome.needs_confirmation
        assert outcome.result["status"] == "confirmation_required"
    assert fake.requests == []


async def test_set_queue_limit() -> None:
    toolbox, fake = make_toolbox()
    outcome = await toolbox.execute(call("set_queue_limit", max_length=50), allow_actions=True)
    assert outcome.ok
    (request,) = fake.requests
    assert request.method == "PUT"
    assert request.path.startswith("/api/policies/%2F/")
    assert request.body is not None
    assert request.body["definition"]["max-length"] == 50
    assert request.body["definition"]["delivery-limit"] == 3
    too_big = await toolbox.execute(call("set_queue_limit", max_length=10**6), allow_actions=True)
    assert "max_length must be in" in too_big.result["error"]


async def test_purge_dlq() -> None:
    toolbox, fake = make_toolbox(rabbit=FakeRabbit({DLQ: queue(7)}))
    outcome = await toolbox.execute(call("purge_dlq"), allow_actions=True)
    assert outcome.result == {"queue": "tasks.dlq", "purged": True, "messages_before": 7}
    assert (fake.requests[-1].method, fake.requests[-1].path) == ("DELETE", f"{DLQ}/contents")
