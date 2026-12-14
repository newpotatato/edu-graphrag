"""Tools the agent may call.

Each tool is a thin, validated wrapper over an interface the pipeline already has: Prometheus,
Loki, Tempo, the RabbitMQ Management API and our own HTTP API. The model never gets a generic
"HTTP request" or "shell" tool: it can do only what is listed here, and every argument is
checked by the tool before anything is sent anywhere (no PromQL/LogQL injection through
`task_id`, bounded time ranges and result sizes).

Read tools only observe. Tools with `confirm=True` change the system and run only when the
request carries explicit consent (`allow_actions`); otherwise they return
`confirmation_required` and the agent has to ask the user first.
"""

import asyncio
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx
import structlog

from edu_graphrag import telemetry
from edu_graphrag.agent.config import AgentSettings
from edu_graphrag.agent.llm import UUID_RE, ToolCall, ToolSpec
from edu_graphrag.config import PipelineSettings
from edu_graphrag.pipeline.admin import ApiRequest, ManagementClient
from edu_graphrag.pipeline.topology import DEAD_LETTER_QUEUE

logger = structlog.get_logger(__name__)

Args = dict[str, Any]
Handler = Callable[[Args], Awaitable[Any]]


class ToolError(ValueError):
    """Bad arguments or an answer the tool cannot use; the message goes back to the model."""


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    # Changes the state of the system.
    action: bool = False
    # Needs the user's explicit consent (`allow_actions`) before it runs.
    confirm: bool = False

    def spec(self) -> ToolSpec:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass(slots=True)
class ToolOutcome:
    name: str
    arguments: Args
    ok: bool
    result: Any
    duration_ms: float = 0.0
    needs_confirmation: bool = False

    def for_model(self, limit: int) -> str:
        text = json.dumps(self.result, ensure_ascii=False, default=str)
        return text if len(text) <= limit else text[:limit] + "…(truncated)"


@dataclass(slots=True)
class Toolbox:
    tools: Sequence[Tool]
    _by_name: dict[str, Tool] = field(init=False)

    def __post_init__(self) -> None:
        self._by_name = {tool.name: tool for tool in self.tools}

    def names(self, *, actions: bool | None = None) -> list[str]:
        return [t.name for t in self.tools if actions is None or t.action == actions]

    def specs(self, allowed: Collection[str] | None = None) -> list[ToolSpec]:
        return [t.spec() for t in self.tools if allowed is None or t.name in allowed]

    async def execute(
        self, call: ToolCall, *, allow_actions: bool, allowed: Collection[str] | None = None
    ) -> ToolOutcome:
        tool = self._by_name.get(call.name)
        if tool is None or (allowed is not None and call.name not in allowed):
            return ToolOutcome(call.name, call.arguments, False, {"error": "unknown tool"})
        if tool.confirm and not allow_actions:
            logger.info("agent_action_needs_confirmation", tool=tool.name)
            return ToolOutcome(
                tool.name,
                call.arguments,
                ok=False,
                needs_confirmation=True,
                result={
                    "status": "confirmation_required",
                    "tool": tool.name,
                    "arguments": call.arguments,
                    "message": "Not executed. Ask the user to confirm this action explicitly.",
                },
            )
        started = time.perf_counter()
        outcome = "ok"
        with telemetry.span(
            "agent.tool", {"agent.tool": tool.name, "agent.tool.action": tool.action}
        ) as current:
            try:
                result = await tool.handler(call.arguments)
            except ToolError as exc:
                outcome, result = "bad_request", {"error": str(exc)}
                telemetry.failure(current, reason=outcome)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                # Backends are optional profiles: a stopped Loki is an answer, not a crash.
                outcome = "backend_error"
                result = {"error": f"backend unavailable: {type(exc).__name__}"}
                telemetry.failure(current, exc, reason=outcome)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        telemetry.count("edu_agent_tool_calls", 1, {"tool": tool.name, "outcome": outcome})
        # Argument values are not logged: they may contain the text of a task.
        logger.info(
            "agent_tool_called",
            tool=tool.name,
            outcome=outcome,
            argument_keys=sorted(call.arguments),
            duration_ms=duration_ms,
        )
        return ToolOutcome(tool.name, call.arguments, outcome == "ok", result, duration_ms)


# ---------------------------------------------------------------- argument helpers


def _int(args: Args, key: str, default: int, low: int, high: int) -> int:
    raw = args.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        raise ToolError(f"{key} must be an integer")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ToolError(f"{key} must be an integer") from exc
    if not low <= value <= high:
        raise ToolError(f"{key} must be in [{low}, {high}]")
    return value


def _text(args: Args, key: str, *, max_len: int) -> str | None:
    raw = args.get(key)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or len(raw) > max_len:
        raise ToolError(f"{key} must be a string of at most {max_len} characters")
    return raw


def _required(args: Args, key: str, *, max_len: int) -> str:
    value = _text(args, key, max_len=max_len)
    if value is None:
        raise ToolError(f"{key} is required")
    return value


def _match(args: Args, key: str, pattern: re.Pattern[str], what: str) -> str | None:
    value = _text(args, key, max_len=200)
    if value is not None and not pattern.fullmatch(value):
        raise ToolError(f"{key} must be {what}")
    return value.lower() if value is not None else None


_TRACE_ID = re.compile(r"[0-9a-fA-F]{32}")
_EVENT = re.compile(r"[A-Za-z0-9_.*|]{1,80}")
SERVICES = {"api": "edu-api", "source": "edu-source", "worker": "edu-worker"}
LEVELS = {
    "debug": "debug",
    "info": "info",
    "warning": "warning",
    "error": "error|critical",
    "critical": "critical",
}
_LOG_FIELDS_DROPPED = {"logger", "span_id"}
_SPAN_ATTR_PREFIXES = ("model.", "task.", "messaging.", "http.", "agent.", "db.", "attempt")

# Same expressions as the "Конвейер" dashboard and the alert rules, over a 1 m window.
OVERVIEW_QUERIES = {
    "queue_ready": 'max(rabbitmq_queue_messages_ready{queue="tasks"})',
    "queue_unacked": 'max(rabbitmq_queue_messages_unacked{queue="tasks"})',
    "queue_limit": 'max(edu_queue_limit{queue="tasks"})',
    "queue_saturation": (
        'max(rabbitmq_queue_messages_ready{queue="tasks"}) / max(edu_queue_limit{queue="tasks"} > 0)'
    ),
    "dlq_messages": 'max(rabbitmq_queue_messages{queue="tasks.dlq"})',
    "source_published_per_s": "sum(rate(edu_source_published_total[1m]))",
    "source_nack_per_s": (
        'sum(rate(edu_source_publish_refusals_total{reason="PublishRejectedError"}[1m]))'
    ),
    "workers_ok_per_s": 'sum(rate(edu_worker_tasks_total{outcome="ok"}[1m]))',
    "workers_per_s_by_outcome": "sum by (outcome) (rate(edu_worker_tasks_total[1m]))",
    "workers_ok_per_s_by_instance": (
        'sum by (instance) (rate(edu_worker_tasks_total{outcome="ok"}[1m]))'
    ),
    "workers_in_flight": "sum(edu_worker_in_flight)",
    "inference_p95_s": (
        "histogram_quantile(0.95, sum by (le) "
        "(rate(edu_worker_inference_duration_seconds_bucket[1m])))"
    ),
    "task_p95_s": (
        "histogram_quantile(0.95, sum by (le) (rate(edu_worker_task_duration_seconds_bucket[1m])))"
    ),
    "api_503_share": (
        '(sum(rate(edu_api_requests_total{route="/api/v1/tasks",method="POST",'
        'status_code="503"}[1m])) or vector(0)) / '
        'sum(rate(edu_api_requests_total{route="/api/v1/tasks",method="POST"}[1m]))'
    ),
    "rss_bytes": "sum by (job, instance) (edu_process_rss_bytes)",
}


def _number(raw: Any) -> float | None:
    value = float(raw)
    return None if math.isnan(value) or math.isinf(value) else round(value, 4)


def _attr_value(value: dict[str, Any]) -> Any:
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            return value[key]
    return None


def _clip(value: Any, limit: int = 300) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + "…"
    return value


# ---------------------------------------------------------------- backends


class Backends:
    """HTTP access to the signal stores and our API. One instance per agent process."""

    def __init__(
        self,
        settings: AgentSettings,
        client: httpx.AsyncClient,
        rabbit: ManagementClient,
        pipeline: PipelineSettings,
        *,
        vhost: str = "/",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.client = client
        self.rabbit = rabbit
        self.pipeline = pipeline
        self.vhost = quote(vhost, safe="")
        self.clock = clock

    async def prometheus(self, query: str) -> list[dict[str, Any]]:
        response = await self.client.get(
            self.settings.prometheus_url.rstrip("/") + "/api/v1/query", params={"query": query}
        )
        if response.status_code in (400, 422):
            raise ToolError(f"PromQL error: {response.json().get('error', 'bad query')}")
        response.raise_for_status()
        data = response.json()["data"]
        if data["resultType"] == "scalar":
            return [{"labels": {}, "value": _number(data["result"][1])}]
        return [
            {"labels": series.get("metric", {}), "value": _number(series["value"][1])}
            for series in data["result"]
        ]

    async def rabbit_call(self, request: ApiRequest) -> Any:
        # ManagementClient is synchronous (urllib): keep it off the event loop.
        return await asyncio.to_thread(self.rabbit.send, request)


# ---------------------------------------------------------------- tools


def build_tools(b: Backends) -> list[Tool]:
    async def pipeline_overview(_: Args) -> Any:
        names = list(OVERVIEW_QUERIES)
        answers = await asyncio.gather(
            *(b.prometheus(OVERVIEW_QUERIES[n]) for n in names), return_exceptions=True
        )
        result: dict[str, Any] = {}
        for name, answer in zip(names, answers, strict=True):
            if isinstance(answer, BaseException):
                result[name] = {"error": type(answer).__name__}
            elif not answer:
                result[name] = None
            elif len(answer) == 1 and not answer[0]["labels"]:
                result[name] = answer[0]["value"]
            else:
                result[name] = answer
        if all(isinstance(v, dict) and "error" in v for v in result.values()):
            raise ToolError("Prometheus is unavailable: start the metrics profile")
        saturation, dlq = result.get("queue_saturation"), result.get("dlq_messages")
        result["alerts"] = [
            alert
            for alert, firing in (
                ("queue_above_90_percent", isinstance(saturation, float) and saturation > 0.9),
                ("dlq_not_empty", isinstance(dlq, float) and dlq > 0),
            )
            if firing
        ]
        return result

    async def promql(args: Args) -> Any:
        query = _required(args, "query", max_len=500)
        series = await b.prometheus(query)
        return {"query": query, "series": series[:50], "total_series": len(series)}

    async def search_logs(args: Args) -> Any:
        service = _text(args, "service", max_len=10) or "all"
        if service != "all" and service not in SERVICES:
            raise ToolError("service must be one of: all, api, source, worker")
        level = _text(args, "level", max_len=10)
        if level is not None and level not in LEVELS:
            raise ToolError("level must be one of: " + ", ".join(LEVELS))
        task_id = _match(args, "task_id", UUID_RE, "a UUID")
        trace_id = _match(args, "trace_id", _TRACE_ID, "32 hex characters")
        event = _match(args, "event", _EVENT, "an event name or regex of [A-Za-z0-9_.*|]")
        contains = _text(args, "contains", max_len=100)
        minutes = _int(args, "minutes", 15, 1, 24 * 60)
        limit = _int(args, "limit", 20, 1, 50)

        labels = [
            f'service="{SERVICES[service]}"'
            if service != "all"
            else 'service=~"edu-(api|source|worker|agent)"'
        ]
        if level is not None:
            labels.append(f'level=~"{LEVELS[level]}"')
        query = "{" + ",".join(labels) + "}"
        if contains:
            # json.dumps gives a double-quoted string with Go-compatible escapes.
            query += f" |= {json.dumps(contains, ensure_ascii=False)}"
        query += ' | json | __error__=""'
        if task_id:
            query += f' | task_id="{task_id}"'
        if trace_id:
            query += f' | trace_id="{trace_id}"'
        if event:
            query += f' | event=~"{event}"'

        now_ns = int(b.clock() * 1e9)
        response = await b.client.get(
            b.settings.loki_url.rstrip("/") + "/loki/api/v1/query_range",
            params={
                "query": query,
                "start": str(now_ns - minutes * 60 * 1_000_000_000),
                "end": str(now_ns),
                "limit": str(limit),
                "direction": "backward",
            },
        )
        if response.status_code == 400:
            raise ToolError(f"LogQL error: {response.text[:200]}")
        response.raise_for_status()
        lines: list[tuple[int, str]] = [
            (int(ts), line)
            for stream in response.json()["data"]["result"]
            for ts, line in stream.get("values", [])
        ]
        lines.sort(key=lambda item: item[0], reverse=True)
        entries: list[dict[str, Any]] = []
        for _, line in lines[:limit]:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = {"line": line}
            if isinstance(record, dict):
                entries.append(
                    {k: _clip(v) for k, v in record.items() if k not in _LOG_FIELDS_DROPPED}
                )
        return {"logql": query, "minutes": minutes, "count": len(entries), "entries": entries}

    async def get_trace(args: Args) -> Any:
        trace_id = _match(args, "trace_id", _TRACE_ID, "32 hex characters")
        if trace_id is None:
            raise ToolError("trace_id is required")
        response = await b.client.get(
            b.settings.tempo_url.rstrip("/") + f"/api/traces/{trace_id}",
            headers={"Accept": "application/json"},
        )
        if response.status_code == 404:
            raise ToolError("trace not found: not sampled, not flushed yet or past retention")
        response.raise_for_status()
        data = response.json()
        spans: list[dict[str, Any]] = []
        for batch in data.get("batches") or data.get("resourceSpans") or []:
            resource = {
                a["key"]: _attr_value(a["value"])
                for a in (batch.get("resource") or {}).get("attributes", [])
            }
            for scope in batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []:
                for raw in scope.get("spans", []):
                    attrs = {a["key"]: _attr_value(a["value"]) for a in raw.get("attributes", [])}
                    status = (raw.get("status") or {}).get("code")
                    spans.append(
                        {
                            "name": raw.get("name"),
                            "service": resource.get("service.name"),
                            "instance": resource.get("service.instance.id"),
                            "start_ns": int(raw.get("startTimeUnixNano", 0)),
                            "duration_ms": round(
                                (
                                    int(raw.get("endTimeUnixNano", 0))
                                    - int(raw.get("startTimeUnixNano", 0))
                                )
                                / 1e6,
                                2,
                            ),
                            "error": status in (2, "STATUS_CODE_ERROR"),
                            "root": not raw.get("parentSpanId"),
                            "events": [e.get("name") for e in raw.get("events", [])][:10],
                            "attributes": {
                                k: _clip(v, 100)
                                for k, v in attrs.items()
                                if k.startswith(_SPAN_ATTR_PREFIXES)
                            },
                        }
                    )
        if not spans:
            raise ToolError("trace has no spans")
        spans.sort(key=lambda s: s["start_ns"])
        origin = spans[0]["start_ns"]
        end = max(s["start_ns"] + s["duration_ms"] * 1e6 for s in spans)
        for s in spans:
            s["start_offset_ms"] = round((s.pop("start_ns") - origin) / 1e6, 2)
        return {
            "trace_id": trace_id,
            "span_count": len(spans),
            "total_ms": round((end - origin) / 1e6, 2),
            "services": sorted({str(s["service"]) for s in spans}),
            "errors": sum(1 for s in spans if s["error"]),
            "spans": spans[:60],
        }

    async def get_task(args: Args) -> Any:
        task_id = _match(args, "task_id", UUID_RE, "a UUID")
        if task_id is None:
            raise ToolError("task_id is required")
        response = await b.client.get(b.settings.api_url.rstrip("/") + f"/api/v1/tasks/{task_id}")
        if response.status_code == 404:
            raise ToolError(f"task {task_id} not found")
        response.raise_for_status()
        return response.json()

    async def queue_stats(_: Args) -> Any:
        return await asyncio.to_thread(b.rabbit.stats)

    async def peek_dlq(args: Args) -> Any:
        count = _int(args, "count", 5, 1, 20)
        # ack_requeue_true: the broker puts the messages back - nothing is consumed.
        raw = await b.rabbit_call(
            ApiRequest(
                "POST",
                f"/api/queues/{b.vhost}/{quote(DEAD_LETTER_QUEUE.name, safe='')}/get",
                {"count": count, "ackmode": "ack_requeue_true", "encoding": "auto"},
            )
        )
        messages: list[dict[str, Any]] = []
        for message in raw or []:
            props = message.get("properties") or {}
            headers = props.get("headers") or {}
            deaths = headers.get("x-death") or [{}]
            try:
                task_id = json.loads(message.get("payload") or "").get("task_id")
            except (json.JSONDecodeError, AttributeError):
                task_id = None
            # Only metadata: the task text is user content and stays out of the answer.
            messages.append(
                {
                    "task_id": task_id or props.get("correlation_id"),
                    "reason": headers.get("x-first-death-reason") or deaths[0].get("reason"),
                    "from_queue": headers.get("x-first-death-queue") or deaths[0].get("queue"),
                    "deaths": deaths[0].get("count"),
                    "payload_bytes": message.get("payload_bytes"),
                }
            )
        return {"queue": DEAD_LETTER_QUEUE.name, "shown": len(messages), "messages": messages}

    async def submit_task(args: Args) -> Any:
        text = _required(args, "text", max_len=2000)
        response = await b.client.post(
            b.settings.api_url.rstrip("/") + "/api/v1/tasks", json={"text": text}
        )
        if response.status_code not in (202, 503):
            response.raise_for_status()
            raise ToolError(f"unexpected status {response.status_code}")
        return {
            "status_code": response.status_code,
            "retry_after": response.headers.get("Retry-After"),
            "body": response.json(),
        }

    async def set_queue_limit(args: Args) -> Any:
        max_length = _int(args, "max_length", 0, 0, 100_000)
        policy = await asyncio.to_thread(
            b.rabbit.apply_policy,
            max_length=max_length,
            delivery_limit=b.pipeline.delivery_limit,
        )
        return {
            "applied_policy": policy,
            "note": "Policy changed on the live queue. The dashboard limit line and the alert "
            "read QUEUE_MAX_LENGTH: to keep the change, update .env and recreate the API.",
        }

    async def purge_dlq(_: Args) -> Any:
        stats = await asyncio.to_thread(b.rabbit.stats)
        before = stats["queues"].get(DEAD_LETTER_QUEUE.name, {}).get("messages")
        await b.rabbit_call(
            ApiRequest(
                "DELETE",
                f"/api/queues/{b.vhost}/{quote(DEAD_LETTER_QUEUE.name, safe='')}/contents",
            )
        )
        return {"queue": DEAD_LETTER_QUEUE.name, "purged": True, "messages_before": before}

    no_args: dict[str, Any] = {"type": "object", "properties": {}}
    minutes = {"type": "integer", "minimum": 1, "maximum": 1440, "default": 15}
    return [
        Tool(
            "pipeline_overview",
            "Snapshot of the pipeline from Prometheus: queue depth vs limit and saturation, "
            "DLQ size, source publish rate vs worker throughput (total, by outcome and by "
            "worker), in-flight tasks, p95 of inference and of end-to-end task time, share of "
            "503 on POST /api/v1/tasks, process memory, and which alert conditions hold now.",
            no_args,
            pipeline_overview,
        ),
        Tool(
            "promql",
            "Run one instant PromQL query. Metrics: rabbitmq_queue_messages{_ready,_unacked} "
            "{queue=tasks|tasks.dlq}, edu_queue_limit, edu_source_published_total, "
            "edu_source_publish_refusals_total, edu_worker_tasks_total{outcome}, "
            "edu_worker_in_flight, edu_worker_redeliveries_total, "
            "edu_worker_inference_duration_seconds_bucket, edu_worker_task_duration_seconds_bucket, "
            "edu_api_requests_total{route,method,status_code}, edu_process_rss_bytes.",
            {
                "type": "object",
                "properties": {"query": {"type": "string", "maxLength": 500}},
                "required": ["query"],
            },
            promql,
        ),
        Tool(
            "search_logs",
            "Search structured JSON logs in Loki, newest first. Filters: service, level, "
            "task_id, trace_id, event (e.g. task_failed, dead_letter_arrived, "
            "source_backpressure, task_shed, worker_shutdown_started), substring. Returns the "
            "LogQL used.",
            {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["all", "api", "source", "worker"]},
                    "level": {"type": "string", "enum": list(LEVELS)},
                    "task_id": {"type": "string", "description": "UUID"},
                    "trace_id": {"type": "string", "description": "32 hex characters"},
                    "event": {"type": "string", "description": "name or regex, e.g. task_.*"},
                    "contains": {"type": "string", "maxLength": 100},
                    "minutes": minutes,
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                },
            },
            search_logs,
        ),
        Tool(
            "get_trace",
            "Fetch one trace from Tempo and summarize its spans: service, duration, offset from "
            "the start, errors, model alias/version, delivery attempt. Use it to tell how long "
            "a task waited in the queue versus how long inference took.",
            {
                "type": "object",
                "properties": {"trace_id": {"type": "string"}},
                "required": ["trace_id"],
            },
            get_trace,
        ),
        Tool(
            "get_task",
            "Status of one task from the API: pending/done/failed, result, model version, "
            "attempts, timestamps and processing time.",
            {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
            get_task,
        ),
        Tool(
            "queue_stats",
            "Live RabbitMQ numbers from the Management API: messages ready/unacked, consumers "
            "and rates for tasks and tasks.dlq, the effective policy, broker memory alarms.",
            no_args,
            queue_stats,
        ),
        Tool(
            "peek_dlq",
            "Look at up to 20 dead letters (metadata only: task_id, reason, source queue, "
            "number of deaths) without consuming them.",
            {
                "type": "object",
                "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 20}},
            },
            peek_dlq,
        ),
        Tool(
            "submit_task",
            "Submit a text for classification through POST /api/v1/tasks, exactly like an "
            "external client. Returns 202 with task_id, or 503 with Retry-After when the "
            "queue is full.",
            {
                "type": "object",
                "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 2000}},
                "required": ["text"],
            },
            submit_task,
            action=True,
        ),
        Tool(
            "set_queue_limit",
            "Change the capacity (x-max-length) of the tasks queue through the RabbitMQ policy. "
            "0 means unbounded. Requires the user's confirmation.",
            {
                "type": "object",
                "properties": {"max_length": {"type": "integer", "minimum": 0, "maximum": 100000}},
                "required": ["max_length"],
            },
            set_queue_limit,
            action=True,
            confirm=True,
        ),
        Tool(
            "purge_dlq",
            "Delete every message in tasks.dlq. Irreversible. Requires the user's confirmation.",
            no_args,
            purge_dlq,
            action=True,
            confirm=True,
        ),
    ]
