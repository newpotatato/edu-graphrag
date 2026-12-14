"""HTTP entry point: `uvicorn edu_graphrag.agent.app:create_app --factory --port 8002`.

POST /api/v1/agent/ask     {"question": "...", "allow_actions": false}
GET  /api/v1/agent/tools   what the agent can do
GET  /healthz              liveness (does not call the LLM or the backends)
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal

import httpx
import structlog
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from edu_graphrag import __version__
from edu_graphrag.agent.config import AgentSettings
from edu_graphrag.agent.core import Assistant, build_assistant
from edu_graphrag.agent.llm import LLM, LLMError, build_llm
from edu_graphrag.agent.tools import Backends, Toolbox, build_tools
from edu_graphrag.config import PipelineSettings, RabbitSettings
from edu_graphrag.logging_config import configure_logging
from edu_graphrag.pipeline.admin import ManagementClient
from edu_graphrag.schemas import LivenessResponse
from edu_graphrag.telemetry import running

logger = structlog.get_logger(__name__)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    # Consent for tools that change the system. Without it they only describe the action.
    allow_actions: bool = False


class StepView(BaseModel):
    tool: str
    arguments: dict[str, Any]
    ok: bool
    needs_confirmation: bool
    duration_ms: float
    result: Any


class AskResponse(BaseModel):
    answer: str
    agent: str
    steps: list[StepView]
    pending_actions: list[dict[str, Any]]


class ToolView(BaseModel):
    name: str
    description: str
    action: bool
    confirm: bool


def create_app(
    settings: AgentSettings | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    rabbit: ManagementClient | None = None,
    pipeline: PipelineSettings | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    settings = settings or AgentSettings()
    configure_logging(settings.log_level, json_logs=settings.log_json, service="edu-agent")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with running("edu-agent"), AsyncExitStack() as stack:
            http = client
            if http is None:
                http = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=settings.http_timeout)
                )
            if rabbit is None:
                rabbit_settings = RabbitSettings()
                management, vhost = ManagementClient(rabbit_settings), rabbit_settings.vhost
            else:
                management, vhost = rabbit, "/"
            backends = Backends(
                settings, http, management, pipeline or PipelineSettings(), vhost=vhost
            )
            toolbox = Toolbox(build_tools(backends))
            app.state.toolbox = toolbox
            app.state.assistant = build_assistant(
                settings, llm or build_llm(settings, http), toolbox
            )
            logger.info(
                "agent_started",
                version=__version__,
                llm=settings.llm,
                llm_model=settings.llm_model if settings.llm == "openai" else None,
                mode=settings.mode,
            )
            yield
        logger.info("agent_stopped")

    app = FastAPI(title="edu-graphrag agent", version=__version__, lifespan=lifespan)

    @app.get("/healthz", tags=["system"])
    async def healthz() -> LivenessResponse:
        return LivenessResponse()

    @app.get("/api/v1/agent/tools", tags=["agent"])
    async def tools(request: Request) -> list[ToolView]:
        toolbox: Toolbox = request.app.state.toolbox
        return [
            ToolView(name=t.name, description=t.description, action=t.action, confirm=t.confirm)
            for t in toolbox.tools
        ]

    @app.post("/api/v1/agent/ask", tags=["agent"], response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request) -> AskResponse | JSONResponse:
        assistant: Assistant = request.app.state.assistant
        try:
            result = await assistant.run(
                payload.question,
                history=[m.model_dump() for m in payload.history],
                allow_actions=payload.allow_actions,
            )
        except LLMError as exc:
            logger.warning("agent_llm_failed", error=str(exc))
            return JSONResponse(
                {"title": "LLM is unavailable", "status": 502, "detail": str(exc)},
                status_code=status.HTTP_502_BAD_GATEWAY,
                media_type="application/problem+json",
            )
        return AskResponse(
            answer=result.answer,
            agent=result.agent,
            steps=[
                StepView(
                    tool=s.name,
                    arguments=s.arguments,
                    ok=s.ok,
                    needs_confirmation=s.needs_confirmation,
                    duration_ms=s.duration_ms,
                    result=s.result,
                )
                for s in result.steps
            ],
            pending_actions=result.pending_actions,
        )

    return app
