"""Console client for the agent service.

    uv run python -m edu_graphrag.agent "Что сейчас с очередью?"
    uv run python -m edu_graphrag.agent "Очисти DLQ" --yes
    uv run python -m edu_graphrag.agent --url http://127.0.0.1:18090 "Найди ошибки"

Without --yes an action that needs consent is only described; in a terminal the client then
asks "Выполнить? [y/N]" and repeats the request with allow_actions=true.
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

import httpx

DEFAULT_URL = os.environ.get("AGENT_URL", "http://127.0.0.1:8090")
_YES = {"y", "yes", "д", "да"}


def ask(client: httpx.Client, url: str, question: str, *, allow_actions: bool) -> dict[str, Any]:
    response = client.post(
        url.rstrip("/") + "/api/v1/agent/ask",
        json={"question": question, "allow_actions": allow_actions},
    )
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    return data


def render(data: dict[str, Any]) -> str:
    lines = [f"[{data['agent']}] {data['answer']}", ""]
    for step in data["steps"]:
        mark = "?" if step["needs_confirmation"] else ("ok" if step["ok"] else "x")
        lines.append(f"  {mark:>2} {step['tool']}({step['arguments']}) {step['duration_ms']} ms")
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    client: httpx.Client | None = None,
    confirm: Callable[[str], str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m edu_graphrag.agent")
    parser.add_argument("question")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--yes", action="store_true", help="allow actions that change the system")
    args = parser.parse_args(argv)
    interactive = confirm is not None or sys.stdin.isatty()
    prompt = confirm or input

    with client or httpx.Client(timeout=120) as http:
        data = ask(http, args.url, args.question, allow_actions=args.yes)
        print(render(data))
        wants_consent = bool(data["pending_actions"]) and not args.yes and interactive
        if wants_consent and prompt("Выполнить действие? [y/N] ").strip().lower() in _YES:
            data = ask(http, args.url, args.question, allow_actions=True)
            print(render(data))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
