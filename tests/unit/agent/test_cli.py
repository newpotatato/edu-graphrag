import json
from typing import Any

import httpx
import pytest

from edu_graphrag.agent.__main__ import main


def fake_agent(requests: list[dict[str, Any]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        allowed = body["allow_actions"]
        return httpx.Response(
            200,
            json={
                "answer": "очищено" if allowed else "нужно подтверждение",
                "agent": "sre",
                "steps": [
                    {
                        "tool": "purge_dlq",
                        "arguments": {},
                        "ok": allowed,
                        "needs_confirmation": not allowed,
                        "duration_ms": 1.0,
                        "result": {},
                    }
                ],
                "pending_actions": [] if allowed else [{"tool": "purge_dlq", "arguments": {}}],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_confirmation_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    requests: list[dict[str, Any]] = []
    code = main(
        ["Очисти DLQ", "--url", "http://agent.test"],
        client=fake_agent(requests),
        confirm=lambda _: "да",
    )
    out = capsys.readouterr().out
    assert code == 0
    assert [r["allow_actions"] for r in requests] == [False, True]
    assert "[sre] нужно подтверждение" in out
    assert " ? purge_dlq" in out
    assert "[sre] очищено" in out
    assert "ok purge_dlq" in out


def test_declined_confirmation() -> None:
    requests: list[dict[str, Any]] = []
    main(["Очисти DLQ"], client=fake_agent(requests), confirm=lambda _: "n")
    assert [r["allow_actions"] for r in requests] == [False]


def test_yes_flag_skips_prompt() -> None:
    requests: list[dict[str, Any]] = []

    def never(_: str) -> str:
        raise AssertionError("must not ask")

    main(["Очисти DLQ", "--yes"], client=fake_agent(requests), confirm=never)
    assert [r["allow_actions"] for r in requests] == [True]


def test_not_a_terminal_does_not_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    requests: list[dict[str, Any]] = []
    main(["Очисти DLQ"], client=fake_agent(requests))
    assert len(requests) == 1
