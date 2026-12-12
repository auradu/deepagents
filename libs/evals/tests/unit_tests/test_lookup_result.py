"""Offline regressions for the large-catalog lookup scorer."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from tests.evals._lookup import LookupResult
from tests.evals.utils import AgentStep, AgentTrajectory

_NAME = "billing_payment_reference"
_RESULT = "PAY-8Q41"


@pytest.mark.parametrize(
    ("answer", "observations", "expected"),
    [
        (_RESULT, [ToolMessage(_RESULT, name=_NAME, tool_call_id="a")], True),
        (" PAY-8Q41\n", [ToolMessage(_RESULT, name=_NAME, tool_call_id="a")], True),
        ("PAY-8Q410", [ToolMessage(_RESULT, name=_NAME, tool_call_id="a")], False),
        ("Not PAY-8Q41. It is PAY-0.", [ToolMessage(_RESULT, name=_NAME, tool_call_id="a")], False),
        (_RESULT, [], False),
        (_RESULT, [ToolMessage("Not found", name=_NAME, tool_call_id="a")], False),
        (_RESULT, [ToolMessage(_RESULT, name=_NAME, tool_call_id="a", status="error")], False),
        (_RESULT, [ToolMessage(_RESULT, name=_NAME, tool_call_id="b")], False),
        (_RESULT, [ToolMessage(_RESULT, name="other", tool_call_id="a")], False),
    ],
)
def test_lookup_requires_observed_exact_answer(
    answer: str, observations: list[ToolMessage], expected: bool
) -> None:
    action = AIMessage(
        content="",
        tool_calls=[{"name": _NAME, "args": {"record_id": "INV-2048"}, "id": "a"}],
    )
    trajectory = AgentTrajectory(
        steps=[
            AgentStep(1, action, observations),
            AgentStep(2, AIMessage(content=answer), []),
        ],
        files={},
    )
    rule = LookupResult(_NAME, "INV-2048", _RESULT)
    assert rule.check(trajectory) is expected


@pytest.mark.parametrize(("response_id", "expected"), [("a", True), ("b", False)])
def test_lookup_matches_the_right_parallel_call(response_id: str, expected: bool) -> None:
    action = AIMessage(
        content="",
        tool_calls=[
            {"name": _NAME, "args": {"record_id": "INV-2048"}, "id": "a"},
            {"name": _NAME, "args": {"record_id": "INV-2049"}, "id": "b"},
        ],
    )
    observations = [
        ToolMessage(_RESULT if key == response_id else "Not found", name=_NAME, tool_call_id=key)
        for key in ("b", "a")
    ]
    trajectory = AgentTrajectory(
        steps=[
            AgentStep(1, action, observations),
            AgentStep(2, AIMessage(content=_RESULT), []),
        ],
        files={},
    )
    rule = LookupResult(_NAME, "INV-2048", _RESULT)
    assert rule.check(trajectory) is expected
