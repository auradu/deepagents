"""Correctness check for the large-catalog lookup tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tests.evals.utils import SuccessAssertion

if TYPE_CHECKING:
    from tests.evals.utils import AgentTrajectory


@dataclass(frozen=True)
class LookupResult(SuccessAssertion):
    """Match the requested call to its successful observation and the exact final answer."""

    name: str
    record_id: str
    result: str

    def check(self, trajectory: AgentTrajectory) -> bool:
        if not trajectory.steps or trajectory.answer.strip() != self.result:
            return False
        # Calls in a parallel batch can finish in any order. Match by ID within each step.
        for step in trajectory.steps[:-1]:
            ids = {
                call["id"]
                for call in step.action.tool_calls
                if call.get("id")
                and call["name"] == self.name
                and call["args"] == {"record_id": self.record_id}
            }
            if any(
                obs.tool_call_id in ids
                and obs.name == self.name
                and obs.status == "success"
                and obs.text.strip() == self.result
                for obs in step.observations
            ):
                return True
        return False

    def describe_failure(self, trajectory: AgentTrajectory) -> str:
        return (
            f"Expected a successful {self.name}({self.record_id!r}) observation and "
            f"the exact final answer {self.result!r}."
        )
