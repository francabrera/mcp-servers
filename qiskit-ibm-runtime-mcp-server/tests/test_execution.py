"""Tests for the estimate and run flows, with a fake gateway and a fake context."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import jsonschema
import pytest
from fastmcp.server.elicitation import AcceptedElicitation, DeclinedElicitation
from mcp import types as mcp_types

from qiskit_ibm_runtime_mcp_server.domains import execution
from qiskit_ibm_runtime_mcp_server.domains.execution_confirm import (
    RUN_CHOICE,
    SKIP_CHOICE,
    ConfirmationTokens,
)
from qiskit_ibm_runtime_mcp_server.domains.execution_gateway import ResolvedBackend, SubmitError
from qiskit_ibm_runtime_mcp_server.domains.execution_program import (
    ExecutionInputError,
    ExecutorRequest,
    PreparedProgram,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError
from qiskit_ibm_runtime_mcp_server.server import (
    _EXECUTOR_ERROR_CODES,
    _EXECUTOR_OUTPUT_SCHEMA,
    _api_error_content,
)


CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:inst::"
REQUEST = ExecutorRequest(circuits=["qasm"], backend="ibm_kingston")
SUMMARY = {
    "backend": "ibm_kingston",
    "instance_crn": CRN,
    "circuits": 1,
    "active_qubits": [2],
    "shots": 4096,
    "twirl_gates": False,
    "twirl_measures": False,
    "randomizations": None,
    "configurations": 1,
    "total_shots": 4096,
    "max_execution_time": 300,
}
PREPARED = PreparedProgram(program=MagicMock(), summary=SUMMARY, fingerprint="fp")
GOOD = {"available": True, "usage_ru": 0.8, "dry_run_job_id": "dry-1"}


def _deps(estimate: dict[str, Any] = GOOD) -> execution.ExecutionDeps:
    gateway = MagicMock()
    gateway.backend = AsyncMock(return_value=ResolvedBackend("ibm_kingston", CRN, MagicMock()))
    gateway.dry_run = AsyncMock(return_value=estimate)
    gateway.submit = AsyncMock(return_value="job-1")
    return execution.ExecutionDeps(
        gateway=gateway,
        resolve_instance=AsyncMock(return_value=CRN),
        read_usage=AsyncMock(return_value={"usage_consumed_ru": 8.0, "usage_limit_ru": 420.0}),
        tokens=ConfirmationTokens(key=b"k" * 32),
    )


def _ctx(mode: str, *, state: str | None = None, responses: Any = None, elicit: Any = None) -> Any:
    ctx = SimpleNamespace(request_state=state, input_responses=responses, elicit=elicit)
    ctx.mode = mode
    return ctx


@pytest.fixture(autouse=True)
def _offline_prepare():
    with patch.object(execution, "prepare_program", return_value=PREPARED) as prepare:
        yield prepare


def _mode(value: str):
    return patch.object(execution, "confirm_mode", return_value=value)


class TestEstimate:
    @pytest.mark.asyncio
    async def test_estimate_reports_usage_and_remaining(self) -> None:
        deps = _deps()
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["status"] == "estimated"
        assert result["estimate"]["usage_ru"] == 0.8
        assert result["estimate"]["remaining_ru"] == 412.0
        assert result["summary"] == SUMMARY
        deps.gateway.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_input_error_is_returned(self, _offline_prepare: MagicMock) -> None:
        _offline_prepare.side_effect = ExecutionInputError("invalid_qasm", "Circuit 0: bad")
        result = await execution.estimate_tool(_deps(), REQUEST)
        assert result == {"error": "invalid_qasm", "message": "Circuit 0: bad"}

    @pytest.mark.asyncio
    async def test_remaining_is_none_when_usage_cannot_be_read(self) -> None:
        deps = _deps()
        deps.read_usage = AsyncMock(side_effect=RuntimeError("403"))
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["estimate"]["remaining_ru"] is None


class TestRunInputRequired:
    @pytest.mark.asyncio
    async def test_first_round_asks(self) -> None:
        deps = _deps()
        with _mode("input_required"):
            result = await execution.run_tool(deps, REQUEST, _ctx("input_required"), None)
        assert isinstance(result, mcp_types.InputRequiredResult)
        assert "0.8 RU" in result.input_requests["confirm"].params.message
        deps.gateway.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_accept_submits_without_a_second_dry_run(self) -> None:
        deps = _deps()
        state = '{"fingerprint": "fp", "estimate": {"available": true, "usage_ru": 0.8}}'
        accept = {
            "confirm": mcp_types.ElicitResult(action="accept", content={"choice": RUN_CHOICE})
        }
        with _mode("input_required"):
            result = await execution.run_tool(
                deps, REQUEST, _ctx("input_required", state=state, responses=accept), None
            )
        assert result["status"] == "submitted" and result["job_id"] == "job-1"
        deps.gateway.dry_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_decline(self) -> None:
        state = '{"fingerprint": "fp", "estimate": null}'
        skip = {"confirm": mcp_types.ElicitResult(action="accept", content={"choice": SKIP_CHOICE})}
        deps = _deps()
        with _mode("input_required"):
            result = await execution.run_tool(
                deps, REQUEST, _ctx("input_required", state=state, responses=skip), None
            )
        assert result["status"] == "declined"
        deps.gateway.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_changed_fingerprint_asks_again(self) -> None:
        state = '{"fingerprint": "old", "estimate": null}'
        accept = {
            "confirm": mcp_types.ElicitResult(action="accept", content={"choice": RUN_CHOICE})
        }
        deps = _deps()
        with _mode("input_required"):
            result = await execution.run_tool(
                deps, REQUEST, _ctx("input_required", state=state, responses=accept), None
            )
        assert isinstance(result, mcp_types.InputRequiredResult)
        deps.gateway.submit.assert_not_called()


class TestRunInline:
    @pytest.mark.asyncio
    async def test_accept(self) -> None:
        elicit = AsyncMock(return_value=AcceptedElicitation(data=RUN_CHOICE))
        deps = _deps()
        with _mode("inline"):
            result = await execution.run_tool(deps, REQUEST, _ctx("inline", elicit=elicit), None)
        assert result["status"] == "submitted"
        assert elicit.await_args.kwargs["response_type"] == [RUN_CHOICE, SKIP_CHOICE]

    @pytest.mark.asyncio
    async def test_decline(self) -> None:
        elicit = AsyncMock(return_value=DeclinedElicitation())
        deps = _deps()
        with _mode("inline"):
            result = await execution.run_tool(deps, REQUEST, _ctx("inline", elicit=elicit), None)
        assert result["status"] == "declined"
        deps.gateway.submit.assert_not_called()


class TestRunWithoutElicitation:
    @pytest.mark.asyncio
    async def test_first_call_returns_a_token(self) -> None:
        deps = _deps()
        with _mode("none"):
            result = await execution.run_tool(deps, REQUEST, _ctx("none"), None)
        assert result["status"] == "confirmation_required"
        assert deps.tokens.check(result["confirmation_token"], "fp")
        deps.gateway.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_token_submits_without_a_second_dry_run(self) -> None:
        deps = _deps()
        token = deps.tokens.issue("fp")
        with _mode("none"):
            result = await execution.run_tool(deps, REQUEST, _ctx("none"), token)
        assert result["status"] == "submitted"
        deps.gateway.dry_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_token_for_another_program_is_ignored(self) -> None:
        deps = _deps()
        token = deps.tokens.issue("other")
        with _mode("none"):
            result = await execution.run_tool(deps, REQUEST, _ctx("none"), token)
        assert result["status"] == "confirmation_required"
        deps.gateway.submit.assert_not_called()


class TestRunStops:
    @pytest.mark.asyncio
    async def test_failed_dry_run_stops_the_run(self) -> None:
        failed = {
            "available": False,
            "reason": "dry_run_failed",
            "message": "Too deep.",
            "dry_run_job_id": "d",
        }
        deps = _deps(failed)
        with _mode("inline"):
            result = await execution.run_tool(
                deps, REQUEST, _ctx("inline", elicit=AsyncMock()), None
            )
        assert result["error"] == "dry_run_failed" and result["dry_run_job_id"] == "d"
        deps.gateway.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_dry_run_still_asks(self) -> None:
        none = {
            "available": False,
            "reason": "plan_has_no_dry_run",
            "message": "No mock.",
            "dry_run_job_id": None,
        }
        elicit = AsyncMock(return_value=AcceptedElicitation(data=RUN_CHOICE))
        with _mode("inline"):
            result = await execution.run_tool(
                _deps(none), REQUEST, _ctx("inline", elicit=elicit), None
            )
        assert result["status"] == "submitted"
        assert "No estimate" in elicit.await_args.args[0]

    @pytest.mark.asyncio
    async def test_submit_refusal(self) -> None:
        deps = _deps()
        deps.gateway.submit = AsyncMock(side_effect=SubmitError("Usage limit reached."))
        token = deps.tokens.issue("fp")
        with _mode("none"):
            result = await execution.run_tool(deps, REQUEST, _ctx("none"), token)
        assert result == {"error": "submit_failed", "message": "Usage limit reached."}


def _limited(reason: str) -> dict[str, Any]:
    return {
        "usage_consumed_ru": 420.0,
        "usage_limit_ru": 420.0,
        "usage_limit_reached": True,
        "limit_reached_reason": reason,
    }


class TestRemainingAndLimits:
    @pytest.mark.asyncio
    async def test_no_limit_of_its_own_means_no_remaining(self) -> None:
        deps = _deps()
        deps.read_usage = AsyncMock(
            return_value={"usage_consumed_ru": 8.0, "usage_allocation_ru": 1000.0}
        )
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["estimate"]["remaining_ru"] is None
        assert "limit_reached_reason" not in result["estimate"]

    @pytest.mark.asyncio
    async def test_remaining_does_not_go_below_zero(self) -> None:
        deps = _deps()
        deps.read_usage = AsyncMock(return_value={"usage_consumed_ru": 9.0, "usage_limit_ru": 5})
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["estimate"]["remaining_ru"] == 0.0

    @pytest.mark.parametrize("reason", ["instance_usage_limit", "account_plan_exhausted"])
    @pytest.mark.asyncio
    async def test_estimate_reports_the_reason(self, reason: str) -> None:
        deps = _deps()
        deps.read_usage = AsyncMock(return_value=_limited(reason))
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["status"] == "estimated"
        assert result["estimate"]["usage_ru"] == 0.8
        assert result["estimate"]["limit_reached_reason"] == reason
        assert result["estimate"]["remaining_ru"] == 0.0

    @pytest.mark.parametrize(
        ("reason", "wording"),
        [
            ("instance_usage_limit", "instance_update"),
            ("account_plan_exhausted", "changing the instance limit does not help"),
        ],
    )
    @pytest.mark.parametrize("mode", ["inline", "input_required", "none"])
    @pytest.mark.asyncio
    async def test_run_refuses_before_asking(self, reason: str, wording: str, mode: str) -> None:
        deps = _deps()
        deps.read_usage = AsyncMock(return_value=_limited(reason))
        elicit = AsyncMock()
        with _mode(mode):
            result = await execution.run_tool(deps, REQUEST, _ctx(mode, elicit=elicit), None)
        assert result["error"] == "limit_reached"
        assert result["limit_reached_reason"] == reason
        assert wording in result["message"]
        elicit.assert_not_awaited()
        deps.gateway.submit.assert_not_awaited()

    def test_summary_message_says_the_limit_is_reached(self) -> None:
        message = execution.summary_message(
            SUMMARY, {**GOOD, "remaining_ru": 0.0, "limit_reached_reason": "instance_usage_limit"}
        )
        assert "Limit reached: The instance has reached its own usage limit" in message


class TestTokenIgnoredWithElicitation:
    @pytest.mark.asyncio
    async def test_inline_asks_despite_a_valid_token(self) -> None:
        deps = _deps()
        token = deps.tokens.issue("fp")
        elicit = AsyncMock(return_value=DeclinedElicitation())
        with _mode("inline"):
            result = await execution.run_tool(deps, REQUEST, _ctx("inline", elicit=elicit), token)
        elicit.assert_awaited_once()
        assert result["status"] == "declined"
        deps.gateway.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_input_required_asks_despite_a_valid_token(self) -> None:
        deps = _deps()
        token = deps.tokens.issue("fp")
        with _mode("input_required"):
            result = await execution.run_tool(deps, REQUEST, _ctx("input_required"), token)
        assert isinstance(result, mcp_types.InputRequiredResult)
        deps.gateway.submit.assert_not_awaited()


class TestTranspileTimeout:
    @pytest.mark.asyncio
    async def test_slow_transpile_is_an_error(self, _offline_prepare: MagicMock) -> None:
        _offline_prepare.side_effect = lambda *_args, **_kwargs: time.sleep(0.2)
        deps = _deps()
        deps.transpile_timeout = 0.01
        result = await execution.estimate_tool(deps, REQUEST)
        assert result["error"] == "transpile_timed_out"
        deps.gateway.dry_run.assert_not_awaited()
        deps.gateway.submit.assert_not_awaited()


def _unavailable(reason: str, job_id: str | None = "d") -> dict[str, Any]:
    return {"available": False, "reason": reason, "message": "Why.", "dry_run_job_id": job_id}


async def _every_outcome() -> list[tuple[str, Any]]:
    """Each answer shape, made by the real flows with a fake gateway."""
    outcomes: list[tuple[str, Any]] = []
    outcomes.append(("estimated", await execution.estimate_tool(_deps(), REQUEST)))
    for reason in ("plan_has_no_dry_run", "dry_run_failed", "dry_run_timed_out", "usage_pending"):
        result = await execution.estimate_tool(_deps(_unavailable(reason)), REQUEST)
        outcomes.append((f"estimated/{reason}", result))
    for reason in ("instance_usage_limit", "account_plan_exhausted"):
        deps = _deps()
        deps.read_usage = AsyncMock(return_value=_limited(reason))
        outcomes.append((f"estimated/{reason}", await execution.estimate_tool(deps, REQUEST)))
        with _mode("none"):
            result = await execution.run_tool(deps, REQUEST, _ctx("none"), None)
        outcomes.append((f"limit_reached/{reason}", result))
    with _mode("none"):
        deps = _deps()
        outcomes.append(
            ("confirmation_required", await execution.run_tool(deps, REQUEST, _ctx("none"), None))
        )
        token = deps.tokens.issue("fp")
        result = await execution.run_tool(deps, REQUEST, _ctx("none"), token)
        outcomes.append(("submitted/no estimate", result))
        deps.gateway.submit = AsyncMock(side_effect=SubmitError("Refused."))
        outcomes.append(
            ("submit_failed", await execution.run_tool(deps, REQUEST, _ctx("none"), token))
        )
    accept = AsyncMock(return_value=AcceptedElicitation(data=RUN_CHOICE))
    with _mode("inline"):
        result = await execution.run_tool(_deps(), REQUEST, _ctx("inline", elicit=accept), None)
        outcomes.append(("submitted/estimate", result))
        result = await execution.run_tool(
            _deps(_unavailable("usage_pending")), REQUEST, _ctx("inline", elicit=accept), None
        )
        outcomes.append(("submitted/usage_pending", result))
        decline = AsyncMock(return_value=DeclinedElicitation())
        result = await execution.run_tool(_deps(), REQUEST, _ctx("inline", elicit=decline), None)
        outcomes.append(("declined", result))
        result = await execution.run_tool(
            _deps(_unavailable("dry_run_failed")), REQUEST, _ctx("inline", elicit=accept), None
        )
        outcomes.append(("dry_run_failed", result))
    return outcomes


_INPUT_ERRORS = (
    "invalid_qasm",
    "too_many_qubits",
    "too_large",
    "invalid_arguments",
    "instance_unavailable",
    "backend_not_found",
    "backend_not_available",
    "backend_unavailable",
)


class TestOutputSchema:
    """Every answer must pass the tools' output schema, or the client rejects it."""

    @staticmethod
    def _check(name: str, content: Any, branch: dict[str, Any]) -> None:
        jsonschema.validate(content, _EXECUTOR_OUTPUT_SCHEMA)
        try:
            jsonschema.validate(content, branch)
        except jsonschema.ValidationError as error:  # pragma: no cover - only on a failure
            pytest.fail(f"{name}: {error.message}")

    @pytest.mark.asyncio
    async def test_every_flow_outcome_matches(self) -> None:
        success, failure, _api = _EXECUTOR_OUTPUT_SCHEMA["anyOf"]
        outcomes = await _every_outcome()
        statuses = {content.get("status") for _name, content in outcomes}
        assert statuses >= {"estimated", "confirmation_required", "submitted", "declined"}
        for name, content in outcomes:
            self._check(name, content, failure if "error" in content else success)

    @pytest.mark.parametrize("code", _INPUT_ERRORS)
    @pytest.mark.asyncio
    async def test_every_input_error_matches(self, code: str) -> None:
        deps = _deps()
        deps.gateway.backend = AsyncMock(side_effect=ExecutionInputError(code, "No."))
        result = await execution.estimate_tool(deps, REQUEST)
        assert result == {"error": code, "message": "No."}
        self._check(code, result, _EXECUTOR_OUTPUT_SCHEMA["anyOf"][1])

    @pytest.mark.asyncio
    async def test_transpile_timeout_matches(self, _offline_prepare: MagicMock) -> None:
        _offline_prepare.side_effect = lambda *_args, **_kwargs: time.sleep(0.2)
        deps = _deps()
        deps.transpile_timeout = 0.01
        result = await execution.estimate_tool(deps, REQUEST)
        self._check("transpile_timed_out", result, _EXECUTOR_OUTPUT_SCHEMA["anyOf"][1])

    def test_every_error_code_is_covered(self) -> None:
        covered = {*_INPUT_ERRORS, "transpile_timed_out", "dry_run_failed"}
        covered |= {"limit_reached", "submit_failed"}
        assert covered == set(_EXECUTOR_ERROR_CODES)

    def test_api_error_matches(self) -> None:
        content = _api_error_content(ApiError(403, "Forbidden", {"errors": []}))
        self._check("api error", content, _EXECUTOR_OUTPUT_SCHEMA["anyOf"][2])

    def test_unknown_reason_is_rejected(self) -> None:
        bad = {"status": "estimated", "estimate": {"available": False, "reason": "other"}}
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, _EXECUTOR_OUTPUT_SCHEMA)
