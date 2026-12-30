"""Tests for the qiskit-ibm-runtime gateway, with the SDK mocked."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from qiskit.providers.exceptions import QiskitBackendNotFoundError
from qiskit_ibm_runtime.exceptions import (
    IBMInputValueError,
    IBMNotAuthorizedError,
    IBMRuntimeError,
    RuntimeJobTimeoutError,
)

from qiskit_ibm_runtime_mcp_server.domains.execution_gateway import (
    ExecutorGateway,
    ResolvedBackend,
    SubmitError,
)
from qiskit_ibm_runtime_mcp_server.domains.execution_program import (
    ExecutionInputError,
    ExecutorRequest,
    PreparedProgram,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import InvalidPathValueError


CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:inst::"
REQUEST = ExecutorRequest(circuits=["..."], backend="ibm_kingston", max_execution_time=120)
PREPARED = PreparedProgram(program=MagicMock(), summary={}, fingerprint="f")
EXECUTOR = "qiskit_ibm_runtime_mcp_server.domains.execution_gateway.Executor"
POLL = "qiskit_ibm_runtime_mcp_server.domains.execution_gateway._USAGE_POLL_SECONDS"
MIN_WAIT = "qiskit_ibm_runtime_mcp_server.domains.execution_gateway._MIN_USAGE_WAIT"
CLOCK = "qiskit_ibm_runtime_mcp_server.domains.execution_gateway.time"


def _status(operational: bool = True, msg: str = "active") -> SimpleNamespace:
    return SimpleNamespace(operational=operational, status_msg=msg)


def _gateway(service: Any) -> tuple[ExecutorGateway, MagicMock]:
    factory = MagicMock(return_value=service)
    return ExecutorGateway("key", service_factory=factory), factory


class TestBackend:
    @pytest.mark.asyncio
    async def test_resolves_and_caches_the_service_per_instance(self) -> None:
        service = MagicMock()
        service.backend.return_value = MagicMock(status=MagicMock(return_value=_status()))
        gateway, factory = _gateway(service)
        first = await gateway.backend("ibm_kingston", CRN)
        await gateway.backend("ibm_kingston", CRN)
        assert first.instance_crn == CRN and first.name == "ibm_kingston"
        factory.assert_called_once_with(channel="ibm_quantum_platform", token="key", instance=CRN)

    @pytest.mark.asyncio
    async def test_unknown_backend(self) -> None:
        service = MagicMock()
        service.backend.side_effect = QiskitBackendNotFoundError("nope")
        gateway, _ = _gateway(service)
        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_nowhere", CRN)
        assert raised.value.code == "backend_not_found"

    @pytest.mark.asyncio
    async def test_paused_backend(self) -> None:
        service = MagicMock()
        service.backend.return_value = MagicMock(
            status=MagicMock(return_value=_status(operational=False, msg="maintenance"))
        )
        gateway, _ = _gateway(service)
        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_kingston", CRN)
        assert raised.value.code == "backend_not_available"
        assert "maintenance" in raised.value.message


class TestBackendErrors:
    @pytest.mark.asyncio
    async def test_service_refuses_the_instance(self) -> None:
        factory = MagicMock(side_effect=IBMNotAuthorizedError("x" * 1000))
        gateway = ExecutorGateway("key", service_factory=factory)
        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_kingston", CRN)
        assert raised.value.code == "instance_unavailable"
        assert len(raised.value.message) == 300

    @pytest.mark.asyncio
    async def test_failed_instance_is_not_cached(self) -> None:
        service = MagicMock()
        service.backend.return_value = MagicMock(status=MagicMock(return_value=_status()))
        factory = MagicMock(side_effect=[IBMRuntimeError("down"), service])
        gateway = ExecutorGateway("key", service_factory=factory)
        with pytest.raises(ExecutionInputError):
            await gateway.backend("ibm_kingston", CRN)
        assert (await gateway.backend("ibm_kingston", CRN)).name == "ibm_kingston"

    @pytest.mark.asyncio
    async def test_backend_lookup_error(self) -> None:
        service = MagicMock()
        service.backend.side_effect = IBMRuntimeError("Service unavailable.")
        gateway, _ = _gateway(service)
        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_kingston", CRN)
        assert raised.value.code == "backend_unavailable"
        assert "Service unavailable." in raised.value.message

    @pytest.mark.asyncio
    async def test_backend_status_error(self) -> None:
        service = MagicMock()
        service.backend.return_value = MagicMock(
            status=MagicMock(side_effect=IBMRuntimeError("No status."))
        )
        gateway, _ = _gateway(service)
        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_kingston", CRN)
        assert raised.value.code == "backend_unavailable"


def _resolved() -> ResolvedBackend:
    return ResolvedBackend("ibm_kingston", CRN, MagicMock())


def _job(status: str = "DONE", usage: float = 0.8) -> MagicMock:
    job = MagicMock()
    job.job_id.return_value = "dry-1"
    job.status.return_value = status
    job.usage.return_value = 0
    job.metrics.return_value = {
        "usage": {"value": usage, "unit": "resource_units", "status": "complete"}
    }
    job.error_message.return_value = "Circuit too deep."
    return job


class TestDryRun:
    @pytest.mark.asyncio
    async def test_usage_from_a_finished_dry_run(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = _job()
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate == {"available": True, "usage_ru": 0.8, "dry_run_job_id": "dry-1"}
        executor.return_value.run.assert_called_once_with(PREPARED.program, dry_run=True)
        options = executor.call_args.kwargs["options"]
        assert options == {"max_execution_time": 120, "environment": {"job_tags": ["mcp"]}}

    @pytest.mark.asyncio
    async def test_no_mock_device_means_no_dry_run_on_this_plan(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.side_effect = QiskitBackendNotFoundError(
                "Unable to use `dry_run` mode: backend 'mock_kingston' was not found"
            )
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["available"] is False
        assert estimate["reason"] == "plan_has_no_dry_run"

    @pytest.mark.asyncio
    async def test_validation_failure(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.side_effect = IBMInputValueError("Too many shots.")
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["reason"] == "dry_run_failed"
        assert estimate["message"] == "Too many shots."

    @pytest.mark.asyncio
    async def test_failed_dry_run_job(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = _job(status="ERROR")
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["reason"] == "dry_run_failed"
        assert estimate["message"] == "Circuit too deep."
        assert estimate["dry_run_job_id"] == "dry-1"

    @pytest.mark.asyncio
    async def test_waits_for_pending_usage(self) -> None:
        gateway, _ = _gateway(MagicMock())
        job = _job()
        job.metrics.side_effect = [
            {"usage": {"value": 0, "status": "pending"}},
            {"usage": {"value": 0, "status": "pending"}},
            {"usage": {"value": 0.039, "unit": "resource_units", "status": "complete"}},
        ]
        with patch(EXECUTOR) as executor, patch(POLL, 0.001):
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate == {"available": True, "usage_ru": 0.039, "dry_run_job_id": "dry-1"}

    @pytest.mark.asyncio
    async def test_usage_still_pending_at_the_deadline(self) -> None:
        gateway, _ = _gateway(MagicMock())
        job = _job()
        job.metrics.return_value = {"usage": {"value": 0, "status": "pending"}}
        with patch(EXECUTOR) as executor, patch(POLL, 0.001), patch(MIN_WAIT, 0.02):
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=0.01)
        assert estimate["available"] is False
        assert estimate["reason"] == "usage_pending"
        assert estimate["dry_run_job_id"] == "dry-1"
        assert "usage_ru" not in estimate

    @pytest.mark.asyncio
    async def test_complete_usage_without_a_value(self) -> None:
        gateway, _ = _gateway(MagicMock())
        job = _job()
        job.metrics.return_value = {"usage": {"status": "complete"}}
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["reason"] == "usage_pending"

    @pytest.mark.asyncio
    async def test_timeout_keeps_the_job_id(self) -> None:
        gateway, _ = _gateway(MagicMock())
        job = _job()
        job.wait_for_final_state.side_effect = RuntimeJobTimeoutError("slow")
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["reason"] == "dry_run_timed_out"
        assert estimate["dry_run_job_id"] == "dry-1"


class TestDryRunReadErrors:
    @pytest.mark.parametrize(
        "method", ["status", "error_message", "metrics", "wait_for_final_state"]
    )
    @pytest.mark.asyncio
    async def test_failure_after_the_dry_run_keeps_the_job_id(self, method: str) -> None:
        gateway, _ = _gateway(MagicMock())
        job = _job(status="ERROR" if method == "error_message" else "DONE")
        getattr(job, method).side_effect = IBMRuntimeError("Read failed.")
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=5)
        assert estimate["available"] is False
        assert estimate["reason"] == "dry_run_failed"
        assert estimate["dry_run_job_id"] == "dry-1"
        assert "Read failed." in estimate["message"]


class TestUsagePollDeadline:
    @pytest.mark.asyncio
    async def test_poll_uses_the_time_left_after_the_wait(self) -> None:
        now = [0.0]
        clock = SimpleNamespace(monotonic=lambda: now[0])
        gateway, _ = _gateway(MagicMock())
        job = _job()

        def wait(_timeout: float) -> None:
            now[0] += 25.0

        def metrics() -> dict[str, Any]:
            now[0] += 1.0
            return {"usage": {"value": 0, "status": "pending"}}

        job.wait_for_final_state.side_effect = wait
        job.metrics.side_effect = metrics
        with patch(EXECUTOR) as executor, patch(POLL, 0.0), patch(CLOCK, clock):
            executor.return_value.run.return_value = job
            estimate = await gateway.dry_run(PREPARED, _resolved(), REQUEST, timeout=30)
        assert estimate["reason"] == "usage_pending"
        # 5 s left of the 30 s, raised to the 10 s floor: about 10 polls, not 30.
        assert 9 <= job.metrics.call_count <= 12


class TestSubmit:
    @pytest.mark.asyncio
    async def test_submits_a_real_job(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.return_value = _job()
            job_id = await gateway.submit(PREPARED, _resolved(), REQUEST)
        assert job_id == "dry-1"
        executor.return_value.run.assert_called_once_with(PREPARED.program)

    @pytest.mark.asyncio
    async def test_service_refusal(self) -> None:
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.side_effect = IBMInputValueError("Usage limit reached.")
            with pytest.raises(SubmitError) as raised:
                await gateway.submit(PREPARED, _resolved(), REQUEST)
        assert raised.value.content() == {
            "error": "submit_failed",
            "message": "Usage limit reached.",
        }

    @pytest.mark.asyncio
    async def test_unknown_error_propagates(self) -> None:
        # A job may have been created, so an unknown error is not turned into an answer.
        gateway, _ = _gateway(MagicMock())
        with patch(EXECUTOR) as executor:
            executor.return_value.run.side_effect = RuntimeError("connection reset")
            with pytest.raises(RuntimeError):
                await gateway.submit(PREPARED, _resolved(), REQUEST)


class TestEndpoints:
    """The SDK follows the same endpoint overrides as the other tools."""

    @staticmethod
    async def _kwargs(**endpoints: Any) -> dict[str, Any]:
        service = MagicMock()
        service.backend.return_value = MagicMock(status=MagicMock(return_value=_status()))
        factory = MagicMock(return_value=service)
        gateway = ExecutorGateway("key", service_factory=factory, **endpoints)
        await gateway.backend("ibm_kingston", CRN)
        return factory.call_args.kwargs

    @pytest.mark.asyncio
    async def test_production_defaults_pass_no_url(self) -> None:
        kwargs = await self._kwargs(
            cloud_domain=None, quantum_api_base_url="https://quantum.cloud.ibm.com/api"
        )
        assert kwargs == {"channel": "ibm_quantum_platform", "token": "key", "instance": CRN}

    @pytest.mark.asyncio
    async def test_cloud_domain_becomes_the_sdk_url(self) -> None:
        kwargs = await self._kwargs(
            cloud_domain="example.cloud.ibm.com",
            quantum_api_base_url="https://quantum.example.cloud.ibm.com/api",
        )
        assert kwargs["url"] == "https://example.cloud.ibm.com"

    @pytest.mark.asyncio
    async def test_cloud_domain_with_scheme(self) -> None:
        kwargs = await self._kwargs(
            cloud_domain="https://example.cloud.ibm.com/",
            quantum_api_base_url="https://quantum.example.cloud.ibm.com/api",
        )
        assert kwargs["url"] == "https://example.cloud.ibm.com"

    @pytest.mark.asyncio
    async def test_quantum_base_url_override_uses_a_resolver(self) -> None:
        kwargs = await self._kwargs(
            cloud_domain=None, quantum_api_base_url="https://quantum.example.com/api"
        )
        resolver = kwargs["url_resolver"]
        assert resolver("https://cloud.ibm.com", CRN, False, "ibm_quantum_platform") == (
            "https://quantum.example.com/api/v1"
        )
        eu = CRN.replace(":us-east:", ":eu-de:")
        assert resolver("https://cloud.ibm.com", eu, False, "ibm_quantum_platform") == (
            "https://eu-de.quantum.example.com/api/v1"
        )

    def test_resolver_refuses_a_bad_region(self) -> None:
        gateway = ExecutorGateway("key", quantum_api_base_url="https://quantum.example.com/api")
        resolver = gateway._service_kwargs["url_resolver"]
        bad = CRN.replace(":us-east:", ":evil.com/x:")
        with pytest.raises(InvalidPathValueError):
            resolver("https://cloud.ibm.com", bad, False, "ibm_quantum_platform")
