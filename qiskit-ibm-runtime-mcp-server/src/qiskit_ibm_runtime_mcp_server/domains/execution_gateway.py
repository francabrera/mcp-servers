"""The qiskit-ibm-runtime calls behind the Executor tools: backend, dry run, and submit.

The SDK is synchronous, so each call runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from qiskit.providers.exceptions import QiskitBackendNotFoundError
from qiskit_ibm_runtime import Executor, QiskitRuntimeService
from qiskit_ibm_runtime.exceptions import IBMError, RuntimeJobTimeoutError

from qiskit_ibm_runtime_mcp_server.domains.execution_program import (
    MCP_JOB_TAG,
    ExecutionInputError,
    ExecutorRequest,
    PreparedProgram,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    DEFAULT_REGION,
    InvalidPathValueError,
    region_base_url,
    region_from_crn,
    validate_instance_crn,
)


if TYPE_CHECKING:
    from collections.abc import Callable

_MESSAGE_CHARS = 300
_PRODUCTION_QUANTUM_API_BASE_URL = "https://quantum.cloud.ibm.com/api"
_USAGE_POLL_SECONDS = 1.0
_MIN_USAGE_WAIT = 10.0
_USAGE_PENDING = (
    "The dry run finished, but its usage was not ready yet. Check it later with job_get_metrics."
)
_NO_DRY_RUN = (
    "This instance has no mock device for the backend, so no free estimate is possible. "
    "Dry runs need a Flex, Premium, or On-Prem plan."
)


@dataclass
class ResolvedBackend:
    """A backend the instance can use, and the SDK object for it."""

    name: str
    instance_crn: str
    sdk_backend: Any


class SubmitError(Exception):
    """The service refused a real submit."""

    def content(self) -> dict[str, str]:
        """The tool's error answer."""
        return {"error": "submit_failed", "message": str(self)[:_MESSAGE_CHARS]}


def _text(error: Exception) -> str:
    # QiskitError.__str__ returns the repr of its message, so read the message itself.
    return str(getattr(error, "message", None) or error)


def _unavailable(reason: str, message: str, job_id: str | None) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "message": message[:_MESSAGE_CHARS],
        "dry_run_job_id": job_id,
    }


def _backend_unavailable(name: str, error: Exception) -> ExecutionInputError:
    return ExecutionInputError(
        "backend_unavailable", f"Could not read {name} from the service: {_text(error)}"
    )


class ExecutorGateway:
    """One ``QiskitRuntimeService`` per instance, created on first use."""

    def __init__(
        self,
        api_key: str,
        service_factory: Callable[..., Any] | None = None,
        *,
        cloud_domain: str | None = None,
        quantum_api_base_url: str = _PRODUCTION_QUANTUM_API_BASE_URL,
    ) -> None:
        """Set up the gateway.

        Args:
            api_key: The IBM Cloud API key.
            service_factory: Builds a service; ``QiskitRuntimeService`` unless a test passes one.
            cloud_domain: ``IBM_CLOUD_API_BASE_URL``, such as ``example.cloud.ibm.com``. The SDK
                derives its IAM, Resource Controller, and Quantum Compute hosts from it.
            quantum_api_base_url: ``IBM_QUANTUM_API_BASE_URL``. If it is not the production
                URL, a resolver sends the SDK's Quantum Compute calls there, with the instance's
                region as a host prefix, as the other tools do.
        """
        self._api_key = api_key
        self._factory = service_factory or QiskitRuntimeService
        self._service_kwargs: dict[str, Any] = {}
        if cloud_domain:
            domain = cloud_domain.split("://", 1)[-1].strip("/")
            self._service_kwargs["url"] = f"https://{domain}"
        if quantum_api_base_url.rstrip("/") != _PRODUCTION_QUANTUM_API_BASE_URL:
            base = quantum_api_base_url.rstrip("/")

            def resolve(
                _url: str, instance: str, _private: bool | None = False, _channel: str = ""
            ) -> str:
                region = region_from_crn(instance) or DEFAULT_REGION
                return f"{region_base_url(region, base)}/v1"

            self._service_kwargs["url_resolver"] = resolve
        self._services: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def _service(self, instance_crn: str) -> Any:
        # The SDK builds its API host from the CRN region and does not check it.
        try:
            validate_instance_crn(instance_crn)
        except InvalidPathValueError as error:
            raise ExecutionInputError("invalid_arguments", error.body["message"]) from error
        async with self._lock:
            if instance_crn not in self._services:
                try:
                    self._services[instance_crn] = await asyncio.to_thread(
                        self._factory,
                        channel="ibm_quantum_platform",
                        token=self._api_key,
                        instance=instance_crn,
                        **self._service_kwargs,
                    )
                except IBMError as error:
                    raise ExecutionInputError(
                        "instance_unavailable",
                        f"Could not use instance {instance_crn}: {_text(error)}",
                    ) from error
            return self._services[instance_crn]

    async def backend(self, name: str, instance_crn: str) -> ResolvedBackend:
        """The backend, if the instance can use it and it is accepting jobs."""
        service = await self._service(instance_crn)
        try:
            sdk_backend = await asyncio.to_thread(service.backend, name)
        except QiskitBackendNotFoundError as error:
            raise ExecutionInputError(
                "backend_not_found",
                f"The instance cannot use {name}. backend_list lists the ones it can.",
            ) from error
        except IBMError as error:
            raise _backend_unavailable(name, error) from error
        try:
            status = await asyncio.to_thread(sdk_backend.status)
        except IBMError as error:
            raise _backend_unavailable(name, error) from error
        if not status.operational or status.status_msg != "active":
            raise ExecutionInputError(
                "backend_not_available",
                f"{name} is not accepting jobs now ({status.status_msg}).",
            )
        return ResolvedBackend(name, instance_crn, sdk_backend)

    def _executor(self, backend: ResolvedBackend, request: ExecutorRequest) -> Any:
        return Executor(
            mode=backend.sdk_backend,
            options={
                "max_execution_time": request.max_execution_time,
                "environment": {"job_tags": [MCP_JOB_TAG]},
            },
        )

    async def dry_run(
        self,
        prepared: PreparedProgram,
        backend: ResolvedBackend,
        request: ExecutorRequest,
        *,
        timeout: float,
    ) -> dict[str, Any]:
        """Run the program on the backend's mock device, and read the RU it would charge."""
        executor = self._executor(backend, request)
        try:
            job = await asyncio.to_thread(executor.run, prepared.program, dry_run=True)
        except QiskitBackendNotFoundError as error:
            if "dry_run" not in str(error):
                raise
            return _unavailable("plan_has_no_dry_run", _NO_DRY_RUN, None)
        except IBMError as error:
            return _unavailable("dry_run_failed", _text(error), None)
        job_id = str(job.job_id())
        started = time.monotonic()
        try:
            await asyncio.to_thread(job.wait_for_final_state, timeout)
        except RuntimeJobTimeoutError:
            return _unavailable(
                "dry_run_timed_out",
                f"The dry run did not finish in {timeout:g} s; it keeps running as job {job_id}.",
                job_id,
            )
        except IBMError as error:
            return _unavailable("dry_run_failed", _text(error), job_id)
        # A dry run cannot create a real job, so any failure from here on is a failed estimate.
        try:
            return await self._outcome(job, job_id, timeout - (time.monotonic() - started))
        except Exception as error:
            return _unavailable(
                "dry_run_failed", f"Could not read the dry run's outcome: {_text(error)}", job_id
            )

    async def _outcome(self, job: Any, job_id: str, time_left: float) -> dict[str, Any]:
        """The estimate from a finished dry run, polling its usage for ``time_left`` s (10 s min)."""
        if await asyncio.to_thread(job.status) != "DONE":
            message = await asyncio.to_thread(job.error_message)
            return _unavailable("dry_run_failed", message or "The dry run failed.", job_id)
        usage = await self._final_usage(job, max(time_left, _MIN_USAGE_WAIT))
        if usage is None:
            return _unavailable("usage_pending", _USAGE_PENDING, job_id)
        return {"available": True, "usage_ru": usage, "dry_run_job_id": job_id}

    async def _final_usage(self, job: Any, wait: float) -> float | None:
        """The job's RU once its usage is final, or None if it is not final within ``wait`` s.

        ``job.usage()`` returns 0 while the usage is still pending, so read the metrics.
        """
        deadline = time.monotonic() + wait
        while True:
            metrics = await asyncio.to_thread(job.metrics)
            usage = metrics.get("usage") if isinstance(metrics, dict) else None
            usage = usage if isinstance(usage, dict) else {}
            if usage.get("status") != "pending":
                value = usage.get("value")
                return float(value) if isinstance(value, int | float) else None
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(_USAGE_POLL_SECONDS)

    async def submit(
        self, prepared: PreparedProgram, backend: ResolvedBackend, request: ExecutorRequest
    ) -> str:
        """Submit the real job, and return its id."""
        executor = self._executor(backend, request)
        try:
            job = await asyncio.to_thread(executor.run, prepared.program)
        except IBMError as error:
            raise SubmitError(_text(error)) from error
        return str(job.job_id())
