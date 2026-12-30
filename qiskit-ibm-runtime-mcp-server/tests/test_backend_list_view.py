# This code is part of Qiskit.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Tests for the ``view`` parameter of ``list_backends``."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.backends import (
    NoInstanceForBackendError,
    get_backend_instances,
    list_backends,
    resolve_backend_instance,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.example.com"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}
_BACKENDS_URL = f"{_RUNTIME_BASE_URL}/v1/backends"

_A = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
_B = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"
_C = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i3::"


def _device(name: str, **extra: Any) -> dict[str, Any]:
    """A device as ``GET /v1/backends`` returns it."""
    return {
        "name": name,
        "status": {"name": "online"},
        "qubits": 120,
        "physical_qubits": 458,
        "processor_type": {"family": "Nighthawk", "revision": "2"},
        "queue_length": 0,
        **extra,
    }


@pytest.fixture
def call() -> Any:
    """Call ``list_backends`` for the given instances against a mocked API."""

    async def _call(crns: list[str], **kwargs: Any) -> Any:
        provider = AsyncMock()
        provider.get_token.return_value = "tok-123"
        provider.get_account_id.return_value = "account-1"
        provider.get_iam_id.return_value = "iam-id-1"
        async with httpx.AsyncClient() as http:
            client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
            other = RuntimeClient(
                http, provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
            )
            policy_client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS)
            return await list_backends(
                client,
                _DEFAULT_HEADERS,
                other,
                "resource-id-1",
                TtlCache(ttl_seconds=300),
                policy_client,
                provider,
                TtlCache(ttl_seconds=30),
                instance_crns=crns,
                **kwargs,
            )

    return _call


def _serve(by_crn: dict[str, Any], *, multi: bool = True) -> respx.Route:
    """Answer ``GET /v1/backends`` per ``Service-CRN``. A value that is an int is a status code.

    A comma-separated ``Service-CRN`` is answered like the API does: one entry per backend, with
    the fields of the first instance that lists it and ``instances`` naming every CRN that does.
    If any CRN in it fails, the whole request fails with that status, as a 403 from the gateway
    does. With ``multi=False`` such a request gets a 404, like a region where the API does not
    support several CRNs.
    """

    def reply(request: httpx.Request) -> httpx.Response:
        crns = request.headers["Service-CRN"].split(",")
        if len(crns) == 1:
            value = by_crn[crns[0]]
            if isinstance(value, int):
                return httpx.Response(value, json={"error": "boom"})
            return httpx.Response(200, json=value)
        if not multi:
            return httpx.Response(404, json={"errors": [{"code": 1279}]})
        merged: dict[str, dict[str, Any]] = {}
        for crn in crns:
            value = by_crn[crn]
            if isinstance(value, int):
                return httpx.Response(value, json={"error": "boom"})
            for device in value.get("devices") or []:
                merged.setdefault(device["name"], {**device, "instances": []})
                merged[device["name"]]["instances"].append(crn)
        return httpx.Response(200, json={"devices": [merged[n] for n in sorted(merged)]})

    return respx.get(_BACKENDS_URL).mock(side_effect=reply)


class TestBackendsView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_is_the_default_and_has_no_per_instance_device_lists(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}})

        result = await call([_A])

        assert result["view"] == "backends"
        assert "instances" not in result
        assert [device["name"] for device in result["devices"]] == ["ibm_a"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_backend_listed_by_several_instances_appears_once_with_all_of_them(
        self, call: Any
    ) -> None:
        _serve(
            {
                _A: {"devices": [_device("ibm_a")]},
                _B: {"devices": [_device("ibm_a"), _device("ibm_b")]},
                _C: {"devices": [_device("ibm_b")]},
            }
        )

        result = await call([_A, _B, _C])

        by_name = {device["name"]: device for device in result["devices"]}
        assert by_name["ibm_a"]["instance_count"] == 2
        assert by_name["ibm_b"]["instance_count"] == 2
        assert result["instances_queried"] == 3

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_return_instance_crns_or_pick_an_instance(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}})

        (device,) = (await call([_A, _B]))["devices"]

        assert "instance_crns" not in device
        assert "instance_crn" not in device
        assert _A not in json.dumps(device)

    @pytest.mark.asyncio
    @respx.mock
    async def test_keeps_the_device_fields_once(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}})

        (device,) = (await call([_A, _B]))["devices"]

        assert device == {**_device("ibm_a"), "instance_count": 2}

    @pytest.mark.asyncio
    @respx.mock
    async def test_devices_are_sorted_by_name(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_z"), _device("ibm_b")]}, _B: {"devices": []}})

        result = await call([_A, _B])

        assert [device["name"] for device in result["devices"]] == ["ibm_b", "ibm_z"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_names_the_fields_that_differ_between_instances_and_keeps_the_first(
        self, call: Any
    ) -> None:
        # Only the per-instance requests can disagree: a multi-CRN answer has one entry per
        # backend.
        _serve(
            {
                _A: {"devices": [_device("ibm_a", queue_length=1)]},
                _B: {"devices": [_device("ibm_a", queue_length=7, status={"name": "paused"})]},
            },
            multi=False,
        )

        (device,) = (await call([_A, _B]))["devices"]

        assert device["queue_length"] == 1
        assert device["status"] == {"name": "online"}
        assert device["differs_by_instance"] == ["queue_length", "status"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_identical_entries_have_no_differs_by_instance(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}})

        (device,) = (await call([_A, _B]))["devices"]

        assert "differs_by_instance" not in device

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_instance_is_reported_and_the_others_are_still_listed(
        self, call: Any
    ) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: 500})

        result = await call([_A, _B])

        assert [device["name"] for device in result["devices"]] == ["ibm_a"]
        (failed,) = result["failed_instances"]
        assert failed["instance_crn"] == _B
        assert failed["error"]["status"] == 500
        assert result["instances_queried"] == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_no_failures_gives_an_empty_failed_instances_list(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}})

        assert (await call([_A]))["failed_instances"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_null_and_missing_devices_are_an_empty_listing(self, call: Any) -> None:
        _serve({_A: {"devices": None}, _B: {}})

        result = await call([_A, _B])

        assert result["devices"] == []
        assert result["failed_instances"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_repeat_the_device_list_for_every_instance(self, call: Any) -> None:
        crns = [f"crn:v1:bluemix:public:quantum-computing:us-east:a/1:i{n}::" for n in range(20)]
        devices = [_device(f"ibm_{n}") for n in range(9)]
        _serve({crn: {"devices": devices} for crn in crns})

        compact = await call(crns)
        per_instance = await call(crns, view="instances")

        assert len(compact["devices"]) == 9
        # Each device is stored once, with a count instead of the instance CRNs.
        assert len(json.dumps(compact)) * 10 < len(json.dumps(per_instance))


_NOT_FOUND_BODY = {
    "errors": [
        {
            "code": 1279,
            "message": "Instance crn:x not found.",
            "solution": "Confirm the correct CRN. " * 20,
            "more_info": "https://cloud.ibm.com/apidocs/quantum-computing#error-handling",
        }
    ],
    "trace": "8bc57107-8c91-4cb0-b6d9-f38e62c62dde",
}


def _serve_errors(by_crn: dict[str, tuple[int, Any]]) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        status, body = by_crn[request.headers["Service-CRN"]]
        return httpx.Response(status, json=body)

    respx.get(_BACKENDS_URL).mock(side_effect=reply)


class TestFailedInstancesAreBrief:
    """The compact outputs say what failed, not the API's whole error body for every instance."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_api_error_keeps_the_status_and_the_first_message_only(
        self, call: Any
    ) -> None:
        _serve_errors({_A: (404, _NOT_FOUND_BODY)})

        (failed,) = (await call([_A]))["failed_instances"]

        assert failed["instance_crn"] == _A
        assert failed["error"] == {
            "message": "404 Not Found",
            "status": 404,
            "detail": "Instance crn:x not found.",
        }
        text = json.dumps(failed)
        assert "solution" not in text and "more_info" not in text and "trace" not in text

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_message_body_is_used_as_the_detail(self, call: Any) -> None:
        _serve_errors({_A: (400, {"error": "region_skipped", "message": "The region is skipped."})})

        (failed,) = (await call([_A]))["failed_instances"]

        assert failed["error"]["detail"] == "The region is skipped."

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_error_without_a_readable_body_has_no_detail(self, call: Any) -> None:
        _serve_errors({_A: (500, ["not", "a", "dict"])})

        (failed,) = (await call([_A]))["failed_instances"]

        assert failed["error"] == {"message": "500 Internal Server Error", "status": 500}

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_access_check_of_an_auth_error_is_kept(self, call: Any) -> None:
        # A 403 triggers the access check, which reads the caller's policies.
        _serve_errors({_A: (403, {"errors": [{"message": "Forbidden", "solution": "x" * 400}]})})
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )

        (failed,) = (await call([_A]))["failed_instances"]

        assert failed["error"]["status"] == 403
        assert failed["error"]["detail"] == "Forbidden"
        assert failed["error"]["access_check"] == {
            "checked_action": "quantum-computing.device.read",
            "allowed": False,
        }
        assert "x" * 400 not in json.dumps(failed)

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_timeout_keeps_its_message(self, call: Any) -> None:
        respx.get(_BACKENDS_URL).mock(side_effect=httpx.ReadTimeout(""))

        (failed,) = (await call([_A]))["failed_instances"]

        assert "ReadTimeout" in failed["error"]["message"]
        assert "status" not in failed["error"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_instances_view_still_has_the_full_error(self, call: Any) -> None:
        _serve_errors({_A: (404, _NOT_FOUND_BODY)})

        result = await call([_A], view="instances")

        (entry,) = result["instances"]
        assert entry["error"]["body"] == _NOT_FOUND_BODY

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_get_instances_is_brief_too(self, call_instances: Any) -> None:
        _serve_errors({_A: (404, _NOT_FOUND_BODY)})

        (failed,) = (await call_instances([_A]))["failed_instances"]

        assert failed["error"] == {
            "message": "404 Not Found",
            "status": 404,
            "detail": "Instance crn:x not found.",
        }


class TestInstancesView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_per_instance_listing_and_the_name_index(self, call: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_b")]}})

        result = await call([_A, _B], view="instances")

        assert [entry["instance_crn"] for entry in result["instances"]] == [_A, _B]
        assert result["instances"][0]["devices"] == [_device("ibm_a")]
        assert result["backends"] == {"ibm_a": [_A], "ibm_b": [_B]}
        assert "devices" not in result


class TestViewValidation:
    @pytest.mark.asyncio
    @respx.mock
    async def test_an_unknown_view_lists_the_valid_ones_without_calling_the_api(
        self, call: Any
    ) -> None:
        route = respx.get(_BACKENDS_URL).mock(return_value=httpx.Response(200, json={}))

        with pytest.raises(ValueError, match=r"view.*backends.*instances.*'bogus'"):
            await call([_A], view="bogus")

        assert not route.called


@pytest.fixture
def call_instances() -> Any:
    """Call ``get_backend_instances`` for the given instances against a mocked API."""

    async def _call(crns: list[str], backend: str = "ibm_a", **kwargs: Any) -> Any:
        provider = AsyncMock()
        provider.get_token.return_value = "tok-123"
        provider.get_account_id.return_value = "account-1"
        provider.get_iam_id.return_value = "iam-id-1"
        async with httpx.AsyncClient() as http:
            client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
            other = RuntimeClient(
                http, provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
            )
            policy_client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS)
            return await get_backend_instances(
                client,
                _DEFAULT_HEADERS,
                other,
                "resource-id-1",
                TtlCache(ttl_seconds=300),
                policy_client,
                provider,
                TtlCache(ttl_seconds=30),
                id=backend,
                instance_crns=crns,
                **kwargs,
            )

    return _call


class TestGetBackendInstances:
    @pytest.mark.asyncio
    @respx.mock
    async def test_lists_the_instances_that_can_use_the_backend_with_their_region(
        self, call_instances: Any
    ) -> None:
        _serve(
            {
                _A: {"devices": [_device("ibm_a")]},
                _B: {"devices": [_device("ibm_b")]},
                _C: {"devices": [_device("ibm_b"), _device("ibm_a")]},
            }
        )

        result = await call_instances([_A, _B, _C], backend="ibm_a")

        assert result["backend"] == "ibm_a"
        assert result["instances"] == [
            {"instance_crn": _A, "region": "us-east"},
            {"instance_crn": _C, "region": "us-east"},
        ]
        assert result["instance_count"] == 2
        assert result["instances_queried"] == 3
        assert result["failed_instances"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_backend_no_instance_lists_gives_an_empty_answer_not_an_error(
        self, call_instances: Any
    ) -> None:
        _serve({_A: {"devices": [_device("ibm_b")]}})

        result = await call_instances([_A], backend="ibm_a")

        assert result["instances"] == []
        assert result["instance_count"] == 0

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_instance_is_reported_so_an_empty_answer_is_not_taken_as_final(
        self, call_instances: Any
    ) -> None:
        _serve({_A: {"devices": [_device("ibm_a")]}, _B: 500})

        result = await call_instances([_A, _B], backend="ibm_a")

        assert [entry["instance_crn"] for entry in result["instances"]] == [_A]
        (failed,) = result["failed_instances"]
        assert failed["instance_crn"] == _B
        assert failed["error"]["status"] == 500

    @pytest.mark.asyncio
    @respx.mock
    async def test_matches_the_name_exactly(self, call_instances: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_a2"), _device("ibm_a_old")]}})

        assert (await call_instances([_A], backend="ibm_a"))["instances"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_null_devices_are_an_empty_listing(self, call_instances: Any) -> None:
        _serve({_A: {"devices": None}})

        assert (await call_instances([_A]))["instances"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_answer_stays_small_however_many_instances_list_other_backends(
        self, call_instances: Any
    ) -> None:
        crns = [f"crn:v1:bluemix:public:quantum-computing:us-east:a/1:i{n}::" for n in range(30)]
        _serve({crn: {"devices": [_device(f"ibm_{n}") for n in range(9)]} for crn in crns})

        result = await call_instances(crns, backend="ibm_3")

        assert result["instance_count"] == 30
        assert "ibm_4" not in json.dumps(result)


_EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:e1::"
_EU2 = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:e2::"
_EU_BACKENDS_URL = "https://eu-de.quantum.cloud.ibm.com/api/v1/backends"


def _sent_crns(route: respx.Route) -> list[list[str]]:
    """The ``Service-CRN`` of each request on ``route``, split into CRNs."""
    return [call.request.headers["Service-CRN"].split(",") for call in route.calls]


class TestOneRequestPerRegion:
    """The instances of a region are asked together, in one comma-separated ``Service-CRN``."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_one_request_for_the_instances_of_a_region(self, call: Any) -> None:
        route = _serve(
            {
                _A: {"devices": [_device("ibm_a")]},
                _B: {"devices": [_device("ibm_a"), _device("ibm_b")]},
                _C: {"devices": [_device("ibm_b")]},
            }
        )

        result = await call([_A, _B, _C], view="instances")

        assert _sent_crns(route) == [[_A, _B, _C]]
        assert result["backends"] == {"ibm_a": [_A, _B], "ibm_b": [_B, _C]}
        by_crn = {entry["instance_crn"]: entry for entry in result["instances"]}
        assert [d["name"] for d in by_crn[_B]["devices"]] == ["ibm_a", "ibm_b"]
        assert all("instances" not in d for e in result["instances"] for d in e["devices"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_one_request_per_region_to_that_region_host(self, call: Any) -> None:
        us_route = _serve(
            {_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}}
        )
        eu_route = respx.get(_EU_BACKENDS_URL).mock(
            return_value=httpx.Response(
                200, json={"devices": [{**_device("ibm_eu"), "instances": [_EU, _EU2]}]}
            )
        )

        result = await call([_A, _EU, _B, _EU2], view="instances")

        assert _sent_crns(us_route) == [[_A, _B]]
        assert _sent_crns(eu_route) == [[_EU, _EU2]]
        # The entries keep the order of the instances that were asked for.
        assert [entry["instance_crn"] for entry in result["instances"]] == [_A, _EU, _B, _EU2]
        assert result["backends"] == {"ibm_a": [_A, _B], "ibm_eu": [_EU, _EU2]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_single_instance_in_a_region_gets_the_single_crn_request(
        self, call: Any
    ) -> None:
        route = _serve({_A: {"devices": [_device("ibm_a")]}})

        await call([_A])

        assert _sent_crns(route) == [[_A]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_repeated_crn_is_asked_once(self, call: Any) -> None:
        route = _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}})

        result = await call([_A, _B, _A], view="instances")

        assert _sent_crns(route) == [[_A, _B]]
        assert [entry["instance_crn"] for entry in result["instances"]] == [_A, _B, _A]

    @pytest.mark.asyncio
    @respx.mock
    async def test_splits_a_large_region_into_batches_of_at_most_100(self, call: Any) -> None:
        crns = [f"crn:v1:bluemix:public:quantum-computing:us-east:a/1:i{n}::" for n in range(250)]
        route = _serve({crn: {"devices": [_device("ibm_a")]} for crn in crns})

        result = await call(crns)

        assert sorted(len(batch) for batch in _sent_crns(route)) == [50, 100, 100]
        assert result["devices"][0]["instance_count"] == 250

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_the_batch_answer(self) -> None:
        provider = AsyncMock()
        provider.get_token.return_value = "tok-123"
        route = _serve({_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_a")]}})
        cache: TtlCache[str, Any] = TtlCache(ttl_seconds=30)

        async with httpx.AsyncClient() as http:
            client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
            other = RuntimeClient(
                http, provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
            )
            for _ in range(2):
                await list_backends(
                    client,
                    _DEFAULT_HEADERS,
                    other,
                    "resource-id-1",
                    TtlCache(ttl_seconds=300),
                    other,
                    provider,
                    cache,
                    instance_crns=[_A, _B],
                )

        assert route.call_count == 1


class TestBatchFallback:
    """When one request for the region cannot answer for every instance, each one is asked."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_refused_batch_falls_back_to_one_request_per_instance(self, call: Any) -> None:
        route = _serve({_A: {"devices": [_device("ibm_a")]}, _B: 403, _C: {"devices": []}})

        result = await call([_A, _B, _C])

        assert _sent_crns(route)[0] == [_A, _B, _C]
        assert sorted(_sent_crns(route)[1:]) == [[_A], [_B], [_C]]
        assert [device["name"] for device in result["devices"]] == ["ibm_a"]
        (failed,) = result["failed_instances"]
        assert failed["instance_crn"] == _B
        assert failed["error"]["status"] == 403

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_region_without_multi_crn_support_falls_back(self, call: Any) -> None:
        route = _serve(
            {_A: {"devices": [_device("ibm_a")]}, _B: {"devices": [_device("ibm_b")]}},
            multi=False,
        )

        result = await call([_A, _B], view="instances")

        assert route.call_count == 3
        assert result["backends"] == {"ibm_a": [_A], "ibm_b": [_B]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_answer_without_instances_per_device_falls_back(self, call: Any) -> None:
        """An API that ignores the extra CRNs answers in the single-instance format."""

        def reply(request: httpx.Request) -> httpx.Response:
            first = request.headers["Service-CRN"].split(",")[0]
            return httpx.Response(200, json={"devices": [_device(f"ibm_{first[-3]}")]})

        route = respx.get(_BACKENDS_URL).mock(side_effect=reply)

        result = await call([_A, _B], view="instances")

        assert route.call_count == 3
        assert result["backends"] == {"ibm_1": [_A], "ibm_2": [_B]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_instance_no_device_lists_is_asked_on_its_own(self, call: Any) -> None:
        route = _serve(
            {
                _A: {"devices": [_device("ibm_a")]},
                _B: {"devices": [_device("ibm_a")]},
                _C: {"devices": []},
            }
        )

        result = await call([_A, _B, _C], view="instances")

        assert _sent_crns(route) == [[_A, _B, _C], [_C]]
        assert result["instances"][2] == {"instance_crn": _C, "region": "us-east", "devices": []}

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_batch_timeout_is_reported_for_each_instance_and_not_retried(
        self, call: Any
    ) -> None:
        route = respx.get(_BACKENDS_URL).mock(side_effect=httpx.ReadTimeout("slow"))

        result = await call([_A, _B])

        assert route.call_count == 1
        assert [failed["instance_crn"] for failed in result["failed_instances"]] == [_A, _B]
        assert all("ReadTimeout" in f["error"]["message"] for f in result["failed_instances"])


_NO_DEFAULT_HEADERS = {"Authorization": "apikey k", "IBM-API-Version": "2024-01-01"}


@pytest.fixture
def resolve() -> Any:
    """Call ``resolve_backend_instance`` over an account whose instances are ``account``."""

    async def _call(
        backend: str,
        *,
        account: list[str],
        instance_crn: str | None = None,
        headers: dict[str, str] = _NO_DEFAULT_HEADERS,
    ) -> Any:
        provider = AsyncMock()
        provider.get_token.return_value = "tok-123"
        provider.get_account_id.return_value = "account-1"
        provider.get_iam_id.return_value = "iam-id-1"
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": c} for c in account]})
        )
        async with httpx.AsyncClient() as http:
            client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, headers)
            other = RuntimeClient(
                http, provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
            )
            policy_client = RuntimeClient(http, provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS)
            return await resolve_backend_instance(
                client,
                headers,
                other,
                "resource-id-1",
                TtlCache(ttl_seconds=300),
                policy_client,
                provider,
                TtlCache(ttl_seconds=30),
                id=backend,
                instance_crn=instance_crn,
            )

    return _call


class TestResolveBackendInstance:
    @pytest.mark.asyncio
    @respx.mock
    async def test_an_explicit_instance_crn_wins_without_a_lookup(self, resolve: Any) -> None:
        route = _serve({_A: {"devices": [_device("ibm_a")]}})

        assert await resolve("ibm_a", account=[_A], instance_crn=_B) is None
        assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_default_instance_wins_without_a_lookup(self, resolve: Any) -> None:
        route = _serve({_A: {"devices": [_device("ibm_a")]}})

        assert await resolve("ibm_a", account=[_A], headers=_DEFAULT_HEADERS) is None
        assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_picks_the_first_instance_that_lists_the_backend_and_says_so(
        self, resolve: Any
    ) -> None:
        _serve(
            {
                _A: {"devices": [_device("ibm_b")]},
                _B: {"devices": [_device("ibm_a")]},
                _C: {"devices": [_device("ibm_a")]},
            }
        )

        picked = await resolve("ibm_a", account=[_A, _B, _C])

        assert picked["instance_crn"] == _B
        assert "first of the 2 instance(s) that can use ibm_a" in picked["instance_note"]
        assert "same" in picked["instance_note"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_no_instance_lists_the_backend_is_a_clear_error(self, resolve: Any) -> None:
        _serve({_A: {"devices": [_device("ibm_b")]}, _B: 403})

        with pytest.raises(NoInstanceForBackendError) as error:
            await resolve("ibm_a", account=[_A, _B])

        body = error.value.body
        assert error.value.status == 404
        assert body["error"] == "no_instance_for_backend"
        assert body["backend"] == "ibm_a"
        assert body["instances_queried"] == 2
        assert [entry["instance_crn"] for entry in body["failed_instances"]] == [_B]
        assert "1 instance(s) could not be checked" in body["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_empty_account_is_the_same_error(self, resolve: Any) -> None:
        with pytest.raises(NoInstanceForBackendError) as error:
            await resolve("ibm_a", account=[])

        assert error.value.body["instances_queried"] == 0
        assert "could not be checked" not in error.value.body["message"]
