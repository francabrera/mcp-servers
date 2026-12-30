# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Tests for domains/usage_metrics.py: names for the metric ids in usage.details."""

from __future__ import annotations

import copy
from typing import Any

from qiskit_ibm_runtime_mcp_server.domains.usage_metrics import name_usage_metrics


_QPU_METRIC = "caffe3ca-729c-5750-8777-df63bbf8bfd9"
_UNKNOWN_METRIC = "fda4faf1-fae5-500c-903e-e8d965b55267"


def _usage(metric_id: str) -> dict[str, Any]:
    """A usage object as the API returns it (from a real batch record)."""
    return {
        "qpu_charge_time_seconds": 13,
        "value": 0.216671,
        "unit": "resource_units",
        "status": "complete",
        "details": [
            {"value": 0.216671, "unit": "resource_units", "metric": {"id": metric_id, "value": 13}}
        ],
    }


class TestNameUsageMetrics:
    def test_names_a_known_qpu_metric(self) -> None:
        result = name_usage_metrics({"id": "w1", "usage": _usage(_QPU_METRIC)})

        assert result["usage"]["details"][0]["metric"] == {
            "id": _QPU_METRIC,
            "value": 13,
            "name": "quantum_200q",
        }
        assert list(result["usage"]) == list(_usage(_QPU_METRIC))

    def test_matches_the_id_case_insensitively(self) -> None:
        result = name_usage_metrics({"usage": _usage(_QPU_METRIC.upper())})

        assert result["usage"]["details"][0]["metric"]["name"] == "quantum_200q"

    def test_leaves_an_unknown_metric_without_a_name(self) -> None:
        record = {"usage": _usage(_UNKNOWN_METRIC)}

        assert name_usage_metrics(record) == record

    def test_names_nested_records_and_does_not_modify_the_input(self) -> None:
        session = {
            "usage": _usage(_QPU_METRIC),
            "jobs": {"jobs": [{"id": "j1", "usage": _usage(_QPU_METRIC)}], "count": 1},
        }
        before = copy.deepcopy(session)

        result = name_usage_metrics(session)

        assert session == before
        assert result["usage"]["details"][0]["metric"]["name"] == "quantum_200q"
        job_metric = result["jobs"]["jobs"][0]["usage"]["details"][0]["metric"]
        assert job_metric["name"] == "quantum_200q"

    def test_keeps_a_name_the_api_already_sent(self) -> None:
        usage = _usage(_QPU_METRIC)
        usage["details"][0]["metric"]["name"] = "from_api"

        result = name_usage_metrics({"usage": usage})

        assert result["usage"]["details"][0]["metric"]["name"] == "from_api"

    def test_ignores_other_shapes(self) -> None:
        odd = {
            "usage": {"details": ["text", {"metric": "not-a-dict"}, {"metric": {"id": 7}}]},
            "other": {"details": [{"metric": {"id": _QPU_METRIC}}]},
            "list": [1, None, "x"],
        }

        assert name_usage_metrics(odd) == odd
        assert name_usage_metrics([odd, 3]) == [odd, 3]
        assert name_usage_metrics(None) is None
