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
"""Names for the metric ids in ``usage.details``.

The API returns each usage detail with ``metric.id``, a UUID, and no name. Only the QPU metric
ids are listed here: all three are ``quantum_200q``, measured in seconds. Other ids, such as the
classical and license metrics of IBM Quantum Functions, are left without a name.
"""

from __future__ import annotations

from typing import Any


KNOWN_METRIC_NAMES: dict[str, str] = {
    "caffe3ca-729c-5750-8777-df63bbf8bfd9": "quantum_200q",
    "993d060c-30a4-42ab-bd77-e9a8156f041a": "quantum_200q",
    "3aa9f550-c254-4749-afb1-55fe03aa3c07": "quantum_200q",
}


def _named_detail(detail: Any) -> Any:
    if not isinstance(detail, dict):
        return detail
    metric = detail.get("metric")
    if not isinstance(metric, dict) or "name" in metric:
        return detail
    metric_id = metric.get("id")
    name = KNOWN_METRIC_NAMES.get(metric_id.lower()) if isinstance(metric_id, str) else None
    if name is None:
        return detail
    return {**detail, "metric": {**metric, "name": name}}


def name_usage_metrics(value: Any) -> Any:
    """Return ``value`` with ``metric.name`` added to each known metric in a ``usage.details``.

    Walks dicts and lists, so it covers a workload list, a session with its jobs, or a function
    with its workloads. Only a ``details`` list under a ``usage`` key is changed. The input is not
    modified.
    """
    if isinstance(value, list):
        return [name_usage_metrics(item) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key == "usage" and isinstance(item, dict) and isinstance(item.get("details"), list):
            named = {k: name_usage_metrics(v) for k, v in item.items() if k != "details"}
            named["details"] = [_named_detail(detail) for detail in item["details"]]
            # Keep the key order of the API's response.
            result[key] = {k: named[k] for k in item}
        else:
            result[key] = name_usage_metrics(item)
    return result
