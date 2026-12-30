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
"""The regions an account can use, from the IBM Cloud Global Catalog.

Account-scoped Quantum Compute APIs, such as analytics, answer for one region per regional host, and
there is no global endpoint. So a caller must ask each region the account can use. The account's
current instances do not give that set: a region whose instances were all deleted still has
usage. The Global Catalog does: it lists the IBM Quantum plans visible to the account, and each
plan's deployments, one per region where the plan can be provisioned.
"""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.ibm_runtime import region_from_crn


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


# The largest page the Global Catalog returns for a child listing.
_PAGE_LIMIT = 100

# The most pages read per listing, as a guard against a catalog that never says it is done.
_MAX_PAGES = 50

# A zone suffix on a location name, for example the "-1" of "eu-de-1".
_ZONE_SUFFIX = re.compile(r"-\d+$")

# Catalog locations that are not a region, so have no regional Runtime host.
_NOT_A_REGION = frozenset({"", "global"})


def catalog_location_to_region(location: str) -> str | None:
    """Map a Global Catalog deployment location to a Runtime region name.

    The catalog names a deployment's location with the IBM Cloud region id, for example
    ``us-east`` or ``eu-de``. Those are the same names that the Quantum Compute API uses for its regional
    hosts (``eu-de`` -> ``eu-de.quantum.cloud.ibm.com``, see ``region_base_url``) and that
    instance CRNs carry. So the mapping is the identity, in lower case, with a zone suffix such as
    ``eu-de-1`` cut back to its region. ``global`` and an empty location are not regions and map to
    ``None``.

    Args:
        location: The deployment's ``metadata.deployment.location``, or the location segment of
            its ``target_crn``.

    Returns:
        The Runtime region name, or ``None``.
    """
    name = _ZONE_SUFFIX.sub("", location.strip().lower())
    return None if name in _NOT_A_REGION else name


async def _list_children(
    catalog_client: RuntimeClient, parent_id: str, kind: str, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Read every page of ``GET /{parent_id}/{kind}``."""
    resources: list[dict[str, Any]] = []
    offset = 0
    for _ in range(_MAX_PAGES):
        page = await catalog_client.request(
            "GET",
            f"/{parent_id}/{kind}",
            require_instance=False,
            params={**params, "_limit": _PAGE_LIMIT, "_offset": offset},
        )
        batch = list(page.get("resources") or [])
        resources.extend(batch)
        offset += len(batch)
        if not batch or offset >= int(page.get("count") or 0):
            break
    return resources


def _deployment_region(deployment: dict[str, Any]) -> str | None:
    details = (deployment.get("metadata") or {}).get("deployment") or {}
    location = details.get("location") or region_from_crn(details.get("target_crn") or "") or ""
    return catalog_location_to_region(location)


async def list_account_regions(
    catalog_client: RuntimeClient,
    resource_id: str,
    account_id: str,
    cache: TtlCache[str, list[str]],
    *,
    skip_regions: frozenset[str] = frozenset(),
) -> list[str]:
    """Return the Runtime regions where the account can use IBM Quantum, sorted.

    Lists the service's plans visible to the account (``GET /{resource_id}/plan?account=``), then
    each plan's deployments (``GET /{plan_id}/deployment?account=&include=metadata.deployment``),
    and collects the distinct deployment locations. Both listings are paged. The result is cached
    per account for as long as ``cache`` keeps entries (1 hour in the server).

    Args:
        catalog_client: The IBM Cloud Global Catalog API client.
        resource_id: The IBM Quantum service's Global Catalog entry id.
        account_id: The account whose view of the catalog to use.
        cache: A TTL cache keyed by account id. A failed lookup is not cached.
        skip_regions: Regions to leave out (``IBM_QUANTUM_MCP_SKIP_REGIONS``), in lower case.

    Returns:
        The region names, for example ``["eu-de", "us-east"]``.

    Raises:
        ApiError: If a catalog call fails. Callers fall back to another region source.
    """

    async def _load() -> list[str]:
        scope = {"account": account_id}
        plans = await _list_children(catalog_client, resource_id, "plan", scope)
        deployments = await asyncio.gather(
            *(
                _list_children(
                    catalog_client,
                    plan["id"],
                    "deployment",
                    {**scope, "include": "metadata.deployment"},
                )
                for plan in plans
                if plan.get("id")
            )
        )
        regions = {_deployment_region(item) for batch in deployments for item in batch}
        return sorted(region for region in regions if region)

    regions = await cache.get(account_id, _load)
    return [region for region in regions if region not in skip_regions]
