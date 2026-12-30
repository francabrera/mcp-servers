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
"""Tests for docs_list: the documentation's sections and tables of contents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import respx
from fastmcp import Client, FastMCP
from mcp.shared.exceptions import MCPError

from qiskit_ibm_runtime_mcp_server.domains import docs_toc
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError
from qiskit_ibm_runtime_mcp_server.server import (
    _Clients,
    _PublicClients,
    _register_public_tools,
    _register_tools,
)
from qiskit_ibm_runtime_mcp_server.utils import EnvironmentVariables, TtlCache


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_BASE = "https://quantum.cloud.ibm.com"
_SITEMAP = f"{_BASE}/docs/sitemap-0.xml"
_TOC = f"{_BASE}/endpoints-docs-learning/api/toc/docs/en"

_PAGES = [
    "api",  # the API index: its packages are listed under api, and it has no Markdown page
    "tutorials",
    "tutorials/grover",
    "tutorials/qaoa",
    "guides",
    "guides/install",
    "guides/transpile",
    "guides/1.4/old-page",  # versioned: ignored
    "accessibility",
    "errors",
    "api/qiskit",
    "api/qiskit/circuit",
    "api/qiskit/1.4/circuit",  # versioned: ignored
    "api/qiskit/dev/circuit",  # versioned: ignored
    "api/qiskit-ibm-runtime",
    "tools/samplomatic/index",
    "tools/samplomatic/install",
    "functions/qunova-chemistry",
]


def _sitemap(pages: list[str]) -> str:
    entries = "".join(f"<url><loc>{_BASE}/docs/en/{page}</loc></url>" for page in pages)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>'
    )


def _toc(title: str, children: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "type": "default",
        "path": "/docs/en/x",
        "toc": {"title": title, "children": children},
        **extra,
    }


_TUTORIALS_TOC = _toc(
    "Tutorials",
    [
        {"title": "Overview", "url": "/docs/tutorials"},
        {
            "title": "Algorithms",
            "children": [
                {"title": "Grover's algorithm", "url": "/docs/tutorials/grover", "isNew": True},
                {
                    "title": "Optimization",
                    "children": [{"title": "QAOA", "url": "/docs/tutorials/qaoa"}],
                },
            ],
        },
        {"title": "", "children": [{"title": "Elsewhere", "url": "https://example.org/x"}]},
    ],
)


def _serve(pages: list[str] | None = None) -> dict[str, respx.Route]:
    routes = {
        "sitemap": respx.get(_SITEMAP).mock(
            return_value=httpx.Response(200, text=_sitemap(pages or _PAGES))
        ),
        "tutorials": respx.get(f"{_TOC}/tutorials").mock(
            return_value=httpx.Response(200, json=_TUTORIALS_TOC)
        ),
        "guides": respx.get(f"{_TOC}/guides").mock(
            return_value=httpx.Response(200, json=_toc("Guides", []))
        ),
        "api/qiskit": respx.get(f"{_TOC}/api/qiskit").mock(
            return_value=httpx.Response(
                200,
                json=_toc(
                    "Qiskit SDK",
                    [{"title": "Circuit", "url": "/docs/api/qiskit/circuit"}],
                    package={"name": "qiskit", "version": "2.3.0", "versions": [{"version": "1"}]},
                ),
            )
        ),
        "tools/samplomatic": respx.get(f"{_TOC}/tools/samplomatic").mock(
            return_value=httpx.Response(
                200,
                json=_toc(
                    "Samplomatic 0.21",
                    [{"title": "Install", "url": "/docs/tools/samplomatic/install"}],
                    parentUrl="/docs/guides",
                ),
            )
        ),
    }
    respx.get(url__startswith=f"{_TOC}/").mock(
        return_value=httpx.Response(404, json={"code": "notFound", "message": "Not Found"})
    )
    return routes


def _cache() -> TtlCache[str, Any]:
    return TtlCache(ttl_seconds=3600, max_entries=64)


class TestSections:
    @respx.mock
    async def test_groups_and_counts_the_unversioned_pages(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache())

        assert result["docs"] == [
            {"section": "guides", "title": "Guides", "page_count": 3},
            {"section": "tutorials", "title": "Tutorials", "page_count": 3},
        ]
        assert result["single_pages"] == [
            {"path": "accessibility", "url": f"{_BASE}/docs/accessibility"},
            {"path": "errors", "url": f"{_BASE}/docs/errors"},
        ]
        assert result["api"] == [
            {"section": "api/qiskit", "page_count": 2},
            {"section": "api/qiskit-ibm-runtime", "page_count": 1},
        ]
        assert result["tools"] == [{"section": "tools/samplomatic", "page_count": 2}]
        assert result["functions"] == [{"section": "functions/qunova-chemistry", "page_count": 1}]
        assert result["page_count"] == 15

    @respx.mock
    async def test_a_title_that_cannot_be_read_is_none(self) -> None:
        _serve(["tutorials", "tutorials/a", "learn", "learn/b"])
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache())

        assert {"section": "learn", "title": None, "page_count": 2} in result["docs"]

    @respx.mock
    async def test_a_second_call_is_cached(self) -> None:
        routes = _serve()
        cache = _cache()
        async with httpx.AsyncClient() as http:
            first = await docs_toc.list_docs(http, _BASE, cache)
            calls = len(respx.calls)
            second = await docs_toc.list_docs(http, _BASE, cache)

        assert first == second
        assert len(respx.calls) == calls
        assert routes["sitemap"].call_count == 1

    @respx.mock
    async def test_sends_no_credentials(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            await docs_toc.list_docs(http, _BASE, _cache())
            await docs_toc.list_docs(http, _BASE, _cache(), section="tutorials")

        assert respx.calls
        for call in respx.calls:
            assert "Authorization" not in call.request.headers
            assert "Service-CRN" not in call.request.headers


class TestTableOfContents:
    @respx.mock
    async def test_flattens_the_tree(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache(), section="tutorials")

        assert result["section"] == "tutorials"
        assert result["title"] == "Tutorials"
        assert result["pages"] == [
            {"title": "Overview", "url": f"{_BASE}/docs/tutorials", "group": ""},
            {
                "title": "Grover's algorithm",
                "url": f"{_BASE}/docs/tutorials/grover",
                "group": "Algorithms",
                "new": True,
            },
            {
                "title": "QAOA",
                "url": f"{_BASE}/docs/tutorials/qaoa",
                "group": "Algorithms > Optimization",
            },
            {"title": "Elsewhere", "url": "https://example.org/x", "group": "", "readable": False},
        ]
        assert result["total_rows"] == 4
        assert result["truncated"] is False
        assert "package" not in result

    @respx.mock
    async def test_an_api_section_has_its_package(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache(), section="api/qiskit")

        assert result["package"] == {"name": "qiskit", "version": "2.3.0"}
        assert result["pages"] == [
            {"title": "Circuit", "url": f"{_BASE}/docs/api/qiskit/circuit", "group": ""}
        ]

    @respx.mock
    async def test_limit_truncates(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache(), section="tutorials", limit=2)

        assert [page["title"] for page in result["pages"]] == ["Overview", "Grover's algorithm"]
        assert result["total_rows"] == 4
        assert result["truncated"] is True

    @respx.mock
    async def test_a_leading_docs_path_is_accepted(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache(), section="/docs/en/tutorials/")

        assert result["section"] == "tutorials"

    @respx.mock
    async def test_an_unknown_section_suggests_close_matches(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            with pytest.raises(ApiError) as raised:
                await docs_toc.list_docs(http, _BASE, _cache(), section="tutorial")

        assert raised.value.status == 404
        assert raised.value.body["error"] == "section_not_found"
        assert "tutorials" in raised.value.body["close_matches"]
        assert "docs_list" in raised.value.body["message"]

    @respx.mock
    async def test_a_listed_section_without_a_toc_points_to_its_page(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            with pytest.raises(ApiError) as raised:
                await docs_toc.list_docs(http, _BASE, _cache(), section="api/qiskit-ibm-runtime")

        assert raised.value.body["error"] == "section_not_found"
        assert "docs_get_page" not in raised.value.body["message"]
        assert "docs_search" in raised.value.body["message"]
        assert "api/qiskit-ibm-runtime" not in raised.value.body["close_matches"]

    @respx.mock
    async def test_a_second_call_is_cached(self) -> None:
        routes = _serve()
        cache = _cache()
        async with httpx.AsyncClient() as http:
            await docs_toc.list_docs(http, _BASE, cache, section="tutorials")
            await docs_toc.list_docs(http, _BASE, cache, section="tutorials", limit=1)

        assert routes["tutorials"].call_count == 1

    @pytest.mark.parametrize(
        "section",
        ["", "a/b/c", "../x", "api/..", "Tutorials", "tools/x?y=1", "tools/x#y", "a b", "api/%2e"],
    )
    @respx.mock
    async def test_an_invalid_section_is_refused_without_a_request(self, section: str) -> None:
        async with httpx.AsyncClient() as http:
            with pytest.raises(ValueError, match="section"):
                await docs_toc.list_docs(http, _BASE, _cache(), section=section)

        assert not respx.calls

    @pytest.mark.parametrize("limit", [0, 1001])
    async def test_limit_is_checked(self, limit: int) -> None:
        async with httpx.AsyncClient() as http:
            with pytest.raises(ValueError, match="limit"):
                await docs_toc.list_docs(http, _BASE, _cache(), section="tutorials", limit=limit)


@pytest.fixture(params=["public", "authenticated"])
async def server(request: pytest.FixtureRequest) -> AsyncIterator[FastMCP]:
    mcp = FastMCP(name="x", version="0.1.0")
    if request.param == "public":
        public = _PublicClients(EnvironmentVariables.model_validate({}))
        _register_public_tools(mcp, public)
        yield mcp
        await public.aclose()
    else:
        clients = _Clients(EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "fake"}))
        _register_tools(mcp, clients)
        yield mcp
        await clients.aclose()


class TestToolAndResources:
    @respx.mock
    async def test_the_tool_and_the_resources_agree(self, server: FastMCP) -> None:
        _serve()
        async with Client(server) as client:
            listed = (await client.call_tool("docs_list", {})).structured_content
            toc = (await client.call_tool("docs_list", {"section": "tutorials"})).structured_content
            sections = await client.read_resource("docs://sections")
            tutorials = await client.read_resource("docs://sections/tutorials")
            samplomatic = await client.read_resource("docs://sections/tools/samplomatic")

        assert json.loads(sections[0].text) == listed
        assert json.loads(tutorials[0].text) == toc
        assert json.loads(samplomatic[0].text)["section"] == "tools/samplomatic"
        for call in respx.calls:
            assert "Authorization" not in call.request.headers

    @respx.mock
    async def test_errors_come_back_in_the_tool_result(self, server: FastMCP) -> None:
        _serve()
        async with Client(server) as client:
            unknown = await client.call_tool("docs_list", {"section": "tutorial"})
            invalid = await client.call_tool("docs_list", {"section": "../x"})

        assert unknown.structured_content["status"] == 404
        assert unknown.structured_content["body"]["error"] == "section_not_found"
        assert invalid.structured_content["error"] == "invalid_arguments"


_REST_TOC = _toc(
    "IBM Quantum Compute Service REST API",
    [
        {"title": "Overview", "url": "/docs/api/qiskit-runtime-rest"},
        {"title": "OpenAPI spec", "url": "https://quantum.cloud.ibm.com/api/openapi.json"},
        {"title": "Get versions", "url": "/docs/api/qiskit-runtime-rest/tags/versions#get"},
    ],
)


class TestRowsDocsGetPageCannotRead:
    @respx.mock
    async def test_rest_reference_rows_are_marked_and_the_section_has_a_note(self) -> None:
        respx.get(f"{_TOC}/api/qiskit-runtime-rest").mock(
            return_value=httpx.Response(200, json=_REST_TOC)
        )
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(
                http, _BASE, _cache(), section="api/qiskit-runtime-rest"
            )

        assert [page.get("readable", True) for page in result["pages"]] == [False, False, False]
        assert "OpenAPI" in result["note"]
        assert "docs_get_page" in result["note"]

    @respx.mock
    async def test_an_external_row_is_marked(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            result = await docs_toc.list_docs(http, _BASE, _cache(), section="tutorials")

        readable = {page["title"]: page.get("readable", True) for page in result["pages"]}
        assert readable == {
            "Overview": True,
            "Grover's algorithm": True,
            "QAOA": True,
            "Elsewhere": False,
        }
        assert "readable" not in result["pages"][0]


class TestBaseUrlWithATrailingSlash:
    @respx.mock
    async def test_the_sections_and_urls_are_the_same(self) -> None:
        _serve()
        async with httpx.AsyncClient() as http:
            listed = await docs_toc.list_docs(http, f"{_BASE}/", _cache())
            toc = await docs_toc.list_docs(http, f"{_BASE}/", _cache(), section="tutorials")

        assert listed["page_count"] == 15
        assert toc["pages"][0]["url"] == f"{_BASE}/docs/tutorials"
        assert all("//docs" not in call.request.url.path for call in respx.calls)


class TestFailuresAreNotCached:
    @respx.mock
    async def test_a_title_that_failed_is_read_again_next_time(self) -> None:
        _serve()
        guides = respx.get(f"{_TOC}/guides").mock(
            side_effect=[
                httpx.Response(500, json={"message": "down"}),
                httpx.Response(200, json=_toc("Guides", [])),
            ]
        )
        cache = _cache()
        async with httpx.AsyncClient() as http:
            first = await docs_toc.list_docs(http, _BASE, cache)
            second = await docs_toc.list_docs(http, _BASE, cache)

        titles = [
            {entry["section"]: entry["title"] for entry in r["docs"]} for r in (first, second)
        ]
        assert titles[0]["guides"] is None
        assert titles[1]["guides"] == "Guides"
        assert guides.call_count == 2

    @respx.mock
    async def test_a_sitemap_with_no_pages_is_an_error_and_is_not_cached(self) -> None:
        sitemap = respx.get(_SITEMAP).mock(
            side_effect=[
                httpx.Response(200, text="<urlset></urlset>"),
                httpx.Response(200, text=_sitemap(_PAGES)),
            ]
        )
        _serve_tocs_only()
        cache = _cache()
        async with httpx.AsyncClient() as http:
            with pytest.raises(ApiError) as raised:
                await docs_toc.list_docs(http, _BASE, cache)
            listed = await docs_toc.list_docs(http, _BASE, cache)

        assert raised.value.status == 502
        assert listed["page_count"] == 15
        assert sitemap.call_count == 2

    @pytest.mark.parametrize("failure", ["status", "transport"])
    @respx.mock
    async def test_a_sitemap_failure_is_an_api_error(self, failure: str) -> None:
        route = respx.get(_SITEMAP)
        if failure == "status":
            route.mock(return_value=httpx.Response(500, text="oops"))
        else:
            route.mock(side_effect=httpx.ConnectError("refused"))
        async with httpx.AsyncClient() as http:
            with pytest.raises(ApiError) as raised:
                await docs_toc.list_docs(http, _BASE, _cache())

        assert raised.value.status == (500 if failure == "status" else 0)


def _serve_tocs_only() -> None:
    for name, title in (("tutorials", "Tutorials"), ("guides", "Guides")):
        respx.get(f"{_TOC}/{name}").mock(return_value=httpx.Response(200, json=_toc(title, [])))
    respx.get(url__startswith=f"{_TOC}/").mock(return_value=httpx.Response(404, json={}))


class TestSitemapFailureThroughTheServer:
    @respx.mock
    async def test_the_tool_and_the_resource_report_it(self, server: FastMCP) -> None:
        respx.get(_SITEMAP).mock(return_value=httpx.Response(500, text="oops"))
        async with Client(server) as client:
            result = await client.call_tool("docs_list", {})
            with pytest.raises(MCPError):
                await client.read_resource("docs://sections")

        assert result.structured_content["status"] == 500


class TestResourcesReturnWholeTablesOfContents:
    @respx.mock
    async def test_a_long_toc_is_not_cut_at_200(self, server: FastMCP) -> None:
        rows = [{"title": f"p{i}", "url": f"/docs/api/big/p{i}"} for i in range(450)]
        respx.get(f"{_TOC}/api/big").mock(return_value=httpx.Response(200, json=_toc("Big", rows)))
        _serve()
        async with Client(server) as client:
            text = (await client.read_resource("docs://sections/api/big"))[0].text
            tool = (await client.call_tool("docs_list", {"section": "api/big"})).structured_content

        resource = json.loads(text)
        assert resource["total_rows"] == 450
        assert len(resource["pages"]) == 450
        assert resource["truncated"] is False
        assert len(tool["pages"]) == 200
