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
"""Tests for domains/docs.py: the docs_search and docs_get_page tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains import docs as docs_module
from qiskit_ibm_runtime_mcp_server.domains.docs import (
    _classify,
    _normalize_url,
    _parse_headings,
    get_docs_page,
    search_docs,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_BASE = "https://quantum.cloud.ibm.com"
_SEARCH_URL = f"{_BASE}/endpoints-docs-learning/api/search"
_FIXTURES = Path(__file__).parent / "fixtures"


def _fixture_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((_FIXTURES / name).read_text())
    return data


def _fixture_text(name: str) -> str:
    return (_FIXTURES / name).read_text()


def _hit(
    url: str,
    title: str = "Heading",
    text: str = "Some text",
    *,
    page_title: str = "Page",
    module: str = "documentation",
    section: str | None = "Guides",
    level: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "id": "docs_section-en-1",
        "url": url,
        "pageTitle": page_title,
        "module": module,
        "section": section,
        "language": "en",
        "title": title,
        "text": text,
        **extra,
    }
    if level is not None:
        hit["level"] = level
    return hit


def _guide(path: str, fragment: str = "", **kwargs: Any) -> dict[str, Any]:
    return _hit(f"{_BASE}/docs/en/guides/{path}{fragment}", **kwargs)


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def search_cache() -> TtlCache[str, Any]:
    return TtlCache(ttl_seconds=300, max_entries=128)


@pytest.fixture
def page_cache() -> TtlCache[str, Any]:
    return TtlCache(ttl_seconds=600, max_entries=32)


def _mock_search(hits: list[dict[str, Any]]) -> respx.Route:
    return respx.get(_SEARCH_URL).mock(
        return_value=httpx.Response(200, json={"results": hits, "githubLink": "x"})
    )


class TestClassify:
    @pytest.mark.parametrize(
        ("path", "kind"),
        [
            ("/docs/en/guides/set-optimization", "guide"),
            ("/docs/guides/set-optimization", "guide"),
            ("/docs/en/guides", "guide"),
            ("/docs/en/addons/qiskit-addon-paulice/guides/quickstart", "addon_guide"),
            ("/docs/en/tutorials/nishimori-phase-transition", "tutorial"),
            ("/docs/en/api/qiskit/qiskit.transpiler.TranspileLayout", "api_reference"),
            ("/docs/en/api/qiskit-ibm-runtime/release-notes", "release_notes"),
            ("/docs/en/api/qiskit-ibm-runtime/release-notes-0-40", "release_notes"),
            ("/docs/en/api/functions/some-function", "qiskit_function"),
            ("/docs/en/errors", "error_codes"),
            ("/docs/en/qiskit/transpile", "guide"),
            ("/docs/en/ibm-quantum-compute/estimator-noise-management", "guide"),
            ("/docs/en/ibm-quantum-platform/allocation-limits", "guide"),
            ("/docs/en/managed-workflows", "guide"),
            ("/docs/en/tools/qiskit-fermions/guides/lucj", "addon_guide"),
            ("/docs/en/functions/algorithmiq-tem/get-started", "qiskit_function"),
            ("/docs/en/something-else", "other"),
            ("/learning/en/courses/basics-of-quantum-information/exam", "course"),
            ("/learning/en/modules/computer-science/grovers", "learning_module"),
            ("/learning/en/other", "other"),
            ("/elsewhere", "other"),
        ],
    )
    def test_kind_from_path(self, path: str, kind: str) -> None:
        assert _classify(path) == kind


class TestSearchRequest:
    @pytest.mark.parametrize(
        ("category", "module"),
        [
            ("all", "all"),
            ("guides", "documentation"),
            ("tutorials", "tutorials"),
            ("api", "api"),
            ("learning", "learning"),
        ],
    )
    @respx.mock
    async def test_category_maps_to_module(
        self, http_client: httpx.AsyncClient, category: str, module: str
    ) -> None:
        route = _mock_search([])

        await search_docs(http_client, _BASE, None, query="x", category=category)

        params = route.calls.last.request.url.params
        assert params["module"] == module
        assert params["version"] == "1"
        assert params["language"] == "en"
        assert params["query"] == "x"
        assert "package" not in params

    @respx.mock
    async def test_sends_package_filters_and_no_credentials(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = _mock_search([])

        await search_docs(
            http_client,
            _BASE,
            None,
            query="finalize_options",
            category="api",
            package="qiskit-ibm-runtime",
            package_version="0.40",
        )

        request = route.calls.last.request
        assert request.url.params["package"] == "qiskit-ibm-runtime"
        assert request.url.params["package-version"] == "0.40"
        assert "authorization" not in request.headers

    @respx.mock
    async def test_base_url_override_is_used(self, http_client: httpx.AsyncClient) -> None:
        route = respx.get("https://quantum.stage.cloud.ibm.com/endpoints-docs-learning/api/search")
        route.mock(return_value=httpx.Response(200, json={"results": []}))

        await search_docs(http_client, "https://quantum.stage.cloud.ibm.com/", None, query="x")

        assert route.called

    @respx.mock
    async def test_upstream_400_raises_api_error(self, http_client: httpx.AsyncClient) -> None:
        respx.get(_SEARCH_URL).mock(
            return_value=httpx.Response(400, json={"code": "validationError"})
        )

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert excinfo.value.status == 400
        assert excinfo.value.body == {"code": "validationError"}

    @respx.mock
    async def test_transport_error_raises_api_error(self, http_client: httpx.AsyncClient) -> None:
        respx.get(_SEARCH_URL).mock(side_effect=httpx.ConnectError("boom"))

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert excinfo.value.status == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"query": ""},
            {"query": "   "},
            {"query": "x", "category": "modules"},
            {"query": "x", "limit": 0},
            {"query": "x", "limit": 51},
            {"query": "x", "matches_per_page": 0},
            {"query": "x", "matches_per_page": 11},
            {"query": "x", "package_version": "0.40"},
            {"query": "x", "package": "qiskit", "category": "guides"},
        ],
    )
    async def test_invalid_arguments_are_rejected(
        self, http_client: httpx.AsyncClient, kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match=r"."):
            await search_docs(http_client, _BASE, None, **kwargs)


@pytest.fixture
def retry_delays(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits before each retry instead of sleeping."""
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(docs_module.asyncio, "sleep", fake_sleep)
    return delays


@pytest.mark.usefixtures("retry_delays")
class TestTransportRetry:
    """A brief failure gets one more try after a short wait, and a clear error if that fails too."""

    @pytest.mark.parametrize(
        "error",
        [
            httpx.ReadTimeout("timed out"),
            httpx.ConnectTimeout("timed out"),
            httpx.ConnectError("connection refused"),
            httpx.ReadError("connection reset"),
            httpx.RemoteProtocolError("server disconnected"),
        ],
    )
    @respx.mock
    async def test_one_failure_is_retried_and_the_answer_returned(
        self, http_client: httpx.AsyncClient, error: httpx.HTTPError
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(
            side_effect=[error, httpx.Response(200, json={"results": [_guide("a")]})]
        )

        result = await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 2
        assert result["total_pages"] == 1

    @respx.mock
    async def test_two_timeouts_give_up_with_a_message_the_agent_can_act_on(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(side_effect=httpx.ReadTimeout(""))

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 2
        error = excinfo.value
        assert (error.status, error.status_text) == (0, "ReadTimeout")
        assert error.body["retryable"] is True
        assert error.body["attempts"] == 2
        assert error.body["timeout_seconds"] == 10.0
        assert error.body["url"] == _SEARCH_URL
        assert error.body["message"] == (
            "No response from quantum.cloud.ibm.com within 10s on 2 attempts. This is usually "
            "temporary: the documentation endpoints normally answer in about a second. Try the "
            "call again."
        )

    @respx.mock
    async def test_a_connection_error_names_its_cause(self, http_client: httpx.AsyncClient) -> None:
        respx.get(_SEARCH_URL).mock(side_effect=httpx.ConnectError("connection refused"))

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert excinfo.value.body["message"].startswith(
            "The request to quantum.cloud.ibm.com failed (ConnectError: connection refused) "
            "on 2 attempts."
        )

    @respx.mock
    async def test_an_error_that_would_fail_again_is_not_retried(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(side_effect=httpx.TooManyRedirects("loop"))

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 1
        assert excinfo.value.body["retryable"] is False
        assert excinfo.value.body["attempts"] == 1
        assert excinfo.value.body["message"] == (
            "The request to quantum.cloud.ibm.com failed (TooManyRedirects: loop)."
        )

    @pytest.mark.parametrize("status", [502, 503, 504])
    @respx.mock
    async def test_a_briefly_unavailable_server_is_retried(
        self, http_client: httpx.AsyncClient, status: int
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(
            side_effect=[
                httpx.Response(status, text="busy"),
                httpx.Response(200, json={"results": [_guide("a")]}),
            ]
        )

        result = await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 2
        assert result["total_pages"] == 1

    @respx.mock
    async def test_two_unavailable_answers_give_up_with_the_second_one(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(
            side_effect=[
                httpx.Response(503, text="busy"),
                httpx.Response(502, json={"message": "bad gateway"}),
            ]
        )

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 2
        assert excinfo.value.status == 502
        assert excinfo.value.body == {"message": "bad gateway"}

    @pytest.mark.parametrize("status", [400, 404, 429, 500])
    @respx.mock
    async def test_other_http_error_responses_are_not_retried(
        self, http_client: httpx.AsyncClient, status: int
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(return_value=httpx.Response(status, text="no"))

        with pytest.raises(ApiError) as excinfo:
            await search_docs(http_client, _BASE, None, query="x")

        assert route.call_count == 1
        assert excinfo.value.status == status

    @respx.mock
    async def test_waits_a_short_random_time_before_the_retry(
        self, http_client: httpx.AsyncClient, retry_delays: list[float]
    ) -> None:
        respx.get(_SEARCH_URL).mock(
            side_effect=[httpx.ReadTimeout(""), httpx.Response(200, json={"results": []})]
        )

        await search_docs(http_client, _BASE, None, query="x")

        (delay,) = retry_delays
        assert 0.25 <= delay <= 0.75

    @respx.mock
    async def test_does_not_wait_when_there_is_no_retry(
        self, http_client: httpx.AsyncClient, retry_delays: list[float]
    ) -> None:
        respx.get(_SEARCH_URL).mock(side_effect=httpx.TooManyRedirects("loop"))

        with pytest.raises(ApiError):
            await search_docs(http_client, _BASE, None, query="x")

        assert retry_delays == []

    def test_the_retry_delays_are_spread_across_the_range(self) -> None:
        delays = {docs_module._retry_delay_seconds() for _ in range(200)}

        assert all(0.25 <= delay <= 0.75 for delay in delays)
        # Full jitter: not one fixed wait, and both halves of the range are used.
        assert min(delays) < 0.5 < max(delays)

    @respx.mock
    async def test_a_failed_search_is_not_cached(
        self, http_client: httpx.AsyncClient, search_cache: TtlCache[str, Any]
    ) -> None:
        route = respx.get(_SEARCH_URL).mock(
            side_effect=[
                httpx.ReadTimeout(""),
                httpx.ReadTimeout(""),
                httpx.Response(200, json={"results": [_guide("a")]}),
            ]
        )

        with pytest.raises(ApiError):
            await search_docs(http_client, _BASE, search_cache, query="x")
        result = await search_docs(http_client, _BASE, search_cache, query="x")

        assert route.call_count == 3
        assert result["total_pages"] == 1

    @respx.mock
    async def test_reading_a_page_is_retried_too(
        self, http_client: httpx.AsyncClient, page_cache: TtlCache[str, Any]
    ) -> None:
        route = respx.get(f"{_BASE}/docs/guides/execution-modes.md").mock(
            side_effect=[httpx.ReadTimeout(""), httpx.Response(200, text="# Execution modes\n")]
        )

        result = await get_docs_page(
            http_client, _BASE, page_cache, url="/docs/guides/execution-modes"
        )

        assert route.call_count == 2
        assert "Execution modes" in result["content"]


class TestSearchResults:
    @respx.mock
    async def test_cleans_highlights_entities_and_ellipses(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_search(
            [
                _guide(
                    "a",
                    "#h",
                    title="The <em>Sampler</em> &amp; more",
                    text="\u2026use <em>sampler</em>   with\n  options &lt;3\u2026",
                )
            ]
        )

        result = await search_docs(http_client, _BASE, None, query="sampler")

        match = result["pages"][0]["matches"][0]
        assert match["heading"] == "The Sampler & more"
        assert match["snippet"] == "use sampler with options <3"
        assert match["url"] == f"{_BASE}/docs/en/guides/a#h"

    @respx.mock
    async def test_merges_same_url_and_prefers_the_section_snippet(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_search(
            [
                _guide("a", "#h", title="H", text="first sentence", level="3"),
                _guide("a", "#h", title="H", text="the matched crop"),
            ]
        )

        result = await search_docs(http_client, _BASE, None, query="x")

        assert result["total_hits"] == 2
        matches = result["pages"][0]["matches"]
        assert len(matches) == 1
        assert matches[0]["snippet"] == "the matched crop"

    @respx.mock
    async def test_groups_by_page_in_best_hit_order(self, http_client: httpx.AsyncClient) -> None:
        _mock_search(
            [
                _guide("a", "#1", title="A1"),
                _guide("b", "#1", title="B1"),
                _guide("a", "#2", title="A2"),
                _guide("a", "#3", title="A3"),
                _guide("a", "#4", title="A4"),
            ]
        )

        result = await search_docs(http_client, _BASE, None, query="x", matches_per_page=2)

        assert [p["url"].rsplit("/", 1)[1] for p in result["pages"]] == ["a", "b"]
        assert [m["heading"] for m in result["pages"][0]["matches"]] == ["A1", "A2"]
        assert result["total_hits"] == 5
        assert result["total_pages"] == 2

    @respx.mock
    async def test_limit_truncates_pages_and_kinds_count_all_pages(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_search(
            [
                _guide("a"),
                _guide("b"),
                _hit(f"{_BASE}/docs/en/tutorials/t", module="tutorials", section="Tutorials"),
            ]
        )

        result = await search_docs(http_client, _BASE, None, query="x", limit=2)

        assert len(result["pages"]) == 2
        assert result["total_pages"] == 3
        assert result["truncated"] is True
        assert result["kinds"] == {"guide": 2, "tutorial": 1}

        full = await search_docs(http_client, _BASE, None, query="x", limit=3)
        assert full["truncated"] is False

    @respx.mock
    async def test_page_fields_for_api_hits(self, http_client: httpx.AsyncClient) -> None:
        _mock_search(
            [
                _hit(
                    f"{_BASE}/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler#run",
                    page_title="Sampler",
                    module="api",
                    section="IBM Quantum Compute client",
                    **{"package": "qiskit-ibm-runtime", "package-version": "current"},
                )
            ]
        )

        result = await search_docs(
            http_client, _BASE, None, query="run", category="api", package="qiskit-ibm-runtime"
        )

        page = result["pages"][0]
        assert page["kind"] == "api_reference"
        assert page["title"] == "Sampler"
        assert page["breadcrumb"] == "IBM Quantum Compute client"
        assert page["package"] == "qiskit-ibm-runtime"
        assert page["package_version"] == "latest"
        assert result["category"] == "api"

    @respx.mock
    async def test_mixed_real_payload(self, http_client: httpx.AsyncClient) -> None:
        respx.get(_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=_fixture_json("docs_search_mixed.json"))
        )

        result = await search_docs(http_client, _BASE, None, query="transpile optimization level")

        urls = [p["url"] for p in result["pages"]]
        assert f"{_BASE}/docs/en/guides/set-optimization" in urls
        assert len(urls) == len(set(urls))
        assert {"guide", "tutorial", "course", "api_reference"} <= set(result["kinds"])
        assert sum(result["kinds"].values()) == result["total_pages"]
        for page in result["pages"]:
            assert "<em>" not in json.dumps(page)

    @respx.mock
    async def test_tutorials_real_payload_is_all_tutorials(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.get(_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=_fixture_json("docs_search_tutorials.json"))
        )

        result = await search_docs(
            http_client, _BASE, None, query="error mitigation", category="tutorials"
        )

        assert {p["kind"] for p in result["pages"]} == {"tutorial"}

    @respx.mock
    async def test_api_real_payload_has_package_info(self, http_client: httpx.AsyncClient) -> None:
        respx.get(_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=_fixture_json("docs_search_api.json"))
        )

        result = await search_docs(
            http_client, _BASE, None, query="finalize_options", category="api"
        )

        first = result["pages"][0]
        assert first["url"].endswith("executor-estimator-estimator")
        assert first["matches"][0]["url"].endswith("#finalize_options")
        assert first["package"] == "qiskit-ibm-runtime"
        assert first["package_version"] == "latest"

    @respx.mock
    async def test_response_is_cached_across_limit_changes(
        self, http_client: httpx.AsyncClient, search_cache: TtlCache[str, Any]
    ) -> None:
        route = _mock_search([_guide("a"), _guide("b")])

        first = await search_docs(http_client, _BASE, search_cache, query="x", limit=1)
        second = await search_docs(http_client, _BASE, search_cache, query="x", limit=2)
        await search_docs(http_client, _BASE, search_cache, query="y")

        assert route.call_count == 2
        assert len(first["pages"]) == 1
        assert len(second["pages"]) == 2


_SAMPLER_URL = f"{_BASE}/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler"
_RELEASE_URL = f"{_BASE}/docs/en/api/qiskit-ibm-runtime/release-notes"


_ERRORS_URL = f"{_BASE}/docs/en/errors"
_EN_DASH = chr(0x2013)
_ERRORS_PAGE = (
    "---\ntitle: Error code registry\n---\n\n# Error code registry\n\n"
    "## Error codes 1000\u20131999\n\n| Error code | Message |\n| --- | --- |\n"
    "| 1002 | Error in the validation process |\n\n"
    "## Error codes 9000\u20139999\n\n| Error code | Message |\n| --- | --- |\n"
    "| 9605 | Failed to load program |\n"
)


def _mock_page(path: str, markdown: str) -> respx.Route:
    return respx.get(f"{_BASE}{path}.md").mock(
        return_value=httpx.Response(
            200, text=markdown, headers={"content-type": "text/markdown; charset=utf-8"}
        )
    )


class TestParseHeadings:
    def test_ignores_hash_lines_inside_code_fences(self) -> None:
        markdown = (
            "# Title\n\n```python\n# Create a circuit\n## not a heading\n```\n\n"
            "~~~\n# also code\n~~~\n\n## Real\n\n````\n```\n# nested\n````\n\n## After\n"
        )

        headings = _parse_headings(markdown)

        assert [(h.level, h.text) for h in headings] == [
            (1, "Title"),
            (2, "Real"),
            (2, "After"),
        ]

    def test_duplicate_headings_get_numeric_suffixes(self) -> None:
        headings = _parse_headings(
            "## New Features\n\n## Bugs\n\n## New Features\n\n## New Features\n"
        )

        assert [h.anchor for h in headings] == [
            "new-features",
            "bugs",
            "new-features-1",
            "new-features-2",
        ]

    def test_slug_rules(self) -> None:
        headings = _parse_headings(
            "## finalize\\_options\n\n## `run()` method\n\n## [Link *text*](/x) & PNA+TREX: 4.3!\n"
        )

        assert [h.anchor for h in headings] == [
            "finalize_options",
            "run-method",
            "link-text--pnatrex-43",
        ]


class TestGetDocsPage:
    @respx.mock
    async def test_returns_only_the_requested_section(self, http_client: httpx.AsyncClient) -> None:
        route = _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler",
            _fixture_text("docs_page_sampler.md"),
        )

        result = await get_docs_page(
            http_client, _BASE, None, url=f"{_SAMPLER_URL}#finalize_options"
        )

        assert route.called
        assert "authorization" not in route.calls.last.request.headers
        assert result["section"] == {"heading": "finalize_options", "anchor": "finalize_options"}
        assert result["title"].startswith("Sampler")
        assert "Construct and finalize the Sampler options" in result["content"]
        assert "find_unique_layers" not in result["content"]
        assert "Return the execution mode" not in result["content"]
        assert result["truncated"] is False
        assert "outline" not in result

    @respx.mock
    async def test_whole_page_includes_outline_and_frontmatter(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler",
            _fixture_text("docs_page_sampler.md"),
        )

        result = await get_docs_page(http_client, _BASE, None, url=_SAMPLER_URL)

        assert result["section"] is None
        assert result["description"]
        assert result["content"].lstrip().startswith("# Sampler")
        assert "title:" not in result["content"]
        anchors = [entry["anchor"] for entry in result["outline"]]
        assert "finalize_options" in anchors
        assert "create-a-simple-circuit" not in anchors
        assert result["total_chars"] == len(result["content"])

    @respx.mock
    async def test_repeated_headings_resolve_with_suffix(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/release-notes",
            _fixture_text("docs_page_release_notes.md"),
        )

        first = await get_docs_page(http_client, _BASE, None, url=f"{_RELEASE_URL}#new-features")
        second = await get_docs_page(http_client, _BASE, None, url=f"{_RELEASE_URL}#new-features-1")

        assert first["section"]["anchor"] == "new-features"
        assert second["section"]["anchor"] == "new-features-1"
        assert first["content"] != second["content"]

    @respx.mock
    async def test_explicit_section_overrides_fragment(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler",
            _fixture_text("docs_page_sampler.md"),
        )

        result = await get_docs_page(
            http_client, _BASE, None, url=f"{_SAMPLER_URL}#mode", section="finalize_options"
        )

        assert result["section"]["anchor"] == "finalize_options"

    @respx.mock
    async def test_text_fragment_matches_heading_text(self, http_client: httpx.AsyncClient) -> None:
        _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler",
            _fixture_text("docs_page_sampler.md"),
        )

        result = await get_docs_page(
            http_client, _BASE, None, url=f"{_SAMPLER_URL}#:~:text=finalize_options"
        )

        assert result["section"]["anchor"] == "finalize_options"

    @respx.mock
    async def test_missing_section_returns_the_outline_and_no_content(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page(
            "/docs/en/api/qiskit-ibm-runtime/executor-sampler-sampler",
            _fixture_text("docs_page_sampler.md"),
        )

        result = await get_docs_page(http_client, _BASE, None, url=f"{_SAMPLER_URL}#nope")

        assert result["section_found"] is False
        assert result["section"] is None
        assert "content" not in result or result["content"] == ""
        assert any(entry["anchor"] == "finalize_options" for entry in result["outline"])

    @respx.mock
    async def test_an_exact_anchor_is_reported_as_an_exact_match(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        result = await get_docs_page(
            http_client, _BASE, None, url=f"{_ERRORS_URL}#error-codes-90009999"
        )

        assert result["section_found"] is True
        assert result["section_match"] == "exact"

    @respx.mock
    async def test_a_search_index_x_anchor_finds_the_numbered_range(
        self, http_client: httpx.AsyncClient
    ) -> None:
        """docs_search gave #9xxx for this page, whose heading anchor is error-codes-90009999."""
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        nine = await get_docs_page(http_client, _BASE, None, url=f"{_ERRORS_URL}#9xxx")
        one = await get_docs_page(http_client, _BASE, None, url=f"{_ERRORS_URL}#1XXX")

        assert nine["section_found"] is True
        assert nine["section_match"] == "approximate"
        assert nine["section"] == {
            "heading": f"Error codes 9000{_EN_DASH}9999",
            "anchor": "error-codes-90009999",
        }
        assert "9605" in nine["content"]
        assert "1002" not in nine["content"]
        assert one["section"]["anchor"] == "error-codes-10001999"

    @respx.mock
    async def test_an_error_code_returns_its_table_row(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        result = await get_docs_page(http_client, _BASE, None, url=f"{_ERRORS_URL}#9605")

        assert result["section_found"] is True
        assert result["section_match"] == "table_row"
        assert result["section"]["anchor"] == "error-codes-90009999"
        assert result["content"] == (
            f"## Error codes 9000{_EN_DASH}9999\n\n| Error code | Message |\n| --- | --- |\n"
            "| 9605 | Failed to load program |"
        )
        assert "note" not in result

    @respx.mock
    async def test_an_unlisted_error_code_returns_its_range_with_a_note(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        result = await get_docs_page(http_client, _BASE, None, url=f"{_ERRORS_URL}#9603")

        assert result["section_match"] == "range"
        assert result["section"]["anchor"] == "error-codes-90009999"
        assert "9605" in result["content"]
        assert "9603 is not listed" in result["note"]

    @respx.mock
    async def test_an_anchor_with_other_punctuation_matches_loosely(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        result = await get_docs_page(
            http_client, _BASE, None, url=f"{_ERRORS_URL}#error-codes-9000-9999"
        )

        assert result["section_match"] == "approximate"
        assert result["section"]["anchor"] == "error-codes-90009999"

    @respx.mock
    async def test_an_x_anchor_with_no_matching_number_is_not_found(
        self, http_client: httpx.AsyncClient
    ) -> None:
        _mock_page("/docs/en/errors", _ERRORS_PAGE)

        result = await get_docs_page(http_client, _BASE, None, url=f"{_ERRORS_URL}#5xxx")

        assert result["section_found"] is False
        assert "section_match" not in result

    @respx.mock
    async def test_truncates_on_a_paragraph_boundary_and_adds_outline(
        self, http_client: httpx.AsyncClient
    ) -> None:
        paragraphs = [f"Paragraph {i} " + "word " * 60 for i in range(40)]
        markdown = "---\ntitle: Big\n---\n\n# Big\n\n" + "\n\n".join(paragraphs) + "\n\n## Tail\n"
        _mock_page("/docs/guides/big", markdown)

        result = await get_docs_page(
            http_client, _BASE, None, url="/docs/guides/big", max_chars=1000
        )

        assert result["truncated"] is True
        assert len(result["content"]) <= 1000
        assert result["content"].endswith("word")
        assert result["total_chars"] > 1000
        assert [e["anchor"] for e in result["outline"]] == ["big", "tail"]

    @respx.mock
    async def test_a_long_table_after_a_heading_keeps_its_first_rows(
        self, http_client: httpx.AsyncClient
    ) -> None:
        rows = "\n".join(f"| 9{i:03d} | Error number {i} explained here. |" for i in range(200))
        markdown = (
            f"# Errors\n\n## Error codes 9000-9999\n\n| Code | Message |\n|---|---|\n{rows}\n"
        )
        _mock_page("/docs/guides/table", markdown)

        result = await get_docs_page(
            http_client, _BASE, None, url="/docs/guides/table", max_chars=1000
        )

        assert result["truncated"] is True
        assert len(result["content"]) <= 1000
        assert "| 9000 |" in result["content"]
        assert result["content"].endswith("|")

    @respx.mock
    async def test_truncation_does_not_cut_inside_a_code_fence(
        self, http_client: httpx.AsyncClient
    ) -> None:
        code = "\n".join(f"line_{i} = {i}" for i in range(100))
        markdown = f"# T\n\nIntro paragraph.\n\n```python\n{code}\n```\n\nOutro.\n"
        _mock_page("/docs/guides/code", markdown)

        result = await get_docs_page(
            http_client, _BASE, None, url="/docs/guides/code", max_chars=1000
        )

        assert result["truncated"] is True
        assert "```" not in result["content"]

    @respx.mock
    async def test_accepts_a_path_and_strips_trailing_slash(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = _mock_page("/docs/guides/set-optimization", "# Hello\n")

        result = await get_docs_page(http_client, _BASE, None, url="/docs/guides/set-optimization/")

        assert route.called
        assert result["url"] == f"{_BASE}/docs/guides/set-optimization"

    @respx.mock
    async def test_base_url_override_is_used_and_checked(
        self, http_client: httpx.AsyncClient
    ) -> None:
        stage = "https://quantum.stage.cloud.ibm.com"
        route = respx.get(f"{stage}/docs/guides/x.md").mock(
            return_value=httpx.Response(200, text="# X\n")
        )

        await get_docs_page(http_client, stage, None, url=f"{stage}/docs/guides/x")
        assert route.called

        with pytest.raises(ValueError, match="host"):
            await get_docs_page(http_client, stage, None, url=f"{_BASE}/docs/guides/x")

    @pytest.mark.parametrize(
        ("url", "message"),
        [
            ("https://evil.example.com/docs/guides/x", "host"),
            ("https://quantum.cloud.ibm.com.evil.example.com/docs/guides/x", "host"),
            ("https://user@evil.example.com/docs/guides/x", "host"),
            ("//evil.example.com/docs/guides/x", "host"),
            ("/api/v1/instance", "/docs/"),
            ("/docs/../api/v1/instance", "/docs/"),
            ("/docs/api/qiskit-runtime-rest/tags/jobs", "OpenAPI"),
            ("/docs/en/api/quantum-system-rest", "OpenAPI"),
            ("", "url"),
        ],
    )
    async def test_rejected_urls(
        self, http_client: httpx.AsyncClient, url: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            await get_docs_page(http_client, _BASE, None, url=url)

    @pytest.mark.parametrize("max_chars", [999, 100001])
    async def test_max_chars_range(self, http_client: httpx.AsyncClient, max_chars: int) -> None:
        with pytest.raises(ValueError, match="max_chars"):
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/x", max_chars=max_chars)

    @respx.mock
    async def test_404_raises_api_error_that_says_to_search(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.get(f"{_BASE}/docs/guides/missing.md").mock(return_value=httpx.Response(404))
        respx.head(f"{_BASE}/docs/guides/missing").mock(return_value=httpx.Response(404))

        with pytest.raises(ApiError) as excinfo:
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/missing")

        assert excinfo.value.status == 404
        assert excinfo.value.body["error"] == "page_not_found"
        assert excinfo.value.body["url"] == f"{_BASE}/docs/guides/missing"
        assert "docs_search" in excinfo.value.body["message"]

    @respx.mock
    async def test_an_old_path_follows_the_sites_redirects(
        self, http_client: httpx.AsyncClient, page_cache: TtlCache[str, Any]
    ) -> None:
        # The site redirects the web page of an old path, but its .md is a 404.
        respx.get(f"{_BASE}/docs/guides/set-optimization.md").mock(return_value=httpx.Response(404))
        respx.head(f"{_BASE}/docs/guides/set-optimization").mock(
            return_value=httpx.Response(
                307, headers={"location": "/docs/en/guides/set-optimization"}
            )
        )
        respx.head(f"{_BASE}/docs/en/guides/set-optimization").mock(
            return_value=httpx.Response(
                308, headers={"location": "/docs/en/qiskit/set-optimization"}
            )
        )
        respx.head(f"{_BASE}/docs/en/qiskit/set-optimization").mock(
            return_value=httpx.Response(200)
        )
        page = _mock_page(
            "/docs/en/qiskit/set-optimization",
            "# Set transpiler optimization level\n\n## Optimization level in action\n\ntext\n",
        )

        result = await get_docs_page(
            http_client,
            _BASE,
            page_cache,
            url="/docs/guides/set-optimization#optimization-level-in-action",
        )
        again = await get_docs_page(
            http_client, _BASE, page_cache, url="/docs/guides/set-optimization"
        )

        assert result["url"] == f"{_BASE}/docs/en/qiskit/set-optimization"
        assert result["moved_from"] == f"{_BASE}/docs/guides/set-optimization"
        assert "moved" in result["moved_note"]
        assert result["section"] == {
            "heading": "Optimization level in action",
            "anchor": "optimization-level-in-action",
        }
        assert again["url"] == result["url"]
        assert page.call_count == 1  # cached under the url that was asked for

    @respx.mock
    async def test_a_redirect_to_a_missing_page_is_a_404_that_says_to_search(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.get(f"{_BASE}/docs/guides/gone.md").mock(return_value=httpx.Response(404))
        respx.head(f"{_BASE}/docs/guides/gone").mock(
            return_value=httpx.Response(307, headers={"location": "/docs/en/guides/gone"})
        )
        respx.head(f"{_BASE}/docs/en/guides/gone").mock(return_value=httpx.Response(404))

        with pytest.raises(ApiError) as excinfo:
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/gone")

        assert excinfo.value.body["error"] == "page_not_found"

    @respx.mock
    async def test_a_redirect_off_the_docs_host_is_not_followed(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.get(f"{_BASE}/docs/guides/away.md").mock(return_value=httpx.Response(404))
        respx.head(f"{_BASE}/docs/guides/away").mock(
            return_value=httpx.Response(
                302, headers={"location": "https://evil.example.com/docs/en/guides/away"}
            )
        )

        with pytest.raises(ApiError) as excinfo:
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/away")

        assert excinfo.value.body["error"] == "page_not_found"

    @respx.mock
    async def test_a_redirect_loop_stops(self, http_client: httpx.AsyncClient) -> None:
        respx.get(f"{_BASE}/docs/guides/loop.md").mock(return_value=httpx.Response(404))
        head = respx.head(f"{_BASE}/docs/guides/loop").mock(
            return_value=httpx.Response(307, headers={"location": "/docs/guides/loop"})
        )

        with pytest.raises(ApiError) as excinfo:
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/loop")

        assert excinfo.value.body["error"] == "page_not_found"
        assert head.call_count == 5

    @respx.mock
    async def test_other_errors_do_not_look_for_a_redirect(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.get(f"{_BASE}/docs/guides/x.md").mock(return_value=httpx.Response(403, text="no"))

        with pytest.raises(ApiError) as excinfo:
            await get_docs_page(http_client, _BASE, None, url="/docs/guides/x")

        assert excinfo.value.status == 403
        assert excinfo.value.body == "no"

    @respx.mock
    async def test_page_is_cached_per_path(
        self, http_client: httpx.AsyncClient, page_cache: TtlCache[str, Any]
    ) -> None:
        route = _mock_page("/docs/guides/x", "# X\n\n## A\n\ntext\n\n## B\n\nmore\n")

        await get_docs_page(http_client, _BASE, page_cache, url="/docs/guides/x#a")
        await get_docs_page(http_client, _BASE, page_cache, url="/docs/guides/x#b")

        assert route.call_count == 1


class TestLinkAliases:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://ibm.biz/error_codes#1517", (f"{_BASE}/docs/errors", "1517")),
            ("ibm.biz/error_codes#9001", (f"{_BASE}/docs/errors", "9001")),
            ("http://ibm.biz/error_codes", (f"{_BASE}/docs/errors", "")),
            (
                "https://docs.quantum.ibm.com/guides/set-optimization#levels",
                (f"{_BASE}/docs/guides/set-optimization", "levels"),
            ),
            (
                "https://docs.quantum-computing.ibm.com/errors",
                (f"{_BASE}/docs/errors", ""),
            ),
        ],
    )
    def test_short_links_and_retired_hosts_go_to_the_docs_host(
        self, url: str, expected: tuple[str, str]
    ) -> None:
        assert _normalize_url(_BASE, url) == expected

    def test_other_short_links_and_hosts_are_still_refused(self) -> None:
        with pytest.raises(ValueError, match="url host must be"):
            _normalize_url(_BASE, "https://ibm.biz/something_else")
        with pytest.raises(ValueError, match="url host must be"):
            _normalize_url(_BASE, "https://example.com/docs/errors")


class TestEncodedPathCharacters:
    """A decoded ``?``, ``#`` or ``%`` stays in the page path; it cannot start a query."""

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("/docs/guides/x%3Fy=1", f"{_BASE}/docs/guides/x%3Fy=1"),
            ("/docs/guides/x%23frag", f"{_BASE}/docs/guides/x%23frag"),
            ("/docs/guides/x%2525", f"{_BASE}/docs/guides/x%2525"),
            ("/docs/guides/set-optimization", f"{_BASE}/docs/guides/set-optimization"),
        ],
    )
    def test_the_page_url_keeps_them_encoded(self, url: str, expected: str) -> None:
        assert _normalize_url(_BASE, url)[0] == expected

    def test_an_encoded_dot_segment_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"\.\."):
            _normalize_url(_BASE, "/docs/%2e%2e/api/v1/jobs")


def test_the_rest_reference_refusal_uses_the_current_service_name() -> None:
    with pytest.raises(ValueError, match="IBM Quantum Compute Service REST API") as raised:
        _normalize_url(_BASE, "/docs/api/qiskit-runtime-rest/tags/jobs")
    assert "Runtime REST" not in str(raised.value)
