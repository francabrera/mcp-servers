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
"""List the IBM Quantum documentation: its sections, and each section's table of contents.

The sections come from the docs sitemap (``/docs/sitemap-0.xml``), and a section's table of
contents from the endpoint the docs site's sidebar reads
(``/endpoints-docs-learning/api/toc/docs/en/{section}``). Both are public: no credentials are
sent, as for the other docs tools.
"""

from __future__ import annotations

import asyncio
import difflib
import re
from collections import Counter
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from qiskit_ibm_runtime_mcp_server.domains.docs import _REST_REFERENCE_SEGMENTS, _get
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError


if TYPE_CHECKING:
    import httpx

    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_SITEMAP_PATH = "/docs/sitemap-0.xml"
_TOC_PATH = "/endpoints-docs-learning/api/toc/docs/en"
_LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>")
# A page of an older or a development version of an API package, such as api/qiskit/1.4/...
_VERSION_SEGMENT = re.compile(r"^(\d+\.\d+|dev)$")
# Sections whose second path segment is a package, a tool, or a function.
_NESTED_GROUPS = ("api", "tools", "functions")
_SECTION = re.compile(r"^[a-z0-9-]+(/[a-z0-9._-]+)?$")
MAX_LIMIT = 1000

_REST_NOTE = (
    "These are the IBM Quantum Compute Service REST API reference pages, which docs_get_page "
    "cannot read (their rows have readable false). Read the OpenAPI spec instead, linked in pages."
)
_SECTIONS_NOTE = (
    "Pass a section to docs_list for its table of contents. single_pages are pages with no "
    "section; read them with docs_get_page."
)


def _validate(section: str | None, limit: int) -> str | None:
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be from 1 to {MAX_LIMIT}, got {limit}.")
    if section is None:
        return None
    wanted = section.strip().strip("/")
    for prefix in ("docs/en/", "docs/"):
        if wanted.startswith(prefix):
            wanted = wanted[len(prefix) :]
            break
    if not _SECTION.fullmatch(wanted) or ".." in wanted:
        raise ValueError(
            f"section must be a section from docs_list, such as 'tutorials' or "
            f"'api/qiskit-ibm-runtime', got {section!r}."
        )
    return wanted


async def list_docs(
    http_client: httpx.AsyncClient,
    base_url: str,
    cache: TtlCache[str, Any],
    *,
    section: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """List the documentation's sections, or one section's table of contents.

    Args:
        http_client: The shared HTTP client. No credentials are sent.
        base_url: The docs host, for example ``https://quantum.cloud.ibm.com``.
        cache: Caches the section list and each table of contents.
        section: A section, such as ``tutorials`` or ``api/qiskit-ibm-runtime``. ``None`` lists
            the sections.
        limit: The most table-of-contents rows to return, from 1 to 1000.

    Raises:
        ValueError: If ``section`` or ``limit`` is invalid. No request is sent.
        ApiError: If the section has no table of contents (404, ``section_not_found``), or an
            endpoint cannot be reached or returns a non-2xx response.
    """
    base_url = base_url.rstrip("/")
    wanted = _validate(section, limit)
    if wanted is None:
        return await _sections(http_client, base_url, cache)
    try:
        toc = await cache.get(f"toc:{wanted}", lambda: _read_toc(http_client, base_url, wanted))
    except ApiError as error:
        if error.status == 404:
            raise await _section_not_found(http_client, base_url, cache, wanted, error) from error
        raise
    rows = _flatten(base_url, toc.get("toc"))
    result: dict[str, Any] = {"section": wanted, "title": _title(toc)}
    package = toc.get("package")
    if isinstance(package, dict) and package.get("name"):
        result["package"] = {"name": package.get("name"), "version": package.get("version")}
    result.update(pages=rows[:limit], total_rows=len(rows), truncated=len(rows) > limit)
    if _is_rest_reference(f"/docs/{wanted}"):
        result["note"] = _REST_NOTE
    return result


def _is_rest_reference(path: str) -> bool:
    return any(segment in path for segment in _REST_REFERENCE_SEGMENTS)


def _readable(base_url: str, url: str) -> bool:
    """Whether docs_get_page can read ``url``: a docs page that is not REST API reference."""
    if not url.startswith(base_url + "/"):
        return False
    path = url[len(base_url) :]
    return path.startswith(("/docs/", "/learning/")) and not _is_rest_reference(path)


async def _read_toc(http_client: httpx.AsyncClient, base_url: str, section: str) -> Any:
    path = "/".join(quote(segment, safe="") for segment in section.split("/"))
    response = await _get(http_client, f"{base_url}{_TOC_PATH}/{path}", None)
    try:
        toc = response.json()
    except ValueError as error:
        raise ApiError(
            502, "Bad Gateway", {"message": "The table of contents is not JSON."}, str(response.url)
        ) from error
    if not isinstance(toc, dict):
        raise ApiError(502, "Bad Gateway", {"message": "Unexpected table of contents."})
    return toc


def _title(toc: Any) -> str | None:
    tree = toc.get("toc") if isinstance(toc, dict) else None
    title = tree.get("title") if isinstance(tree, dict) else None
    return title if isinstance(title, str) and title else None


def _flatten(base_url: str, tree: Any) -> list[dict[str, Any]]:
    """One row per node with a url, in sidebar order, under the titles of its ancestors."""
    rows: list[dict[str, Any]] = []

    def walk(nodes: Any, groups: list[str]) -> None:
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict):
                continue
            title = node.get("title") if isinstance(node.get("title"), str) else ""
            url = node.get("url")
            if isinstance(url, str) and url:
                absolute = url if url.startswith(("http://", "https://")) else base_url + url
                row: dict[str, Any] = {
                    "title": title,
                    "url": absolute,
                    "group": " > ".join(groups),
                }
                if node.get("isNew") is True:
                    row["new"] = True
                if not _readable(base_url, absolute):
                    row["readable"] = False
                rows.append(row)
            walk(node.get("children"), [*groups, title] if title else groups)

    walk(tree.get("children") if isinstance(tree, dict) else None, [])
    return rows


async def _page_paths(http_client: httpx.AsyncClient, base_url: str) -> list[list[str]]:
    """The current (unversioned) English docs pages of the sitemap, as path segments."""
    response = await _get(http_client, f"{base_url}{_SITEMAP_PATH}", None)
    prefix = f"{base_url}/docs/en/"
    paths = []
    for loc in _LOC.findall(response.text):
        if not loc.startswith(prefix):
            continue
        segments = [segment for segment in loc[len(prefix) :].split("/") if segment]
        if segments and not any(_VERSION_SEGMENT.match(segment) for segment in segments):
            paths.append(segments)
    if not paths:
        # A sitemap with no docs pages is a broken answer, not an empty docs site. Raising keeps
        # it out of the cache.
        raise ApiError(
            502,
            "Bad Gateway",
            {"message": "The docs sitemap lists no pages. Try again later, or use docs_search."},
            str(response.url),
        )
    return paths


def _section_of(segments: list[str]) -> str:
    if segments[0] in _NESTED_GROUPS and len(segments) > 1:
        return f"{segments[0]}/{segments[1]}"
    return segments[0]


async def _sections(
    http_client: httpx.AsyncClient, base_url: str, cache: TtlCache[str, Any]
) -> dict[str, Any]:
    """Build the section list from the cached sitemap and the cached tables of contents.

    Only successful loads are cached, so a title whose table of contents failed is ``None`` this
    time and is read again on the next call.
    """
    paths: list[list[str]] = await cache.get("sitemap", lambda: _page_paths(http_client, base_url))
    counts = Counter(_section_of(segments) for segments in paths)
    # A top-level page of api, tools or functions (such as the API index) is an index of the
    # sections below it, which are listed, and has no Markdown page for docs_get_page.
    single_pages = sorted(
        segments[0]
        for segments in paths
        if len(segments) == 1 and counts[segments[0]] == 1 and segments[0] not in _NESTED_GROUPS
    )
    nested: dict[str, list[dict[str, Any]]] = {group: [] for group in _NESTED_GROUPS}
    docs_sections = []
    for name, count in sorted(counts.items()):
        group = name.split("/", 1)[0]
        if "/" in name:
            nested[group].append({"section": name, "page_count": count})
        elif count > 1:
            docs_sections.append(name)

    async def titled(name: str) -> dict[str, Any]:
        try:
            toc = await cache.get(f"toc:{name}", lambda: _read_toc(http_client, base_url, name))
        except ApiError:
            toc = None
        return {"section": name, "title": _title(toc), "page_count": counts[name]}

    docs = list(await asyncio.gather(*(titled(name) for name in docs_sections)))
    return {
        "docs": docs,
        "single_pages": [{"path": path, "url": f"{base_url}/docs/{path}"} for path in single_pages],
        **nested,
        "page_count": len(paths),
        "note": _SECTIONS_NOTE,
    }


async def _section_not_found(
    http_client: httpx.AsyncClient,
    base_url: str,
    cache: TtlCache[str, Any],
    section: str,
    error: ApiError,
) -> ApiError:
    try:
        listing = await _sections(http_client, base_url, cache)
    except ApiError:
        known: list[str] = []
    else:
        known = [
            entry["section"]
            for group in ("docs", *_NESTED_GROUPS)
            for entry in listing.get(group, [])
        ]
    if section in known:
        # Listed in the sitemap, but the site has no sidebar for it (such as api/addons), and its
        # page is an index with no Markdown.
        message = (
            f"The section {section!r} has no table of contents. Try the close_matches, or search "
            "with docs_search."
        )
    else:
        message = (
            f"The docs have no section {section!r} with a table of contents. Call docs_list "
            "with no section for the sections, or search with docs_search."
        )
    others = [name for name in known if name != section]
    return ApiError(
        404,
        "Not Found",
        {
            "error": "section_not_found",
            "message": message,
            "close_matches": difflib.get_close_matches(section, others, n=5),
        },
        error.url,
    )
