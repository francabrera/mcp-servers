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
"""Documentation search and page reading, over the public IBM Quantum docs endpoints.

These endpoints are public. They never get the IAM bearer token, so this module uses the shared
``httpx.AsyncClient`` directly and not ``RuntimeClient``.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
import secrets
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import ParseResult, quote, unquote, urljoin, urlparse

import httpx

from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError


if TYPE_CHECKING:
    from collections.abc import Callable

    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_SEARCH_PATH = "/endpoints-docs-learning/api/search"

# Each attempt gets this long, and a failed attempt is retried once, so a request gives up after
# about 20 seconds in all. The endpoints normally answer in about a second.
_REQUEST_TIMEOUT_SECONDS = 10.0
_ATTEMPTS = 2

# The wait before the retry, picked at random in this range (full jitter), so that clients that
# failed at the same moment do not all retry at the same moment.
_RETRY_DELAY_SECONDS = (0.25, 0.75)

# Failures worth one more try, because they are usually brief: a request that gets no response
# in time, a connection that cannot be made or is closed mid-response, and a gateway or server
# that is briefly unavailable. These requests are credential-free GETs, so sending one again is
# safe. httpx already drops pooled connections that have been idle for 5 seconds or that the
# server has closed, so the retry is for network and server hiccups, not for stale connections.
# Other failures, such as a 404, an invalid URL or too many redirects, would fail the same way
# again.
_RETRYABLE_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
_RETRYABLE_STATUSES = frozenset({502, 503, 504})


def _retry_delay_seconds() -> float:
    """Return the wait before the retry, at random within ``_RETRY_DELAY_SECONDS``."""
    low, high = _RETRY_DELAY_SECONDS
    # The delay needs no cryptographic randomness. ``secrets`` keeps bandit quiet about ``random``.
    return low + (high - low) * secrets.randbelow(1001) / 1000


# The ``category`` argument, and the ``module`` value the search endpoint expects for each.
_CATEGORY_TO_MODULE = {
    "all": "all",
    "guides": "documentation",
    "tutorials": "tutorials",
    "api": "api",
    "learning": "learning",
}
_MAX_LIMIT = 50
_MAX_MATCHES_PER_PAGE = 10
_MIN_MAX_CHARS = 1000
_MAX_MAX_CHARS = 100_000
_OUTLINE_CAP = 300

# REST API reference pages are generated from OpenAPI specs and are not served as Markdown.
_REST_REFERENCE_SEGMENTS = ("/api/qiskit-runtime-rest", "/api/quantum-system-rest")

_EM_TAG = re.compile(r"</?em>")
_WHITESPACE = re.compile(r"\s+")
_LOCALE_PATH = re.compile(r"^/(docs|learning)(?:/([a-z]{2}))?(?:/(.*))?$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_MD_IMAGE_OR_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")


def _clean_text(value: Any) -> str:
    """Remove ``<em>`` highlights, decode entities, collapse whitespace and trim ``...`` crops."""
    text = html.unescape(_EM_TAG.sub("", str(value or "")))
    text = _WHITESPACE.sub(" ", text).strip()
    return text.strip("\u2026 ")


async def _get(
    http_client: httpx.AsyncClient, url: str, params: dict[str, str] | None
) -> httpx.Response:
    """GET ``url`` with no credentials. Raise :class:`ApiError` for a transport error or non-2xx.

    A timeout, a connection error, or a 502, 503 or 504 is retried once, after a short random
    wait (see ``_RETRYABLE_ERRORS`` and ``_RETRYABLE_STATUSES``). Other HTTP error responses are
    not retried. A request that gets no response raises an :class:`ApiError` with status 0, the
    error type as the status text, and a body from :func:`_transport_error`.
    """
    attempt = 1
    while True:
        try:
            response = await http_client.get(url, params=params, timeout=_REQUEST_TIMEOUT_SECONDS)
        except _RETRYABLE_ERRORS as error:
            if attempt >= _ATTEMPTS:
                raise _transport_error(error, url, attempt) from error
        except httpx.HTTPError as error:
            raise _transport_error(error, url, attempt) from error
        else:
            if response.status_code not in _RETRYABLE_STATUSES or attempt >= _ATTEMPTS:
                break
        attempt += 1
        await asyncio.sleep(_retry_delay_seconds())
    if not response.is_success:
        try:
            body: Any = response.json()
        except ValueError:
            body = response.text or None
        raise ApiError(response.status_code, response.reason_phrase, body, str(response.url))
    return response


def _transport_error(error: httpx.HTTPError, url: str, attempts: int) -> ApiError:
    """Describe a request that got no HTTP response, for the agent that called the tool.

    The body has a ``message`` naming the host, the time waited and the number of attempts, and,
    for an error worth retrying, a note that the call can be tried again. ``retryable`` says the
    same as a boolean. ``url`` leaves out the query string, which the caller already knows.
    """
    retryable = isinstance(error, _RETRYABLE_ERRORS)
    kind = type(error).__name__
    host = urlparse(url).netloc
    if isinstance(error, httpx.TimeoutException):
        what = f"No response from {host} within {_REQUEST_TIMEOUT_SECONDS:g}s"
    else:
        detail = f"{kind}: {error}" if str(error) else kind
        what = f"The request to {host} failed ({detail})"
    tries = f" on {attempts} attempts" if attempts > 1 else ""
    advice = (
        " This is usually temporary: the documentation endpoints normally answer in about a "
        "second. Try the call again."
        if retryable
        else ""
    )
    body: dict[str, Any] = {
        "error": kind,
        "message": f"{what}{tries}.{advice}",
        "url": url,
        "attempts": attempts,
        "timeout_seconds": _REQUEST_TIMEOUT_SECONDS,
        "retryable": retryable,
    }
    return ApiError(0, kind, body, url)


# ---- classification -------------------------------------------------------------------------


# (URL root, first path segment after the locale) -> kind. API pages are refined by _classify.
_TOP_LEVEL_KINDS = {
    ("docs", "guides"): "guide",
    # The guides are also split by product: Qiskit, IBM Quantum Compute, IBM Quantum Platform,
    # and managed workflows (one page and the pages under it).
    ("docs", "qiskit"): "guide",
    ("docs", "ibm-quantum-compute"): "guide",
    ("docs", "ibm-quantum-platform"): "guide",
    ("docs", "managed-workflows"): "guide",
    ("docs", "addons"): "addon_guide",
    ("docs", "tools"): "addon_guide",
    ("docs", "functions"): "qiskit_function",
    ("docs", "tutorials"): "tutorial",
    ("docs", "errors"): "error_codes",
    ("docs", "api"): "api_reference",
    ("learning", "courses"): "course",
    ("learning", "modules"): "learning_module",
}


def _classify(path: str) -> str:
    """Return the ``kind`` of a docs page from its URL path.

    The search endpoint's ``module`` is too coarse: ``documentation`` holds guides, add-on guides
    and the error registry, and ``api`` holds API reference, release notes and IBM Quantum Functions.
    """
    match = _LOCALE_PATH.match(path.rstrip("/") or "/")
    if match is None:
        return "other"
    root, rest = match.group(1), match.group(3) or ""
    segments = rest.split("/") if rest else []
    first = segments[0] if segments else ""

    kind = _TOP_LEVEL_KINDS.get((root, first), "other")
    if kind == "api_reference":
        if len(segments) > 1 and segments[1] == "functions":
            return "qiskit_function"
        if segments[-1].startswith("release-notes"):
            return "release_notes"
    return kind


# ---- search ---------------------------------------------------------------------------------


def _validate_search_arguments(
    *,
    query: str,
    category: str,
    package: str | None,
    package_version: str | None,
    limit: int,
    matches_per_page: int,
) -> None:
    if not query.strip():
        raise ValueError("query must not be empty")
    if category not in _CATEGORY_TO_MODULE:
        raise ValueError(f"category must be one of {list(_CATEGORY_TO_MODULE)}, got {category!r}")
    if not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {_MAX_LIMIT}, got {limit!r}")
    if not 1 <= matches_per_page <= _MAX_MATCHES_PER_PAGE:
        raise ValueError(
            f"matches_per_page must be between 1 and {_MAX_MATCHES_PER_PAGE}, "
            f"got {matches_per_page!r}"
        )
    if package_version is not None and package is None:
        raise ValueError("package_version needs package")
    if package is not None and category not in ("api", "all"):
        raise ValueError('package only applies to category "api" (or "all")')


def _merge_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge hits that share a URL, in the order of their first appearance.

    A heading hit and a section hit often point at the same place. The section hit's text is the
    crop around the match, so it wins over the heading's first sentence.
    """
    merged: dict[str, dict[str, Any]] = {}
    for hit in hits:
        url = str(hit.get("url") or "")
        if not url:
            continue
        snippet = _clean_text(hit.get("text"))
        is_section_hit = hit.get("level") is None
        entry = merged.get(url)
        if entry is None:
            merged[url] = {
                "hit": hit,
                "heading": _clean_text(hit.get("title")),
                "snippet": snippet,
                "from_section": is_section_hit,
            }
        elif is_section_hit and not entry["from_section"]:
            entry["snippet"] = snippet
            entry["from_section"] = True
    return list(merged.values())


def _build_pages(hits: list[dict[str, Any]], matches_per_page: int) -> list[dict[str, Any]]:
    pages: dict[str, dict[str, Any]] = {}
    for entry in _merge_hits(hits):
        hit = entry["hit"]
        url = str(hit["url"])
        page_url = url.split("#", 1)[0]
        page = pages.get(page_url)
        if page is None:
            page = {
                "url": page_url,
                "title": _clean_text(hit.get("pageTitle")) or entry["heading"],
                "kind": _classify(urlparse(page_url).path),
                "breadcrumb": hit.get("section"),
            }
            if hit.get("package"):
                page["package"] = hit["package"]
                version = hit.get("package-version")
                page["package_version"] = "latest" if version == "current" else version
            page["matches"] = []
            pages[page_url] = page
        if len(page["matches"]) < matches_per_page:
            page["matches"].append(
                {"heading": entry["heading"], "url": url, "snippet": entry["snippet"]}
            )
    return list(pages.values())


async def search_docs(
    http_client: httpx.AsyncClient,
    base_url: str,
    cache: TtlCache[str, Any] | None,
    *,
    query: str,
    category: str = "all",
    package: str | None = None,
    package_version: str | None = None,
    limit: int = 10,
    matches_per_page: int = 3,
) -> dict[str, Any]:
    """Search the IBM Quantum documentation and return hits grouped by page.

    Args:
        http_client: The shared HTTP client. No credentials are sent.
        base_url: The docs host, for example ``https://quantum.cloud.ibm.com``.
        cache: Caches the endpoint's response for a few minutes. ``None`` turns caching off.
        query: Search terms.
        category: ``all``, ``guides``, ``tutorials``, ``api`` or ``learning``.
        package: Only for API reference, for example ``qiskit-ibm-runtime``.
        package_version: A package version, only together with ``package``.
        limit: The most pages to return.
        matches_per_page: The most matches to keep per page.

    Raises:
        ValueError: If an argument is invalid.
        ApiError: If the endpoint cannot be reached or returns a non-2xx response.
    """
    _validate_search_arguments(
        query=query,
        category=category,
        package=package,
        package_version=package_version,
        limit=limit,
        matches_per_page=matches_per_page,
    )
    params = {
        "version": "1",
        "language": "en",
        "query": query.strip(),
        "module": _CATEGORY_TO_MODULE[category],
    }
    if package is not None:
        params["package"] = package
    if package_version is not None:
        params["package-version"] = package_version

    async def _load() -> list[dict[str, Any]]:
        response = await _get(http_client, f"{base_url.rstrip('/')}{_SEARCH_PATH}", params)
        results = response.json().get("results", [])
        return [hit for hit in results if isinstance(hit, dict)]

    if cache is None:
        hits = await _load()
    else:
        key = json.dumps([base_url, params], sort_keys=True)
        hits = await cache.get(key, _load)

    pages = _build_pages(hits, matches_per_page)
    kinds: dict[str, int] = {}
    for page in pages:
        kinds[page["kind"]] = kinds.get(page["kind"], 0) + 1
    return {
        "query": params["query"],
        "category": category,
        "total_hits": len(hits),
        "total_pages": len(pages),
        "truncated": len(pages) > limit,
        "kinds": kinds,
        "pages": pages[:limit],
    }


# ---- page reading ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Heading:
    level: int
    text: str
    anchor: str
    line: int


@dataclass(frozen=True)
class _Page:
    title: str
    description: str
    body: str
    headings: list[_Heading]


def _heading_text(raw: str) -> str:
    """Reduce the Markdown of a heading to the text a reader sees."""
    text = _MD_IMAGE_OR_LINK.sub(r"\1", raw)
    text = text.replace("`", "").replace("*", "")
    return _MD_ESCAPE.sub(r"\1", text).strip()


def _slug(text: str) -> str:
    """Return the anchor for heading text, the way the site (github-slugger) does it.

    Lower case, keep letters, marks, digits, ``_`` and ``-``, drop other punctuation, and turn each
    space into ``-``. Underscores are kept, so ``finalize_options`` has the anchor
    ``finalize_options``. Duplicates are numbered by :func:`_parse_headings`.
    """
    kept = (
        char
        for char in text.lower()
        if char in "- " or unicodedata.category(char)[0] in "LMN" or char == "_"
    )
    return "".join(kept).replace(" ", "-")


def _parse_headings(markdown: str) -> list[_Heading]:
    """Find the ATX headings, skipping lines inside fenced code blocks.

    ``line`` is the index in ``markdown.split("\\n")``. Anchors are unique: the second heading
    with an anchor gets ``-1``, the third ``-2``, and so on.
    """
    headings: list[_Heading] = []
    counts: dict[str, int] = {}
    fence: tuple[str, int] | None = None
    for index, line in enumerate(markdown.split("\n")):
        opening = _FENCE_OPEN.match(line)
        if fence is not None:
            if (
                opening is not None
                and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= fence[1]
                and not opening.group(2).strip()
            ):
                fence = None
            continue
        if opening is not None:
            fence = (opening.group(1)[0], len(opening.group(1)))
            continue
        match = _ATX_HEADING.match(line)
        if match is None:
            continue
        text = _heading_text(match.group(2))
        base = _slug(text)
        seen = counts.get(base, 0)
        counts[base] = seen + 1
        headings.append(
            _Heading(len(match.group(1)), text, base if seen == 0 else f"{base}-{seen}", index)
        )
    return headings


def _parse_page(markdown: str) -> _Page:
    meta: dict[str, str] = {}
    body = markdown
    if markdown.startswith("---"):
        lines = markdown.split("\n")
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        if end is not None:
            for line in lines[1:end]:
                key, sep, value = line.partition(":")
                if sep:
                    meta[key.strip()] = value.strip().strip("\"'")
            body = "\n".join(lines[end + 1 :])
    body = body.strip("\n")
    return _Page(meta.get("title", ""), meta.get("description", ""), body, _parse_headings(body))


# Short links and retired docs hosts that lead to the docs host, from the host (lower case) to a
# function of the link's path that gives the docs path. API error messages link to
# ibm.biz/error_codes#<code>, which redirects to /docs/errors. The retired hosts served the docs
# paths without the /docs prefix.
_LINK_ALIASES: dict[str, Callable[[str], str | None]] = {
    "ibm.biz": lambda path: "/docs/errors" if path.rstrip("/") == "/error_codes" else None,
    "docs.quantum.ibm.com": lambda path: f"/docs{path}",
    "docs.quantum-computing.ibm.com": lambda path: f"/docs{path}",
}


def _resolve_alias(base_url: str, url: str) -> str:
    """Rewrite a short link or a retired docs host's url to the docs host. Others are unchanged."""
    text = url.strip()
    with_scheme = text if "://" in text else f"https://{text}"
    parsed = urlparse(with_scheme)
    alias = _LINK_ALIASES.get(parsed.netloc.lower())
    if parsed.scheme not in ("http", "https") or alias is None:
        return text
    path = alias(parsed.path or "/")
    if path is None:
        return text
    fragment = f"#{parsed.fragment}" if parsed.fragment else ""
    return f"{base_url.rstrip('/')}{path}{fragment}"


def _normalize_url(base_url: str, url: str) -> tuple[str, str]:
    """Check ``url`` and return ``(page_url, fragment)``.

    A short link such as ``ibm.biz/error_codes#1517``, or a url on a retired docs host, is first
    rewritten to the docs host (see ``_LINK_ALIASES``).

    Raises:
        ValueError: If the url is empty, is for another host, or is not a readable docs page.
    """
    if not url or not url.strip():
        raise ValueError("url must not be empty")
    base = urlparse(base_url)
    parsed = urlparse(_resolve_alias(base_url, url))
    if (parsed.scheme or parsed.netloc) and (
        parsed.scheme != base.scheme or parsed.netloc.lower() != base.netloc.lower()
    ):
        raise ValueError(f"url host must be {base.netloc}")
    path = unquote(parsed.path)
    segments = path.split("/")
    if not (path.startswith(("/docs/", "/learning/"))) or ".." in segments:
        raise ValueError(
            "url path must start with /docs/ or /learning/ and must not contain '..' segments"
        )
    if any(segment in path for segment in _REST_REFERENCE_SEGMENTS):
        raise ValueError(
            "The REST API reference pages are not available as Markdown. "
            "Read the OpenAPI spec of the IBM Quantum Compute Service REST API instead."
        )
    # The checks above read the decoded path. Encode it again, so a decoded "?", "#" or "%" stays
    # part of the path and cannot start a query or fragment of the request.
    path = quote(path.rstrip("/"), safe="/:@!$&'()*+,;=-._~")
    return f"{base.scheme}://{base.netloc}{path}", parsed.fragment


# Redirects followed to find where a page moved. The site sends an old path through one or two.
_MAX_REDIRECTS = 5
_NOT_FOUND_ADVICE = (
    "Pages move when the documentation is reorganized. Search for the topic with docs_search and "
    "pass one of its match urls to docs_get_page."
)


def _is_docs_url(base: ParseResult, url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == base.scheme
        and parsed.netloc.lower() == base.netloc.lower()
        and parsed.path.startswith(("/docs/", "/learning/"))
    )


async def _moved_to(http_client: httpx.AsyncClient, page_url: str) -> str | None:
    """Where the site redirects the web page of ``page_url``, if it does, else ``None``.

    The site redirects an old path, such as ``/docs/guides/set-optimization``, to the page's
    current one, but only for the web page: the ``.md`` of the old path is a 404. Redirects are
    followed with HEAD requests, on the docs host only, and the url is kept only if it ends at a
    page that exists.
    """
    base = urlparse(page_url)
    url = page_url
    for _ in range(_MAX_REDIRECTS):
        try:
            response = await http_client.head(url, timeout=_REQUEST_TIMEOUT_SECONDS)
        except httpx.HTTPError:
            return None
        location = response.headers.get("location")
        if not response.is_redirect or not location:
            break
        url = urljoin(url, location)
        if not _is_docs_url(base, url):
            return None
    else:
        return None
    if not response.is_success:
        return None
    parsed = urlparse(url)
    moved = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
    return moved if moved != page_url else None


def _not_found(page_url: str, error: ApiError) -> ApiError:
    body = {
        "error": "page_not_found",
        "message": f"No documentation page at {page_url}. {_NOT_FOUND_ADVICE}",
        "url": page_url,
    }
    return ApiError(error.status, error.status_text, body, error.url)


async def _fetch_page(http_client: httpx.AsyncClient, page_url: str) -> tuple[str, _Page]:
    """Download ``page_url`` as Markdown, following the site's redirect if the page moved.

    Returns the url the page was read from, and the page.
    """
    try:
        response = await _get(http_client, f"{page_url}.md", None)
    except ApiError as error:
        if error.status != 404:
            raise
        moved = await _moved_to(http_client, page_url)
        if moved is None:
            raise _not_found(page_url, error) from error
        try:
            response = await _get(http_client, f"{moved}.md", None)
        except ApiError as again:
            if again.status != 404:
                raise
            raise _not_found(page_url, again) from again
        return moved, _parse_page(response.text)
    return page_url, _parse_page(response.text)


def _compact(text: str) -> str:
    """Lower case letters and digits only, for an anchor or heading compared loosely."""
    return "".join(char for char in text.casefold() if char.isalnum())


def _digit_pattern(wanted: str) -> re.Pattern[str] | None:
    """A pattern for an anchor such as ``9xxx``, where each ``x`` stands for a digit.

    The search index names some sections that way (``#9xxx`` for "Error codes 9000-9999").
    Returns ``None`` unless ``wanted`` is digits and at least one ``x``, starting with a digit.
    """
    compact = _compact(wanted)
    if not re.fullmatch(r"\d[\dx]*x[\dx]*", compact):
        return None
    return re.compile("".join(r"\d" if char == "x" else char for char in compact))


def _find_section(headings: list[_Heading], section: str) -> tuple[_Heading | None, bool]:
    """Find the heading a ``section`` refers to: an anchor, a text fragment or heading text.

    Returns the heading, or ``None``, and whether the match is exact. When no anchor or heading
    text matches exactly, two looser matches are tried, because the search index's anchors do not
    always match the page's: the anchor or text with only letters and digits compared, then an
    ``x`` placeholder anchor such as ``9xxx`` against a number in the heading text.
    """
    wanted = unquote(section).strip().lstrip("#")
    if wanted.startswith(":~:text="):
        directive = wanted[len(":~:text=") :]
        target = directive.split(",")[0].split("-,")[-1].strip().casefold()
        for heading in headings:
            if heading.text.casefold() == target:
                return heading, True
        found = next((h for h in headings if target and target in h.text.casefold()), None)
        return found, False
    for heading in headings:
        if heading.anchor == wanted:
            return heading, True
    slugged = _slug(wanted)
    for heading in headings:
        if heading.anchor == slugged or heading.text.casefold() == wanted.casefold():
            return heading, True
    return _find_loosely(headings, wanted), False


def _find_loosely(headings: list[_Heading], wanted: str) -> _Heading | None:
    """The first heading whose anchor or text matches ``wanted`` in letters and digits only, else
    the first with a number that an ``x`` placeholder anchor such as ``9xxx`` matches."""
    compact = _compact(wanted)
    if compact:
        for heading in headings:
            if compact in (_compact(heading.anchor), _compact(heading.text)):
                return heading
    pattern = _digit_pattern(wanted)
    if pattern is not None:
        for heading in headings:
            if any(pattern.fullmatch(number) for number in re.findall(r"\d+", heading.text)):
                return heading
    return None


_CODE = re.compile(r"\d{3,6}")
_RANGE = re.compile("(\\d+)\\s*[\u2013-]\\s*(\\d+)")  # a hyphen or an en dash


def _find_table_row(page: _Page, code: str) -> tuple[_Heading | None, str, str] | None:
    """Find the row for ``code`` in a page's tables, such as an error code on the error page.

    Returns ``(heading, content, match)``. If a table row starts with ``code``, ``content`` is the
    section heading, the table's header and that row, and ``match`` is ``"table_row"``. Otherwise,
    if a heading names a range such as "Error codes 9000-9999" (en dash) that holds ``code``, ``content`` is
    that section and ``match`` is ``"range"``. ``None`` if neither.
    """
    if not _CODE.fullmatch(code):
        return None
    row = re.compile(rf"^\|\s*{code}\s*\|")
    lines = page.body.split("\n")
    for index, line in enumerate(lines):
        if not row.match(line):
            continue
        start = index
        while start > 0 and lines[start - 1].startswith("|"):
            start -= 1
        header = lines[start : start + 2] if start + 2 <= index else []
        heading = next((h for h in reversed(page.headings) if h.line <= index), None)
        title = [lines[heading.line], ""] if heading is not None else []
        return heading, "\n".join([*title, *header, line]), "table_row"
    number = int(code)
    for heading in page.headings:
        found = _RANGE.search(heading.text)
        if found and int(found.group(1)) <= number <= int(found.group(2)):
            return heading, _section_lines(page, heading), "range"
    return None


def _section_lines(page: _Page, heading: _Heading) -> str:
    """The text from ``heading`` to the next heading of the same or a higher level."""
    lines = page.body.split("\n")
    end = len(lines)
    for other in page.headings:
        if other.line > heading.line and other.level <= heading.level:
            end = other.line
            break
    return "\n".join(lines[heading.line : end]).strip("\n")


def _truncate(content: str, max_chars: int) -> str:
    """Cut ``content`` to at most ``max_chars`` at a paragraph boundary outside a code fence.

    If the last such boundary would keep less than half of ``max_chars`` (a long table or list
    after a heading), cut at the last line break outside a code fence instead, so the first rows
    are kept. If there is neither, cut at the last whitespace.
    """
    boundary = -1
    line_break = -1
    fence: tuple[str, int] | None = None
    position = 0
    for line in content.split("\n"):
        opening = _FENCE_OPEN.match(line)
        if fence is not None:
            if (
                opening is not None
                and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= fence[1]
                and not opening.group(2).strip()
            ):
                fence = None
        elif opening is not None:
            fence = (opening.group(1)[0], len(opening.group(1)))
        elif not line.strip() and position <= max_chars:
            boundary = position
        position += len(line) + 1
        if fence is None and opening is None and position - 1 <= max_chars:
            line_break = position - 1
    if boundary * 2 < max_chars and line_break > boundary:
        return content[:line_break].rstrip()
    if boundary > 0:
        return content[:boundary].rstrip()
    cut = content[:max_chars]
    space = max(cut.rfind(" "), cut.rfind("\n"))
    return (cut[:space] if space > 0 else cut).rstrip()


def _outline(headings: list[_Heading]) -> dict[str, Any]:
    entries = [
        {"level": h.level, "heading": h.text, "anchor": h.anchor} for h in headings[:_OUTLINE_CAP]
    ]
    result: dict[str, Any] = {"outline": entries}
    if len(headings) > _OUTLINE_CAP:
        result["outline_truncated"] = True
    return result


def _table_row_result(
    result: dict[str, Any],
    heading: _Heading | None,
    content: str,
    *,
    match: str,
    requested: str,
    max_chars: int,
) -> dict[str, Any]:
    """The get_docs_page answer for a section found by :func:`_find_table_row`."""
    cut = content if len(content) <= max_chars else _truncate(content, max_chars)
    answer = {
        **result,
        "section": {"heading": heading.text, "anchor": heading.anchor} if heading else None,
        "content": cut,
        "total_chars": len(content),
        "truncated": len(cut) < len(content),
        "section_found": True,
        "section_match": match,
    }
    if match == "range":
        answer["note"] = (
            f"{requested.strip()} is not listed on this page; content is the section for its range."
        )
    return answer


async def get_docs_page(
    http_client: httpx.AsyncClient,
    base_url: str,
    cache: TtlCache[str, Any] | None,
    *,
    url: str,
    section: str | None = None,
    max_chars: int = 20000,
) -> dict[str, Any]:
    """Read a documentation page, or one section of it, as Markdown.

    Args:
        http_client: The shared HTTP client. No credentials are sent.
        base_url: The docs host. ``url`` must be on this host.
        cache: Caches downloaded pages for a few minutes. ``None`` turns caching off.
        url: A page URL from :func:`search_docs`, or a path such as ``/docs/en/qiskit/x``. An
            old path that the site redirects is followed. A ``#anchor`` or ``#:~:text=``
            fragment selects a section.
        section: An anchor or heading text. It wins over the fragment.
        max_chars: The most characters of content to return.

    Raises:
        ValueError: If an argument is invalid.
        ApiError: If the page cannot be fetched. For a page that does not exist, the body says
            to find it with :func:`search_docs`.
    """
    if not _MIN_MAX_CHARS <= max_chars <= _MAX_MAX_CHARS:
        raise ValueError(
            f"max_chars must be between {_MIN_MAX_CHARS} and {_MAX_MAX_CHARS}, got {max_chars!r}"
        )
    page_url, fragment = _normalize_url(base_url, url)
    requested = section if section else fragment or None

    async def _load() -> tuple[str, _Page]:
        return await _fetch_page(http_client, page_url)

    read_url, page = await _load() if cache is None else await cache.get(page_url, _load)

    result: dict[str, Any] = {
        "url": read_url,
        "title": page.title,
        "description": page.description,
    }
    if read_url != page_url:
        result["moved_from"] = page_url
        result["moved_note"] = (
            f"{page_url} has moved. The site redirects it to url, which this page was read from."
        )
    heading: _Heading | None = None
    exact = True
    if requested:
        heading, exact = _find_section(page.headings, requested)
        table = _find_table_row(page, requested.strip()) if heading is None else None
        if table is not None:
            row_heading, row_content, match = table
            return _table_row_result(
                result,
                row_heading,
                row_content,
                match=match,
                requested=requested,
                max_chars=max_chars,
            )
        if heading is None:
            return {
                **result,
                "section": None,
                "section_found": False,
                "total_chars": len(page.body),
                "truncated": False,
                **_outline(page.headings),
            }
    full = _section_lines(page, heading) if heading is not None else page.body.strip()
    content = full if len(full) <= max_chars else _truncate(full, max_chars)
    truncated = len(content) < len(full)
    result.update(
        {
            "section": {"heading": heading.text, "anchor": heading.anchor} if heading else None,
            "content": content,
            "total_chars": len(full),
            "truncated": truncated,
        }
    )
    if requested:
        result["section_found"] = True
        result["section_match"] = "exact" if exact else "approximate"
    if heading is None or truncated:
        result.update(_outline(page.headings))
    return result
