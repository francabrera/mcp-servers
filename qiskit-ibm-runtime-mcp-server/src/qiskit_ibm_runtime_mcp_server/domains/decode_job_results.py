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
"""Decode a job's raw results JSON into a readable form, if possible.

Decoding is an in-process call to
:class:`qiskit_ibm_runtime.decoders.executor.decoder.ExecutorResultDecoder` (named
``QuantumProgramResultDecoder`` before qiskit-ibm-runtime 0.53). This
module then turns a ``PrimitiveResult`` or a ``QuantumProgramResult`` into JSON-serializable data.

Older jobs use a legacy format. They ran before the schema-versioned "executor" results pipeline,
and their payload has no ``schema_version`` key. The whole payload is a
``qiskit_ibm_runtime.json.RuntimeDecoder`` encoding of a ``PrimitiveResult``: ``{"__type__": ...,
"__value__": ...}``.

``QuantumProgramResultDecoder.decode`` cannot read this format. It first rebuilds the
``PrimitiveResult`` with ``RuntimeDecoder``, then reads ``decoded["schema_version"]``. Indexing a
``PrimitiveResult`` with a string raises ``TypeError: list indices must be integers or slices, not
str``. This error looks like a schema mismatch, but the real cause is the legacy format. So
:func:`decode_job_results` checks for the legacy format first and decodes it with ``RuntimeDecoder``
only.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import zlib
from dataclasses import dataclass
from typing import Any


# The answer budget of ``job_get_results``, in characters of JSON. It matches the
# ``job_get_circuits`` text budget.
MAX_ANSWER_CHARS = 200_000
# The most bitstrings kept per register in that answer. ``plot`` keeps all of them.
MAX_COUNTS_PER_REGISTER = 100
# Payloads over these are not decoded: the raw JSON's length, and the memory the declared arrays
# would take once unpacked (a packed bool tensor grows 8 times). The results are written by the
# Quantum Compute service, but their size follows the job, so a big job must not take the server down.
_MAX_RESULTS_CHARS = 64 * 1024 * 1024
_MAX_TENSOR_BYTES = 512 * 1024 * 1024
# The executor's dtype names. ``u8`` is one byte, not numpy's 8-byte ``u8``.
_EXECUTOR_DTYPE_BYTES = {"bool": 1, "u8": 1, "f64": 8, "c128": 16}
# Room kept for the answer's own keys and truncation notes (at most half the budget).
_ANSWER_OVERHEAD_CHARS = 4_000
_MAX_NOTE_PATHS = 10
# The most stripped raw array paths listed in raw_omitted; the note gives the full count.
_MAX_ARRAY_PATHS = 50


@dataclass
class DecodeOutcome:
    """The result of an attempt to decode a job's raw results.

    If ``ok`` is true, ``decoded`` holds the result. Otherwise, ``reason`` says why decoding failed.
    """

    ok: bool
    decoded: Any = None
    reason: str | None = None


def _to_jsonable(value: Any) -> Any:
    """Convert one pub-data value to a JSON-serializable form.

    Args:
        value: A ``BitArray`` (exposes ``get_counts()``), a numpy array (exposes
            ``tolist()``), or any already-JSON-serializable value.

    Returns:
        A JSON-serializable representation of ``value``.
    """
    if hasattr(value, "get_counts"):  # BitArray
        return {
            "num_shots": value.num_shots,
            "num_bits": value.num_bits,
            "counts": value.get_counts(),
        }
    if hasattr(value, "tolist"):  # numpy array (e.g. Estimator evs/stds)
        return value.tolist()
    return value


def _serialize_primitive_result(result: Any) -> dict[str, Any]:
    """Serialize a ``qiskit.primitives.PrimitiveResult`` into JSON-serializable data."""
    pubs = []
    for pub in result:
        # pub.data isn't a dict - .keys() is its actual (DataBin) API, not dict.keys().
        field_names = pub.data.keys()
        data = {name: _to_jsonable(getattr(pub.data, name)) for name in field_names}
        pubs.append({"data": data, "metadata": pub.metadata})
    return {"type": "primitive_result", "pubs": pubs, "metadata": result.metadata}


def _bool_tensor_to_counts(value: Any) -> dict[str, int] | None:
    """Rebuild shot counts from a boolean tensor, or return ``None`` if ``value`` is not one.

    The last axis is bits and the one before it is shots. Any leading axes are the pub's shape (an
    executor v2.0 payload has shape ``(*pub_shape, shots, bits)``). Shots at every position of the
    pub's shape are counted together, as ``BitArray.get_counts()`` does with no ``loc``. Qiskit's
    bitstrings put classical bit 0 at the right, so each shot is reversed (``row[::-1]``) before it
    becomes a bitstring.

    Args:
        value: A numpy array, expected to have at least 2 dimensions and dtype bool.

    Returns:
        A map of bitstring to shot count, or ``None`` if ``value`` is not a bool tensor with at
        least 2 dimensions.
    """
    import numpy as np

    if value.ndim < 2 or str(value.dtype) != "bool":
        return None
    if value.shape[-1] == 0:
        # A register with no classical bits: every shot is the empty bitstring, as in
        # BitArray.get_counts(). (format(0, "00b") would give "0", and reshape(-1, 0) fails.)
        shots = math.prod(value.shape[:-1])
        return {"": shots} if shots else {}
    rows = value.reshape(-1, value.shape[-1])
    if rows.shape[0] == 0:
        return {}
    # Count distinct rows with numpy, then build a bitstring only for each distinct row. A
    # per-shot Python loop held the GIL for seconds on a few million shots.
    width = rows.shape[1]
    packed = np.packbits(rows[:, ::-1], axis=1)  # the reversed row's bits, zero-padded at the end
    if packed.shape[1] <= 8:
        # Up to 64 bits: one integer per shot, which np.unique sorts much faster than rows.
        keys = np.zeros(packed.shape[0], dtype=np.uint64)
        for column in range(packed.shape[1]):
            keys = (keys << np.uint64(8)) | packed[:, column].astype(np.uint64)
        keys >>= np.uint64(packed.shape[1] * 8 - width)  # drop the padding
        values, first, counts = np.unique(keys, return_index=True, return_counts=True)
        order = np.argsort(first, kind="stable")  # first-seen order, as a per-shot loop gives
        return {format(int(values[i]), f"0{width}b"): int(counts[i]) for i in order}
    _, first, counts = np.unique(packed, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first, kind="stable")
    return {
        "".join("1" if bit else "0" for bit in rows[first[i], ::-1]): int(counts[i]) for i in order
    }


# The executor returns the measurement-twirling bit flips of register ``name`` as
# ``measurement_flips.<name>``. qiskit-ibm-runtime's Sampler post-processor XORs them into the
# register; they are not shots themselves.
_TWIRLING_PREFIX = "measurement_flips."


def _register_entries(item: Any) -> dict[str, Any]:
    """Describe each array of one executor item, with counts for its classified registers.

    An array is a classified register if it is a bool tensor of at least 2 dimensions,
    ``(..., shots, bits)``, and its name does not start with ``measurement_flips.``. The executor
    returns classical registers as bool arrays only for ``meas_level="classified"`` (kerneled
    data is complex), and the flips arrays are bit-flip corrections, not shots. If the item has
    ``measurement_flips.<name>``, the flips are XORed into the register first, as the Sampler
    post-processor does, and the entry has ``twirling_undone: true``. Every entry keeps its
    ``shape`` and ``dtype``. A register entry also has ``num_shots`` (the shots axis, the last but
    one), ``num_bits`` and ``counts`` (summed over every leading axis, such as randomizations and
    parameter sweeps, as ``BitArray.get_counts()`` does).
    """
    import numpy as np

    entries: dict[str, Any] = {}
    for name, value in item.items():
        entry: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        entries[name] = entry
        if name.startswith(_TWIRLING_PREFIX) or value.ndim < 2 or str(value.dtype) != "bool":
            continue
        bits = value
        flips = item.get(f"{_TWIRLING_PREFIX}{name}") if hasattr(item, "get") else None
        if flips is not None:
            try:
                bits = np.bitwise_xor(value, flips)
            except ValueError:
                continue  # flips that do not broadcast: the bits cannot be untwirled
            if bits.shape != value.shape:
                continue
        counts = _bool_tensor_to_counts(bits)
        if counts is None:
            continue
        entry.update(num_shots=bits.shape[-2], num_bits=bits.shape[-1], counts=counts)
        if flips is not None:
            entry["twirling_undone"] = True
    return entries


def _sampler_v2_manual_unpack(result: Any) -> dict[str, Any]:
    """Rebuild sampler_v2 counts directly from raw per-shot bool tensors.

    qiskit-ibm-runtime does not post-process this payload: it has no semantic_role (schema v0.2,
    or a v2.0 job submitted from Composer), or the post-processor version is not registered. But
    passthrough_data says the result is from sampler_v2. So this function rebuilds the counts,
    instead of reporting only shape and dtype. ``num_shots`` and ``num_bits`` come from the last
    two axes, since a v2.0 tensor has the pub's shape in front of them. Registers are found as
    :func:`_register_entries` describes.
    """
    pubs = []
    for item in result:
        data: dict[str, Any] = {}
        for name, entry in _register_entries(item).items():
            if name.startswith(_TWIRLING_PREFIX):
                continue
            data[name] = (
                {k: v for k, v in entry.items() if k not in ("shape", "dtype")}
                if "counts" in entry
                else entry
            )
        pubs.append({"data": data})
    return {"type": "primitive_result", "pubs": pubs, "manually_unpacked": True}


def _executor_result_decoder() -> Any:
    """Return qiskit-ibm-runtime's decoder for schema-versioned (Executor) results.

    qiskit-ibm-runtime 0.53 renamed ``decoders.quantum_program.decoder.QuantumProgramResultDecoder``
    to ``decoders.executor.decoder.ExecutorResultDecoder``. Both decode the same payloads.

    Raises:
        ImportError: If neither is available.
    """
    try:
        from qiskit_ibm_runtime.decoders.executor.decoder import (
            ExecutorResultDecoder,
        )
    except ImportError:
        from qiskit_ibm_runtime.decoders.quantum_program.decoder import (
            QuantumProgramResultDecoder,
        )

        return QuantumProgramResultDecoder
    return ExecutorResultDecoder


def _serialize_quantum_program_result(result: Any) -> dict[str, Any]:
    """Serialize a ``QuantumProgramResult`` into JSON-serializable data.

    If the passthrough data names a ``sampler_v2`` post-processing context, this calls
    :func:`_sampler_v2_manual_unpack`. Otherwise, it reports each tensor's shape and dtype, and
    adds counts for the classified registers (see :func:`_register_entries`).
    """
    passthrough = result.passthrough_data if isinstance(result.passthrough_data, dict) else {}
    context = (passthrough.get("post_processor") or {}).get("context")

    if context == "sampler_v2":
        return _sampler_v2_manual_unpack(result)

    items = [_register_entries(item) for item in result]
    return {"type": "quantum_program_result", "items": items}


def _is_legacy_runtime_decoder_payload(raw_results_json: str) -> bool:
    """Return whether ``raw_results_json`` uses the legacy ``__type__`` format.

    The legacy top level is always ``{"__type__": ..., "__value__": ...}`` with no
    ``schema_version`` key. The two formats never overlap, so a plain ``json.loads`` is enough to
    tell them apart. It is cheaper than ``RuntimeDecoder``, which rebuilds the objects. If parsing
    fails, this returns ``False``, and the caller's decode attempt reports the real error.
    """
    try:
        parsed = json.loads(raw_results_json)
    except Exception:
        return False
    return isinstance(parsed, dict) and "__type__" in parsed and "schema_version" not in parsed


def _is_plain_json_v2_payload(raw_results_json: str) -> bool:
    """Return whether ``raw_results_json`` is a plain-JSON V2 primitive result.

    Some Estimator and Sampler jobs return
    ``{"results": [{"data": ..., "metadata": ...}], "metadata": {"version": 2}}`` with no
    ``__type__`` and no ``schema_version``. qiskit-ibm-runtime has no decoder for it.
    """
    try:
        parsed = json.loads(raw_results_json)
    except Exception:
        return False
    return (
        isinstance(parsed, dict)
        and isinstance(parsed.get("results"), list)
        and isinstance(parsed.get("metadata"), dict)
        and parsed["metadata"].get("version") == 2
        and "schema_version" not in parsed
        and "__type__" not in parsed
    )


def _plain_json_pub_data(data: Any) -> Any:
    """Build a ``DataBin`` from one plain-JSON pub's ``data`` dict.

    Raises:
        ValueError: If a field has a shape this decoder does not know.
    """
    import numpy as np
    from qiskit.primitives.containers import BitArray, DataBin

    if not isinstance(data, dict):
        raise ValueError("pub data is not an object")
    fields: dict[str, Any] = {}
    for name, value in data.items():
        if isinstance(value, dict) and "samples" in value and "num_bits" in value:
            samples, num_bits = value["samples"], value["num_bits"]
            if not isinstance(samples, list) or any(isinstance(s, (list, dict)) for s in samples):
                raise ValueError(f"nested samples are not supported (field {name!r})")
            if any(isinstance(s, str) and int(s, 16).bit_length() > num_bits for s in samples):
                raise ValueError(
                    f"a sample in field {name!r} has more bits than num_bits={num_bits}"
                )
            fields[name] = BitArray.from_samples(samples, num_bits)
        elif name in ("evs", "stds", "ensemble_standard_error") and isinstance(
            value, (int, float, list)
        ):
            if _has_bool(value):
                raise ValueError(f"field {name!r} has boolean values, not numbers")
            fields[name] = np.asarray(value, dtype=float)
        else:
            raise ValueError(f"unknown data shape for field {name!r}")
    if "evs" in fields and "stds" in fields and fields["evs"].shape != fields["stds"].shape:
        raise ValueError(
            f"evs shape {fields['evs'].shape} does not match stds shape {fields['stds'].shape}"
        )
    return DataBin(**fields)


def _has_bool(value: Any) -> bool:
    if isinstance(value, list):
        return any(_has_bool(item) for item in value)
    return isinstance(value, bool)


def _decode_plain_json_v2(raw_results_json: str) -> Any:
    """Rebuild a ``PrimitiveResult`` from a plain-JSON V2 payload."""
    from qiskit.primitives import PrimitiveResult, PubResult
    from qiskit.primitives.containers import SamplerPubResult

    parsed = json.loads(raw_results_json)
    pubs = []
    for item in parsed["results"]:
        if not isinstance(item, dict):
            raise ValueError("a results entry is not an object")
        data = _plain_json_pub_data(item.get("data"))
        metadata = item.get("metadata") or {}
        is_sampler = any(hasattr(value, "get_counts") for value in data.values())
        pubs.append(
            SamplerPubResult(data, metadata=metadata)
            if is_sampler
            else PubResult(data, metadata=metadata)
        )
    return PrimitiveResult(pubs, metadata=parsed["metadata"])


def _declared_tensor_bytes(value: Any) -> int:
    """The bytes one ``{"data", "shape", "dtype"}`` array takes once decoded, or 0 if not one."""
    import numpy as np

    shape, dtype = value.get("shape"), value.get("dtype")
    if not isinstance(shape, list) or not all(
        isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in shape
    ):
        return 0
    itemsize = _EXECUTOR_DTYPE_BYTES.get(dtype) if isinstance(dtype, str) else None
    if itemsize is None:
        try:
            itemsize = max(np.dtype(dtype).itemsize, 1)
        except TypeError:
            itemsize = 16  # unknown: assume the widest executor dtype
    return math.prod(shape) * itemsize


# The ``RuntimeDecoder`` types whose ``__value__`` is base64 of zlib-compressed data. The decoder
# inflates them with no size limit, so their inflated size is measured first.
_COMPRESSED_RUNTIME_TYPES = frozenset({"ndarray", "QuantumCircuit", "Instruction"})
_INFLATE_CHUNK = 1024 * 1024


def _inflated_bytes(value: str, limit: int) -> int:
    """The size ``value`` (base64 of zlib data) inflates to, counting at most ``limit + 1`` bytes.

    Data that is not valid base64 or zlib counts as 0: the decoder then fails on it anyway.
    """
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return 0
    decompressor = zlib.decompressobj()
    total = 0
    try:
        while data and total <= limit:
            # Inflate in 1 MiB pieces and drop each one: only the size is needed.
            total += len(decompressor.decompress(data, min(_INFLATE_CHUNK, limit + 1 - total)))
            data = decompressor.unconsumed_tail
    except zlib.error:
        return 0
    return total


def _input_limit_error(raw_results_json: str) -> str | None:
    """Return why ``raw_results_json`` is too big to decode, or ``None`` if it is not.

    Checked before any decoder runs: the payload's length, then the memory its declared arrays
    would take. A packed tensor is small on the wire but unpacks to one byte per bool. For the
    legacy ``RuntimeDecoder`` format, the compressed values (arrays and circuits) are inflated
    with a bound first, because the decoder itself inflates them with no limit.
    """
    if len(raw_results_json) > _MAX_RESULTS_CHARS:
        return (
            f"not decoded: the results are {len(raw_results_json):,} characters, over the limit "
            f"of {_MAX_RESULTS_CHARS:,}"
        )
    try:
        parsed = json.loads(raw_results_json)
    except Exception:
        return None  # the decode attempt reports the real error
    total = 0
    pending: list[Any] = [parsed]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
            if isinstance(value.get("data"), str) and "dtype" in value:
                total += _declared_tensor_bytes(value)
            elif value.get("__type__") in _COMPRESSED_RUNTIME_TYPES and isinstance(
                value.get("__value__"), str
            ):
                total += _inflated_bytes(value["__value__"], _MAX_TENSOR_BYTES - total)
        if total > _MAX_TENSOR_BYTES:
            break
    if total > _MAX_TENSOR_BYTES:
        return (
            f"not decoded: the results' arrays would need {total:,} bytes of memory, over the "
            f"limit of {_MAX_TENSOR_BYTES:,}"
        )
    return None


def decode_job_results(raw_results_json: str) -> DecodeOutcome:
    """Decode a job's raw results JSON. On any error, return the failure reason.

    Legacy jobs (see the module docstring) are detected first and decoded with ``RuntimeDecoder``
    only.

    Args:
        raw_results_json: The raw results payload, as a JSON string.

    Returns:
        ``DecodeOutcome(ok=True, decoded=...)`` on success. ``DecodeOutcome(ok=False, reason=...)``
        if the payload is over an input limit, ``qiskit_ibm_runtime`` is not installed, or
        decoding fails.
    """
    limit_error = _input_limit_error(raw_results_json)
    if limit_error is not None:
        return DecodeOutcome(ok=False, reason=limit_error)
    return _decode_within_limits(raw_results_json)


def _decode_within_limits(raw_results_json: str) -> DecodeOutcome:
    """Decode a payload that passed the input limits. See :func:`decode_job_results`."""
    if _is_plain_json_v2_payload(raw_results_json):
        try:
            result = _decode_plain_json_v2(raw_results_json)
        except Exception as error:  # decode failure is data, not a crash - report it
            return DecodeOutcome(ok=False, reason=f"decode failed: {error}")
    elif _is_legacy_runtime_decoder_payload(raw_results_json):
        try:
            from qiskit_ibm_runtime.json import RuntimeDecoder
        except ImportError as error:
            return DecodeOutcome(ok=False, reason=f"qiskit-ibm-runtime not available: {error}")

        try:
            result = json.loads(raw_results_json, cls=RuntimeDecoder)
        except Exception as error:  # decode failure is data, not a crash - report it
            return DecodeOutcome(ok=False, reason=f"decode failed: {error}")
    else:
        try:
            result_decoder = _executor_result_decoder()
        except ImportError as error:
            return DecodeOutcome(ok=False, reason=f"qiskit-ibm-runtime not available: {error}")

        try:
            result = result_decoder.decode(raw_results_json)
        except Exception as error:  # decode failure is data, not a crash - report it
            return DecodeOutcome(ok=False, reason=f"decode failed: {error}")

    from qiskit.primitives import PrimitiveResult

    payload = (
        _serialize_primitive_result(result)
        if isinstance(result, PrimitiveResult)
        else _serialize_quantum_program_result(result)
    )
    # Metadata can hold objects that are not JSON (ExecutionSpans, datetimes, numpy scalars).
    # Make the whole form plain JSON here, so the answer can be measured and sent.
    return DecodeOutcome(ok=True, decoded=json.loads(json.dumps(payload, default=_json_default)))


def _json_default(value: Any) -> Any:
    """Turn a value ``json`` cannot encode into one it can: a list for arrays, else text."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


# ---- answer budget ---------------------------------------------------------------------------


def _size(value: Any) -> int:
    """The length of ``value`` as compact-enough JSON (``json.dumps`` defaults)."""
    if isinstance(value, str) and len(value) > MAX_ANSWER_CHARS * 2:
        return len(value) + 2  # escaping only adds to it; skip encoding a huge string
    return len(json.dumps(value))


def _is_counts_entry(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("counts"), dict)


def _top_counts(entry: dict[str, Any], top: int) -> bool:
    """Cut ``entry["counts"]`` to its ``top`` biggest in place. Return whether it was cut."""
    counts: dict[str, int] = entry["counts"]
    if len(counts) <= top:
        return False
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    entry["counts"] = dict(ranked[:top])
    entry["num_distinct"] = len(ranked)
    entry["other_shots"] = sum(count for _, count in ranked[top:])
    entry["counts_truncated"] = True
    return True


class _Budget:
    """Characters left for the answer, and what was left out to stay under it."""

    def __init__(self, chars: int) -> None:
        self.left = chars
        self.omitted: list[str] = []

    def take(self, path: str, value: Any) -> Any:
        """Keep ``value`` if it fits. Otherwise return a small stand-in and record ``path``."""
        size = _size(value)
        if size <= self.left:
            self.left -= size
            return value
        self.omitted.append(path)
        if _is_counts_entry(value):
            stand_in = {k: v for k, v in value.items() if k != "counts"}
            stand_in.update(counts=None, counts_omitted=True)
            stand_in.setdefault("num_distinct", len(value["counts"]))
        else:
            stand_in = {"omitted": True, "chars": size}
        self.left -= _size(stand_in)
        return stand_in


def _fit_mapping(budget: _Budget, path: str, mapping: Any) -> Any:
    if not isinstance(mapping, dict):
        return budget.take(path, mapping)
    return {key: budget.take(f"{path}.{key}", value) for key, value in mapping.items()}


def _fit_decoded(decoded: Any, budget: _Budget) -> Any:
    """Keep the decoded fields in order while they fit, and replace the rest with stand-ins."""
    if not isinstance(decoded, dict):
        return budget.take("decoded", decoded)
    fitted: dict[str, Any] = {}
    for key, value in decoded.items():
        if key == "pubs" and isinstance(value, list):
            fitted[key] = [
                {
                    name: _fit_mapping(budget, f"decoded.pubs[{index}].{name}", part)
                    for name, part in pub.items()
                }
                if isinstance(pub, dict)
                else budget.take(f"decoded.pubs[{index}]", pub)
                for index, pub in enumerate(value)
            ]
        elif key == "items" and isinstance(value, list):
            fitted[key] = [
                _fit_mapping(budget, f"decoded.items[{index}]", item)
                for index, item in enumerate(value)
            ]
        else:
            fitted[key] = budget.take(f"decoded.{key}", value)
    return fitted


def _cut_counts(decoded: Any, top: int) -> int:
    """Cut every register's counts in ``decoded`` to ``top``. Return how many were cut."""
    if not isinstance(decoded, dict):
        return 0
    cut = 0
    for data in register_maps(decoded):
        cut += sum(_top_counts(entry, top) for entry in data.values() if _is_counts_entry(entry))
    return cut


def register_maps(decoded: Any) -> list[dict[str, Any]]:
    """The name-to-entry map of each pub (``pubs[i].data``) or executor item (``items[i]``)."""
    if not isinstance(decoded, dict):
        return []
    if decoded.get("type") == "quantum_program_result":
        return [item for item in decoded.get("items") or [] if isinstance(item, dict)]
    maps = []
    for pub in decoded.get("pubs") or []:
        data = pub.get("data") if isinstance(pub, dict) else None
        if isinstance(data, dict):
            maps.append(data)
    return maps


def _paths_note(paths: list[str]) -> str:
    shown = ", ".join(paths[:_MAX_NOTE_PATHS])
    more = len(paths) - _MAX_NOTE_PATHS
    return shown + (f", and {more} more" if more > 0 else "")


def _fit_raw(raw: Any, budget: _Budget, notes: list[str]) -> tuple[Any, list[str]]:
    """Fit the raw payload into what is left of ``budget``. Return it and the fields left out.

    A raw that fits is kept as it is. Otherwise a dict keeps its top-level fields in order while
    they fit. Anything else (text that is not a JSON object) is left out whole: ``None``, with
    ``["raw"]`` left out.
    """
    if _size(raw) <= budget.left:
        budget.left -= _size(raw)
        return raw, []
    fields: Any = raw
    if not isinstance(fields, dict):
        return None, ["raw"]
    kept: dict[str, Any] = {}
    omitted: list[str] = []
    budget.left -= 2  # the braces
    for key, value in fields.items():
        size = _size(value) + _size(key) + 2
        if size <= budget.left:
            budget.left -= size
            kept[key] = value
        else:
            omitted.append(key)
    return kept, omitted


def _raw_as_object(raw: Any) -> Any:
    """Return ``raw`` parsed as JSON if it is text that holds a JSON object, else unchanged.

    The API can send JSON results with a text content type. An agent reads an object far more
    easily than the same object escaped inside a string, and it can then be cut field by field.
    """
    if not isinstance(raw, str):
        return raw
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    return parsed if isinstance(parsed, dict) else raw


def _array_stand_in(value: Any) -> dict[str, Any]:
    return {"omitted": True, "chars": _size(value)}


def _strip_raw_arrays(raw: Any, path: str = "") -> tuple[Any, list[str]]:
    """Replace the measurement data arrays in ``raw`` with stand-ins. Return it and their paths.

    Only used once decoding succeeded, since ``decoded`` then holds the same data in readable
    form. Three array forms are replaced by ``{"omitted": true, "chars": n}``: the base64
    ``data`` of an executor tensor (an object with ``data``, ``shape`` and ``dtype``), the
    ``__value__`` of a legacy ``{"__type__": "ndarray"}`` value, and the ``samples`` list of a
    plain-JSON register (an object with ``samples`` and ``num_bits``). Everything else, such as
    shapes, dtypes, ``num_bits`` and metadata, is kept. ``raw`` is not changed; the parts that
    change are copied.
    """
    if isinstance(raw, list):
        items: list[Any] = []
        paths: list[str] = []
        for index, value in enumerate(raw):
            kept, found = _strip_raw_arrays(value, f"{path}[{index}]")
            items.append(kept)
            paths.extend(found)
        return (items, paths) if paths else (raw, [])
    if not isinstance(raw, dict):
        return raw, []
    array_key = None
    if isinstance(raw.get("data"), str) and "shape" in raw and "dtype" in raw:
        array_key = "data"
    elif raw.get("__type__") == "ndarray" and isinstance(raw.get("__value__"), str):
        array_key = "__value__"
    elif isinstance(raw.get("samples"), list) and "num_bits" in raw:
        array_key = "samples"
    fields: dict[str, Any] = {}
    paths = []
    for key, value in raw.items():
        key_path = f"{path}.{key}" if path else str(key)
        if key == array_key:
            fields[key] = _array_stand_in(value)
            paths.append(key_path)
            continue
        kept, found = _strip_raw_arrays(value, key_path)
        fields[key] = kept
        paths.extend(found)
    return (fields, paths) if paths else (raw, [])


def bound_results_answer(
    raw: Any,
    outcome: DecodeOutcome,
    *,
    max_chars: int | None = MAX_ANSWER_CHARS,
    top_counts: int | None = MAX_COUNTS_PER_REGISTER,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Build the ``job_get_results`` answer from the raw payload and its decode outcome.

    The answer always has the same six keys: ``raw`` (the raw payload as an object, or a bare
    string if it is not JSON text holding an object, or ``None`` if it was left out), ``decoded`` (``None`` if decoding failed), ``decode_error``
    (``None`` on success), ``truncated``, ``truncation_notes`` (what was cut) and ``raw_omitted``
    (the paths of the raw data arrays and top-level raw fields left out, or ``["raw"]`` if the
    whole payload was).

    Each register's counts are cut to the ``top_counts`` most frequent bitstrings, with
    ``num_distinct``, ``other_shots`` (the shots of the rest) and ``counts_truncated``. The answer
    then has to fit ``max_chars`` characters of JSON. The decoded form comes first: its fields are
    kept in order while they fit, and later ones become stand-ins (a register keeps its totals
    with ``counts`` null; other fields become ``{"omitted": true, "chars": n}``). The raw payload
    gets what is left: whole if it fits, else its top-level fields in order while they fit. Text
    holding a JSON object is parsed into the object first; other text over the budget is left out.

    If decoding succeeded and ``include_raw`` is false, the measurement data arrays in ``raw`` are
    replaced by stand-ins first (see :func:`_strip_raw_arrays`), since ``decoded`` holds the same
    data. Their paths are added to ``raw_omitted``, at most 50 of them, and a note gives the count.

    Args:
        raw: The raw results, a dict or a bare string.
        outcome: The decode outcome. Its ``decoded`` is changed in place.
        max_chars: The answer budget. ``None`` turns it off.
        top_counts: Counts kept per register. ``None`` keeps all of them.
        include_raw: Keep the data arrays in ``raw`` even if decoding succeeded. The answer
            budget still applies.
    """
    notes: list[str] = []
    raw = _raw_as_object(raw)
    decoded = outcome.decoded if outcome.ok else None
    array_paths: list[str] = []
    if outcome.ok and not include_raw:
        raw, array_paths = _strip_raw_arrays(raw)
        if array_paths:
            notes.append(
                f"{len(array_paths)} data array(s) were left out of raw because decoded holds "
                "the same data; pass include_raw=true for the full raw payload."
            )
    if top_counts is not None:
        cut = _cut_counts(decoded, top_counts)
        if cut:
            notes.append(
                f"Counts of {cut} register(s) were cut to the top {top_counts} bitstrings; "
                "num_distinct and other_shots give the totals. plot with chart='job_results' "
                "charts the full counts."
            )
    decode_error = None if outcome.ok else (outcome.reason or "decode failed")[:2_000]

    raw_omitted: list[str] = []
    if max_chars is not None:
        overhead = min(_ANSWER_OVERHEAD_CHARS, max_chars // 2)
        listed = _size(array_paths[:_MAX_ARRAY_PATHS])
        budget = _Budget(max(max_chars - overhead - _size(decode_error) - listed, 0))
        decoded = _fit_decoded(decoded, budget)
        if budget.omitted:
            notes.append(
                f"Left out of decoded to stay under the {max_chars:,}-character answer budget: "
                f"{_paths_note(budget.omitted)}."
            )
        raw, raw_omitted = _fit_raw(raw, budget, notes)
        if raw_omitted:
            notes.append(
                f"Raw field(s) left out to stay under the {max_chars:,}-character answer budget: "
                f"{_paths_note(raw_omitted)}."
            )
    raw_omitted = [*array_paths[:_MAX_ARRAY_PATHS], *raw_omitted]

    return {
        "raw": raw,
        "decoded": decoded,
        "decode_error": decode_error,
        # Stripped raw arrays are not a cut: decoded holds the same data.
        "truncated": len(notes) > (1 if array_paths else 0),
        "truncation_notes": notes,
        "raw_omitted": raw_omitted,
    }
