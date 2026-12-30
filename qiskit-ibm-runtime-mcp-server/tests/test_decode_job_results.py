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
"""Tests for domains/decode_job_results.py.

The TS source's equivalent spec mocks a spawned ``python3`` subprocess (stdin/stdout/stderr
events, a 10-second timeout). None of that exists in this Python port - decoding is a plain
in-process call - so these tests instead exercise the actual serialization logic (the only
part of the original module worth porting) directly, plus the top-level success/failure paths
of :func:`decode_job_results` itself.
"""

from __future__ import annotations

import base64
import json
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np

from qiskit_ibm_runtime_mcp_server.domains import decode_job_results as decode_module
from qiskit_ibm_runtime_mcp_server.domains.decode_job_results import (
    DecodeOutcome,
    _bool_tensor_to_counts,
    _executor_result_decoder,
    _is_legacy_runtime_decoder_payload,
    _sampler_v2_manual_unpack,
    _serialize_primitive_result,
    _serialize_quantum_program_result,
    _to_jsonable,
    bound_results_answer,
    decode_job_results,
)


# A real raw results payload captured from a sampler_v2 job run 2026-03-23, before the
# schema-versioned executor pipeline existed - the whole payload is a plain
# qiskit_ibm_runtime.json.RuntimeDecoder "__type__"/"__value__" encoding of a PrimitiveResult,
# with no "schema_version" key anywhere. Regression fixture for the bug where
# QuantumProgramResultDecoder.decode would reconstruct the PrimitiveResult via RuntimeDecoder
# first, then try decoded["schema_version"] on it - indexing a real PrimitiveResult (whose
# __getitem__ delegates to an internal list) with a string raised "TypeError: list indices
# must be integers or slices, not str", which read like an unrelated schema mismatch.
_LEGACY_SAMPLER_V2_RAW_JSON = (
    Path(__file__).parent / "fixtures" / "sampler_v2_pre_schema_versioned_raw_result.json"
).read_text()

# A real raw results payload from a sampler_v2 job submitted from Composer (executor schema v2.0,
# 1024 shots, a 4-bit register "c"). It has "semantic_role": null, so qiskit-ibm-runtime returns a
# bare QuantumProgramResult instead of post-processing it, and its bool tensor is 3-D,
# (pub shape [1], shots, bits). Regression fixture for the bug where the manual sampler_v2 unpack
# accepted only 2-D tensors and reported just the shape and dtype, so plot had no counts to draw.
_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON = (
    Path(__file__).parent / "fixtures" / "sampler_v2_executor_v2_0_no_semantic_role_raw_result.json"
).read_text()

# A real raw results payload from a Sampler V2 job (2025-11-25, 4096 shots, a 2-bit
# register "cr"). Its result metadata holds ExecutionSpans, which is not JSON: the tool's answer
# could not be serialized, so the client got no structured content.
_SAMPLER_V2_EXECUTION_SPANS_RAW_JSON = (
    Path(__file__).parent / "fixtures" / "sampler_v2_execution_spans_raw_result.json"
).read_text()


class _FakeBitArray:
    """A minimal duck-typed stand-in for qiskit.primitives.BitArray."""

    def __init__(self, num_shots: int, num_bits: int, counts: dict[str, int]) -> None:
        self.num_shots = num_shots
        self.num_bits = num_bits
        self._counts = counts

    def get_counts(self) -> dict[str, int]:
        return self._counts


class TestToJsonable:
    def test_bit_array_like_value_uses_get_counts(self) -> None:
        value = _FakeBitArray(num_shots=4, num_bits=2, counts={"00": 3, "11": 1})
        assert _to_jsonable(value) == {"num_shots": 4, "num_bits": 2, "counts": {"00": 3, "11": 1}}

    def test_numpy_array_uses_tolist(self) -> None:
        value = np.array([1.5, 2.5])
        assert _to_jsonable(value) == [1.5, 2.5]

    def test_plain_value_passed_through(self) -> None:
        assert _to_jsonable(42) == 42
        assert _to_jsonable("already jsonable") == "already jsonable"
        assert _to_jsonable(None) is None


class TestBoolTensorToCounts:
    def test_reverses_each_row_so_index_0_is_the_rightmost_bit(self) -> None:
        # Row [True, True, False] (array index 0=1, 1=1, 2=0) must become "011": index 0's
        # bit ends up as the RIGHTMOST character, matching Qiskit's bit-0-is-rightmost
        # bitstring convention. Getting the reversal direction backwards would instead
        # produce "110" - this is the load-bearing assertion for that distinction.
        row = np.array([[True, True, False]], dtype=bool)
        assert _bool_tensor_to_counts(row) == {"011": 1}

    def test_known_tensor_and_expected_bitstring_with_repeated_shots(self) -> None:
        # Two shots: [True, False, True] -> reversed -> "101"; [False, False, True] ->
        # reversed -> "100". A third, repeated shot bumps "101"'s count to 2.
        tensor = np.array(
            [
                [True, False, True],
                [False, False, True],
                [True, False, True],
            ],
            dtype=bool,
        )
        assert _bool_tensor_to_counts(tensor) == {"101": 2, "100": 1}

    def test_a_register_with_no_bits_counts_the_empty_bitstring(self) -> None:
        assert _bool_tensor_to_counts(np.zeros((4, 0), dtype=bool)) == {"": 4}
        assert _bool_tensor_to_counts(np.zeros((2, 3, 0), dtype=bool)) == {"": 6}
        assert _bool_tensor_to_counts(np.zeros((0, 0), dtype=bool)) == {}

    def test_1d_tensor_returns_none(self) -> None:
        assert _bool_tensor_to_counts(np.array([True, False], dtype=bool)) is None

    def test_leading_pub_shape_axes_are_summed_over(self) -> None:
        # Shape (2, 2, 3): pub shape [2], 2 shots each, 3 bits. Every shot of every pub-shape
        # position is counted, as BitArray.get_counts() does with no loc.
        tensor = np.array(
            [
                [[True, False, False], [True, False, False]],
                [[False, True, False], [True, False, False]],
            ],
            dtype=bool,
        )
        assert _bool_tensor_to_counts(tensor) == {"001": 3, "010": 1}

    def test_non_bool_dtype_returns_none(self) -> None:
        assert _bool_tensor_to_counts(np.array([[1, 0]], dtype=np.uint8)) is None

    def test_wide_registers_keep_every_bit(self) -> None:
        # 70 bits is wider than a 64-bit integer, so the counting must not pack rows into one.
        row = np.zeros((2, 70), dtype=bool)
        row[0, 69] = True
        assert _bool_tensor_to_counts(row) == {"1" + "0" * 69: 1, "0" * 70: 1}

    def test_counting_is_much_faster_than_a_per_shot_loop(self) -> None:
        # Compared against a per-shot Python loop on the same machine, so a slow CI runner slows
        # both sides. That loop took about 3 s for 2M shots here and held the GIL throughout.
        tensor = np.random.default_rng(0).integers(0, 2, size=(1_000_000, 18)).astype(bool)
        start = time.perf_counter()
        looped: dict[str, int] = {}
        for row in tensor[:500_000]:  # the old per-shot loop, on half of the shots
            bitstring = "".join("1" if bit else "0" for bit in row[::-1])
            looped[bitstring] = looped.get(bitstring, 0) + 1
        half_a_loop = time.perf_counter() - start

        start = time.perf_counter()
        counts = _bool_tensor_to_counts(tensor)
        assert time.perf_counter() - start < half_a_loop
        assert counts is not None
        assert sum(counts.values()) == 1_000_000


class TestSamplerV2ManualUnpack:
    def test_rebuilds_counts_for_bool_tensors_and_falls_back_to_shape_dtype_otherwise(
        self,
    ) -> None:
        bool_tensor = np.array([[True, False], [True, False]], dtype=bool)
        float_tensor = np.array([1.0, 2.0, 3.0])
        item = {"meas": bool_tensor, "evs": float_tensor}

        result = _sampler_v2_manual_unpack([item])

        assert result["type"] == "primitive_result"
        assert result["manually_unpacked"] is True
        pub_data = result["pubs"][0]["data"]
        assert pub_data["meas"] == {"num_shots": 2, "num_bits": 2, "counts": {"01": 2}}
        assert pub_data["evs"] == {"shape": [3], "dtype": "float64"}

    def test_num_shots_and_num_bits_come_from_the_last_two_axes(self) -> None:
        tensor = np.zeros((1, 5, 3), dtype=bool)

        result = _sampler_v2_manual_unpack([{"c": tensor}])

        assert result["pubs"][0]["data"]["c"] == {
            "num_shots": 5,
            "num_bits": 3,
            "counts": {"000": 5},
        }


class TestSerializePrimitiveResult:
    def test_serializes_each_pub_using_to_jsonable(self) -> None:
        pub = SimpleNamespace(
            data=SimpleNamespace(keys=lambda: ["meas"], meas=_FakeBitArray(2, 1, {"0": 1, "1": 1})),
            metadata={"shots": 2},
        )

        # PrimitiveResult iteration; build a real iterable wrapper since SimpleNamespace
        # doesn't support __iter__ assignment on the instance in all Python versions.
        class _Result:
            metadata: ClassVar[dict[str, int]] = {"version": 2}

            def __iter__(self) -> Any:
                return iter([pub])

        serialized = _serialize_primitive_result(_Result())
        assert serialized == {
            "type": "primitive_result",
            "pubs": [
                {
                    "data": {"meas": {"num_shots": 2, "num_bits": 1, "counts": {"0": 1, "1": 1}}},
                    "metadata": {"shots": 2},
                }
            ],
            "metadata": {"version": 2},
        }


class TestSerializeQuantumProgramResult:
    def test_dispatches_to_sampler_v2_manual_unpack_when_context_matches(self) -> None:
        bool_tensor = np.array([[True, False]], dtype=bool)

        class _Result:
            passthrough_data: ClassVar[dict[str, Any]] = {
                "post_processor": {"context": "sampler_v2"}
            }

            def __iter__(self) -> Any:
                return iter([{"meas": bool_tensor}])

        result = _serialize_quantum_program_result(_Result())
        assert result["type"] == "primitive_result"
        assert result["manually_unpacked"] is True

    def test_reports_shape_and_dtype_when_context_does_not_match(self) -> None:
        tensor = np.zeros((3, 4))

        class _Result:
            passthrough_data: ClassVar[dict[str, Any]] = {
                "post_processor": {"context": "something_else"}
            }

            def __iter__(self) -> Any:
                return iter([{"data": tensor}])

        result = _serialize_quantum_program_result(_Result())
        assert result == {
            "type": "quantum_program_result",
            "items": [{"data": {"shape": [3, 4], "dtype": "float64"}}],
        }

    def test_missing_passthrough_data_defaults_to_shape_dtype_path(self) -> None:
        tensor = np.zeros((1,))

        class _Result:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter([{"data": tensor}])

        result = _serialize_quantum_program_result(_Result())
        assert result["type"] == "quantum_program_result"


class TestDecodeJobResults:
    def test_decode_failure_reports_a_reason_instead_of_raising(self) -> None:
        outcome = decode_job_results("not valid json for the decoder {{{")
        assert outcome == DecodeOutcome(ok=False, decoded=None, reason=outcome.reason)
        assert outcome.ok is False
        assert outcome.reason is not None
        assert "decode failed" in outcome.reason

    def test_decode_failure_never_raises(self) -> None:
        # A representative sample of malformed/unrecognized inputs must all degrade to a
        # DecodeOutcome rather than propagating an exception to the caller.
        for bad_input in ("", "null", "{}", '{"unexpected": "shape"}', "[1,2,3]"):
            outcome = decode_job_results(bad_input)
            assert outcome.ok is False
            assert outcome.decoded is None
            assert isinstance(outcome.reason, str)

    def test_reports_reason_when_qiskit_ibm_runtime_is_unavailable(self) -> None:
        # There is no subprocess/"python3 unavailable" failure mode in this port - the only
        # analogous failure is qiskit_ibm_runtime itself not being importable. Force the
        # deferred import inside decode_job_results to fail to exercise that branch.
        import builtins

        real_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in {
                "qiskit_ibm_runtime.decoders.executor.decoder",
                "qiskit_ibm_runtime.decoders.quantum_program.decoder",
            }:
                raise ImportError("no module named qiskit_ibm_runtime")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_fake_import):
            outcome = decode_job_results('{"schema_version": "1"}')

        assert outcome.ok is False
        assert outcome.decoded is None
        assert outcome.reason is not None
        assert "qiskit-ibm-runtime not available" in outcome.reason

    def test_reports_reason_when_qiskit_ibm_runtime_is_unavailable_for_legacy_payload(
        self,
    ) -> None:
        # Same as the branch above, but for the legacy __type__-encoded payload path, which
        # imports qiskit_ibm_runtime.json.RuntimeDecoder instead.
        import builtins

        real_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "qiskit_ibm_runtime.json":
                raise ImportError("no module named qiskit_ibm_runtime")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_fake_import):
            outcome = decode_job_results(_LEGACY_SAMPLER_V2_RAW_JSON)

        assert outcome.ok is False
        assert outcome.decoded is None
        assert outcome.reason is not None
        assert "qiskit-ibm-runtime not available" in outcome.reason

    def test_successful_decode_of_a_non_primitive_result_is_serialized_and_returned(
        self,
    ) -> None:
        # Constructing a real schema-versioned payload for QuantumProgramResultDecoder.decode
        # is impractical for a unit test (see module tests above) - mock decode() itself to
        # exercise decode_job_results' success return path end-to-end. The mocked result
        # isn't a real PrimitiveResult instance, so this covers the
        # _serialize_quantum_program_result branch of the success path.
        class _FakeResult:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter([{"data": np.zeros((2, 2))}])

        with patch(
            "qiskit_ibm_runtime_mcp_server.domains.decode_job_results._executor_result_decoder"
        ) as mock_decoder:
            mock_decoder.return_value.decode.return_value = _FakeResult()
            outcome = decode_job_results('{"schema_version": "1"}')

        assert outcome.ok is True
        assert outcome.decoded is not None
        assert outcome.decoded["type"] == "quantum_program_result"

    def test_executor_decoder_falls_back_to_the_name_before_qiskit_ibm_runtime_0_53(
        self,
    ) -> None:
        import builtins
        import sys
        import types

        real_import = builtins.__import__
        old_module = types.ModuleType("qiskit_ibm_runtime.decoders.quantum_program.decoder")

        class QuantumProgramResultDecoder:
            pass

        old_module.QuantumProgramResultDecoder = QuantumProgramResultDecoder  # type: ignore[attr-defined]

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "qiskit_ibm_runtime.decoders.executor.decoder":
                raise ImportError("not in this qiskit-ibm-runtime")
            if name == "qiskit_ibm_runtime.decoders.quantum_program.decoder":
                return old_module
            return real_import(name, *args, **kwargs)

        with (
            patch.dict(sys.modules, {old_module.__name__: old_module}),
            patch("builtins.__import__", side_effect=_fake_import),
        ):
            decoder = _executor_result_decoder()

        assert decoder is QuantumProgramResultDecoder

    def test_decodes_a_real_pre_schema_versioned_sampler_v2_payload(self) -> None:
        outcome = decode_job_results(_LEGACY_SAMPLER_V2_RAW_JSON)

        assert outcome.ok is True
        assert outcome.reason is None
        assert outcome.decoded is not None
        assert outcome.decoded["type"] == "primitive_result"
        counts = outcome.decoded["pubs"][0]["data"]["c"]["counts"]
        assert sum(counts.values()) == 1024
        assert outcome.decoded["pubs"][0]["data"]["c"]["num_bits"] == 5
        assert outcome.decoded["pubs"][0]["data"]["c"]["num_shots"] == 1024

    def test_decodes_a_real_executor_v2_0_payload_with_no_semantic_role(self) -> None:
        outcome = decode_job_results(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)

        assert outcome.ok is True
        assert outcome.decoded["manually_unpacked"] is True
        # The counts qiskit's BitArray.from_bool_array(tensor[0], order="little").get_counts()
        # gives for this payload.
        assert outcome.decoded["pubs"][0]["data"]["c"] == {
            "num_shots": 1024,
            "num_bits": 4,
            "counts": {"0011": 537, "0010": 447, "0001": 25, "0000": 15},
        }


class TestIsLegacyRuntimeDecoderPayload:
    def test_true_for_a_real_pre_schema_versioned_payload(self) -> None:
        assert _is_legacy_runtime_decoder_payload(_LEGACY_SAMPLER_V2_RAW_JSON) is True

    def test_false_when_schema_version_is_present(self) -> None:
        assert _is_legacy_runtime_decoder_payload('{"schema_version": "v2.0"}') is False

    def test_false_when_no_type_key_present(self) -> None:
        assert _is_legacy_runtime_decoder_payload('{"foo": "bar"}') is False

    def test_false_for_both_keys_present(self) -> None:
        # Not a real observed shape, but confirms schema_version takes precedence if both
        # happened to be present, rather than guessing.
        assert (
            _is_legacy_runtime_decoder_payload('{"__type__": "x", "schema_version": "v2.0"}')
            is False
        )

    def test_false_for_unparseable_json(self) -> None:
        assert _is_legacy_runtime_decoder_payload("not valid json {{{") is False

    def test_false_for_a_non_dict_top_level_value(self) -> None:
        assert _is_legacy_runtime_decoder_payload("[1, 2, 3]") is False


_PLAIN_FIXTURES = Path(__file__).parent / "fixtures"


class TestPlainJsonV2Results:
    def test_sampler_counts_match_the_hex_samples(self) -> None:
        raw = (_PLAIN_FIXTURES / "sampler_v2_plain_json_raw_result.json").read_text()
        samples = json.loads(raw)["results"][0]["data"]["c"]["samples"]
        expected: dict[str, int] = {}
        for sample in samples:
            bitstring = format(int(sample, 16), "02b")
            expected[bitstring] = expected.get(bitstring, 0) + 1

        outcome = decode_job_results(raw)

        assert outcome.ok is True
        assert outcome.decoded["type"] == "primitive_result"
        register = outcome.decoded["pubs"][0]["data"]["c"]
        assert register["num_shots"] == 4096
        assert register["num_bits"] == 2
        assert register["counts"] == expected
        assert sum(expected.values()) == 4096

    def test_estimator_values_and_stds(self) -> None:
        raw = (_PLAIN_FIXTURES / "estimator_v2_plain_json_raw_result.json").read_text()

        outcome = decode_job_results(raw)

        assert outcome.ok is True
        data = outcome.decoded["pubs"][0]["data"]
        assert data["evs"] == 0.0078125
        assert data["stds"] == 0.011409493599167892
        assert data["ensemble_standard_error"] == 0.015624523155565617

    def test_nested_list_evs(self) -> None:
        raw = json.dumps(
            {
                "results": [
                    {
                        "data": {
                            "evs": [[0.5, 0.25], [0.0, -1.0]],
                            "stds": [[0.1, 0.1], [0.2, 0.2]],
                        },
                        "metadata": {},
                    }
                ],
                "metadata": {"version": 2},
            }
        )

        outcome = decode_job_results(raw)

        assert outcome.ok is True
        data = outcome.decoded["pubs"][0]["data"]
        assert data["evs"] == [[0.5, 0.25], [0.0, -1.0]]
        assert data["stds"] == [[0.1, 0.1], [0.2, 0.2]]

    def test_unknown_data_shape_is_reported(self) -> None:
        raw = json.dumps(
            {
                "results": [{"data": {"weird": {"foo": 1}}, "metadata": {}}],
                "metadata": {"version": 2},
            }
        )

        outcome = decode_job_results(raw)

        assert outcome.ok is False
        assert outcome.reason is not None
        assert "weird" in outcome.reason


class TestPlainJsonV2Errors:
    @staticmethod
    def _raw(results: list[Any]) -> str:
        return json.dumps({"results": results, "metadata": {"version": 2}})

    def _reason(self, results: list[Any]) -> str:
        outcome = decode_job_results(self._raw(results))
        assert outcome.ok is False
        assert outcome.reason is not None
        return outcome.reason

    def test_nested_samples(self) -> None:
        data = {"c": {"samples": [["0x1"]], "num_bits": 2}}
        assert "nested samples are not supported" in self._reason([{"data": data}])

    def test_sample_wider_than_num_bits(self) -> None:
        data = {"c": {"samples": ["0x7"], "num_bits": 2}}
        assert "more bits than num_bits=2" in self._reason([{"data": data}])

    def test_evs_and_stds_shapes_must_match(self) -> None:
        data = {"evs": [1.0, 2.0], "stds": [0.1]}
        assert "does not match stds shape" in self._reason([{"data": data}])

    def test_bool_values(self) -> None:
        assert "boolean" in self._reason([{"data": {"evs": [True, False], "stds": [0.1, 0.1]}}])
        assert "boolean" in self._reason([{"data": {"evs": True}}])

    def test_results_entry_must_be_an_object(self) -> None:
        assert "not an object" in self._reason(["oops"])


def _executor_payload(shape: list[int], *, timing_chars: int = 0) -> str:
    """A schema v0.2 executor payload with one packed bool tensor of ``shape``."""
    count = int(np.prod(shape))
    packed = np.random.default_rng(0).integers(0, 256, size=(count + 7) // 8, dtype=np.uint8)
    metadata: dict[str, Any] = {}
    if timing_chars:
        metadata["scheduler_timing"] = {"timing": "x" * timing_chars, "circuit_duration": 1}
    return json.dumps(
        {
            "schema_version": "v0.2",
            "data": [
                {
                    "results": {
                        "meas": {
                            "data": base64.b64encode(packed.tobytes()).decode(),
                            "shape": shape,
                            "dtype": "bool",
                        }
                    },
                    "metadata": metadata,
                }
            ],
            "metadata": {"chunk_timing": []},
            "passthrough_data": None,
        }
    )


class TestDecodedIsPlainJson:
    def test_execution_spans_in_the_metadata_become_text(self) -> None:
        outcome = decode_job_results(_SAMPLER_V2_EXECUTION_SPANS_RAW_JSON)
        assert outcome.ok is True
        assert json.loads(json.dumps(outcome.decoded)) == outcome.decoded
        spans = outcome.decoded["metadata"]["execution"]["execution_spans"]
        assert isinstance(spans, str)
        assert "2025-11-25" in spans
        counts = outcome.decoded["pubs"][0]["data"]["cr"]["counts"]
        assert sum(counts.values()) == 4096


class TestDecodeInputLimits:
    def test_payload_over_the_character_limit_is_not_decoded(self) -> None:
        raw = _executor_payload([4000, 18])
        with patch.object(decode_module, "_MAX_RESULTS_CHARS", len(raw) - 1):
            outcome = decode_job_results(raw)
        assert outcome.ok is False
        assert outcome.reason is not None
        assert "over the limit" in outcome.reason

    def test_declared_tensors_over_the_memory_limit_are_not_decoded(self) -> None:
        # The packed data is tiny, but the declared shape would unpack to 4 GB of bools.
        raw = json.dumps(
            {
                "schema_version": "v0.2",
                "data": [
                    {"results": {"meas": {"data": "AA==", "shape": [2**32], "dtype": "bool"}}}
                ],
                "metadata": {},
                "passthrough_data": None,
            }
        )
        outcome = decode_job_results(raw)
        assert outcome.ok is False
        assert outcome.reason is not None
        assert "arrays would need" in outcome.reason

    def test_a_legacy_compressed_value_that_inflates_past_the_limit_is_not_decoded(self) -> None:
        # RuntimeDecoder inflates "__value__" with no limit, so a small zlib bomb must be refused
        # before it runs.
        bomb = base64.b64encode(zlib.compress(b"\0" * 5_000)).decode()
        raw = json.dumps({"results": [{"__type__": "ndarray", "__value__": bomb}]})
        with patch.object(decode_module, "_MAX_TENSOR_BYTES", 4_000):
            outcome = decode_job_results(raw)
        assert outcome.ok is False
        assert outcome.reason is not None
        assert "arrays would need" in outcome.reason

    def test_a_legacy_compressed_value_under_the_limit_is_measured_not_refused(self) -> None:
        small = base64.b64encode(zlib.compress(b"\0" * 1_000)).decode()
        raw = json.dumps({"results": [{"__type__": "ndarray", "__value__": small}]})
        with patch.object(decode_module, "_MAX_TENSOR_BYTES", 4_000):
            assert decode_module._input_limit_error(raw) is None

    def test_a_legacy_value_that_is_not_zlib_counts_as_nothing(self) -> None:
        assert decode_module._inflated_bytes("bm90IHpsaWI=", 10) == 0
        assert decode_module._inflated_bytes("not base64!", 10) == 0

    def test_a_payload_at_the_reported_scale_decodes(self) -> None:
        outcome = decode_job_results(_executor_payload([1, 4000, 18]))
        assert outcome.ok is True
        assert outcome.decoded["items"][0]["meas"]["shape"] == [1, 4000, 18]


def _counts_entry(distinct: int) -> dict[str, Any]:
    counts = {format(i, "020b"): distinct - i for i in range(distinct)}
    return {"num_shots": sum(counts.values()), "num_bits": 20, "counts": counts}


def _sampler_outcome(*registers: dict[str, Any], pubs: int = 1) -> DecodeOutcome:
    data = {f"c{index}": entry for index, entry in enumerate(registers)}
    return DecodeOutcome(
        ok=True,
        decoded={
            "type": "primitive_result",
            "pubs": [{"data": json.loads(json.dumps(data)), "metadata": {}} for _ in range(pubs)],
            "metadata": {},
        },
    )


class TestBoundResultsAnswer:
    def test_small_answer_is_returned_whole_under_one_raw_key(self) -> None:
        outcome = _sampler_outcome(_counts_entry(4))
        answer = bound_results_answer({"schema_version": "v0.2"}, outcome)
        assert answer == {
            "raw": {"schema_version": "v0.2"},
            "decoded": outcome.decoded,
            "decode_error": None,
            "truncated": False,
            "truncation_notes": [],
            "raw_omitted": [],
        }

    def test_raw_fields_named_like_answer_keys_do_not_collide(self) -> None:
        raw = {"decoded": "raw value", "truncated": "raw value", "raw_omitted": "raw value"}
        answer = bound_results_answer(raw, _sampler_outcome())
        assert answer["raw"] == raw
        assert answer["truncated"] is False
        assert answer["raw_omitted"] == []

    def test_counts_are_cut_to_the_top_n_with_totals_and_a_note(self) -> None:
        outcome = _sampler_outcome(_counts_entry(500))
        answer = bound_results_answer({}, outcome, top_counts=10)
        entry = answer["decoded"]["pubs"][0]["data"]["c0"]
        assert list(entry["counts"].values()) == list(range(500, 490, -1))
        assert entry["num_distinct"] == 500
        assert entry["other_shots"] == sum(range(1, 491))
        assert entry["counts_truncated"] is True
        assert entry["num_shots"] == sum(range(1, 501))
        assert answer["truncated"] is True
        assert any("top 10" in note for note in answer["truncation_notes"])

    def test_counts_ties_break_by_bitstring_so_the_cut_is_stable(self) -> None:
        outcome = _sampler_outcome({"num_shots": 3, "num_bits": 1, "counts": {"1": 1, "0": 1}})
        answer = bound_results_answer({}, outcome, top_counts=1)
        assert answer["decoded"]["pubs"][0]["data"]["c0"]["counts"] == {"0": 1}

    def test_raw_fields_over_the_budget_are_left_out_and_named(self) -> None:
        raw = {"schema_version": "v0.2", "data": ["A" * 5000], "metadata": {"x": 1}}
        answer = bound_results_answer(raw, _sampler_outcome(_counts_entry(2)), max_chars=3000)
        assert answer["raw"] == {"schema_version": "v0.2", "metadata": {"x": 1}}
        assert answer["raw_omitted"] == ["data"]
        assert answer["truncated"] is True
        assert any("data" in note for note in answer["truncation_notes"])
        assert len(json.dumps(answer)) <= 3000

    def test_a_json_string_raw_over_the_budget_keeps_its_small_fields(self) -> None:
        text = json.dumps({"schema_version": "v0.2", "data": ["A" * 5000], "metadata": {"x": 1}})
        answer = bound_results_answer(text, _sampler_outcome(), max_chars=3000)
        assert answer["raw"] == {"schema_version": "v0.2", "metadata": {"x": 1}}
        assert answer["raw_omitted"] == ["data"]
        assert len(json.dumps(answer)) <= 3000

    def test_a_json_string_raw_under_the_budget_is_returned_as_an_object(self) -> None:
        text = json.dumps({"schema_version": "v0.2", "metadata": {"x": 1}})
        answer = bound_results_answer(text, _sampler_outcome())
        assert answer["raw"] == {"schema_version": "v0.2", "metadata": {"x": 1}}
        assert answer["truncated"] is False

    def test_a_json_string_that_is_not_an_object_stays_text(self) -> None:
        answer = bound_results_answer("[1, 2]", _sampler_outcome())
        assert answer["raw"] == "[1, 2]"

    def test_a_non_json_string_raw_over_the_budget_is_left_out(self) -> None:
        answer = bound_results_answer("x" * 5000, _sampler_outcome(), max_chars=3000)
        assert answer["raw"] is None
        assert answer["raw_omitted"] == ["raw"]
        assert answer["truncated"] is True

    def test_a_json_string_that_is_not_an_object_is_left_out_whole(self) -> None:
        answer = bound_results_answer(json.dumps(["A" * 5000]), _sampler_outcome(), max_chars=3000)
        assert answer["raw"] is None
        assert answer["raw_omitted"] == ["raw"]

    def test_a_bare_string_raw_under_the_budget_is_kept(self) -> None:
        answer = bound_results_answer("short", _sampler_outcome())
        assert answer["raw"] == "short"
        assert answer["truncated"] is False

    def test_later_pubs_lose_their_counts_once_the_decoded_budget_is_spent(self) -> None:
        outcome = _sampler_outcome(_counts_entry(100), pubs=40)
        answer = bound_results_answer({}, outcome, max_chars=20_000, top_counts=100)
        pubs = answer["decoded"]["pubs"]
        assert len(pubs) == 40
        assert pubs[0]["data"]["c0"]["counts"]
        last = pubs[-1]["data"]["c0"]
        assert last["counts"] is None
        assert last["num_shots"] == sum(range(1, 101))
        assert last["counts_omitted"] is True
        assert len(json.dumps(answer)) <= 20_000

    def test_large_non_count_fields_are_replaced_by_a_marker(self) -> None:
        outcome = DecodeOutcome(
            ok=True,
            decoded={
                "type": "primitive_result",
                "pubs": [{"data": {"evs": [0.5] * 5000}, "metadata": {"t": "y" * 5000}}],
                "metadata": {},
            },
        )
        answer = bound_results_answer({}, outcome, max_chars=3000)
        pub = answer["decoded"]["pubs"][0]
        assert pub["data"]["evs"] == {"omitted": True, "chars": len(json.dumps([0.5] * 5000))}
        assert pub["metadata"]["t"]["omitted"] is True
        assert len(json.dumps(answer)) <= 3000

    def test_a_failed_decode_keeps_its_reason(self) -> None:
        answer = bound_results_answer({"a": 1}, DecodeOutcome(ok=False, reason="bad"))
        assert answer["raw"] == {"a": 1}
        assert answer["decoded"] is None
        assert answer["decode_error"] == "bad"
        assert answer["truncated"] is False

    def test_a_payload_at_the_reported_scale_fits_the_default_budget(self) -> None:
        raw_json = _executor_payload([1, 4000, 18], timing_chars=2_000_000)
        for raw in (raw_json, json.loads(raw_json)):
            answer = bound_results_answer(raw, decode_job_results(raw_json))
            assert len(json.dumps(answer)) <= decode_module.MAX_ANSWER_CHARS
            assert answer["decoded"]["items"][0]["meas"]["shape"] == [1, 4000, 18]
            assert answer["raw"]["schema_version"] == "v0.2"
            assert "data" in answer["raw_omitted"]

    def test_full_counts_are_kept_when_bounding_is_off(self) -> None:
        outcome = _sampler_outcome(_counts_entry(500))
        answer = bound_results_answer({}, outcome, top_counts=None, max_chars=None)
        assert len(answer["decoded"]["pubs"][0]["data"]["c0"]["counts"]) == 500
        assert answer["truncated"] is False


def _executor_without_sampler_context() -> str:
    """The Composer executor v2.0 fixture, as an Executor job: no sampler_v2 passthrough data."""
    payload = json.loads(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)
    payload["passthrough_data"] = None
    return json.dumps(payload)


class TestExecutorClassifiedCounts:
    def test_an_executor_job_gets_counts_for_its_classified_register(self) -> None:
        outcome = decode_job_results(_executor_without_sampler_context())

        assert outcome.ok is True
        assert outcome.decoded["type"] == "quantum_program_result"
        entry = outcome.decoded["items"][0]["c"]
        assert entry["shape"] == [1, 1024, 4]
        assert entry["dtype"] == "bool"
        assert entry["num_shots"] == 1024
        assert entry["num_bits"] == 4
        # The same counts the sampler_v2 unpack of this payload gives.
        assert entry["counts"] == {"0011": 537, "0010": 447, "0001": 25, "0000": 15}

    def test_bitstrings_match_what_a_sampler_bitarray_reports(self) -> None:
        from qiskit.primitives.containers import BitArray

        bits = np.random.default_rng(1).integers(0, 2, size=(2, 50, 5)).astype(bool)

        class _Result:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter([{"meas": bits}])

        entry = _serialize_quantum_program_result(_Result())["items"][0]["meas"]

        expected = BitArray.from_bool_array(bits, order="little").get_counts()
        assert entry["counts"] == expected
        assert entry["num_shots"] == 50

    def test_kerneled_flips_and_1d_arrays_get_shape_and_dtype_only(self) -> None:
        class _Result:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter(
                    [
                        {
                            "meas_iq": np.zeros((4, 2), dtype=complex),
                            "flat": np.zeros(4, dtype=bool),
                            "measurement_flips.other": np.zeros((3, 1, 2), dtype=bool),
                        }
                    ]
                )

        item = _serialize_quantum_program_result(_Result())["items"][0]

        assert item == {
            "meas_iq": {"shape": [4, 2], "dtype": "complex128"},
            "flat": {"shape": [4], "dtype": "bool"},
            "measurement_flips.other": {"shape": [3, 1, 2], "dtype": "bool"},
        }

    def test_measurement_twirling_flips_are_undone_before_counting(self) -> None:
        # 2 randomizations of 3 shots. The raw bits are all 0; randomization 1 flipped bit 0.
        meas = np.zeros((2, 3, 2), dtype=bool)
        flips = np.array([[[False, False]], [[True, False]]])

        class _Result:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter([{"meas": meas, "measurement_flips.meas": flips}])

        item = _serialize_quantum_program_result(_Result())["items"][0]

        assert item["meas"]["counts"] == {"00": 3, "01": 3}
        assert item["meas"]["twirling_undone"] is True
        assert "counts" not in item["measurement_flips.meas"]

    def test_flips_that_do_not_broadcast_leave_the_register_uncounted(self) -> None:
        class _Result:
            passthrough_data = None

            def __iter__(self) -> Any:
                return iter(
                    [
                        {
                            "meas": np.zeros((2, 3, 2), dtype=bool),
                            "measurement_flips.meas": np.zeros((5, 1, 2), dtype=bool),
                        }
                    ]
                )

        item = _serialize_quantum_program_result(_Result())["items"][0]

        assert item["meas"] == {"shape": [2, 3, 2], "dtype": "bool"}

    def test_sampler_v2_unpack_undoes_twirling_and_drops_the_flips(self) -> None:
        meas = np.zeros((2, 3, 1), dtype=bool)
        flips = np.array([[[True]], [[False]]])

        class _Result:
            passthrough_data: ClassVar[dict[str, Any]] = {
                "post_processor": {"context": "sampler_v2"}
            }

            def __iter__(self) -> Any:
                return iter([{"c": meas, "measurement_flips.c": flips}])

        data = _serialize_quantum_program_result(_Result())["pubs"][0]["data"]

        assert set(data) == {"c"}
        assert data["c"]["counts"] == {"1": 3, "0": 3}

    def test_executor_counts_are_cut_to_the_top_n_like_sampler_counts(self) -> None:
        counts = {format(i, "08b"): 300 - i for i in range(300)}
        outcome = DecodeOutcome(
            ok=True,
            decoded={
                "type": "quantum_program_result",
                "items": [{"meas": {"shape": [1, 10, 8], "dtype": "bool", "counts": counts}}],
            },
        )

        answer = bound_results_answer({}, outcome)

        entry = answer["decoded"]["items"][0]["meas"]
        assert len(entry["counts"]) == decode_module.MAX_COUNTS_PER_REGISTER
        assert entry["num_distinct"] == 300
        assert entry["counts_truncated"] is True
        assert entry["other_shots"] == sum(range(1, 201))


class TestRawArraysLeftOutWhenDecoded:
    def test_executor_tensor_data_is_left_out_and_named(self) -> None:
        raw = json.loads(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)
        answer = bound_results_answer(
            raw, decode_job_results(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)
        )

        tensor = answer["raw"]["data"][0]["results"]["c"]
        assert tensor["data"] == {
            "omitted": True,
            "chars": len(json.dumps(raw["data"][0]["results"]["c"]["data"])),
        }
        assert tensor["shape"] == [1, 1024, 4]
        assert answer["raw"]["passthrough_data"] == raw["passthrough_data"]
        assert answer["raw_omitted"] == ["data[0].results.c.data"]
        assert answer["truncated"] is False  # stripping arrays is not a cut
        assert any("include_raw=true" in note for note in answer["truncation_notes"])
        # The caller's payload is not changed.
        assert isinstance(raw["data"][0]["results"]["c"]["data"], str)

    def test_legacy_ndarray_values_are_left_out(self) -> None:
        answer = bound_results_answer(
            _LEGACY_SAMPLER_V2_RAW_JSON, decode_job_results(_LEGACY_SAMPLER_V2_RAW_JSON)
        )

        assert answer["raw_omitted"] == [
            "__value__.pub_results[0].__value__.data.__value__.fields.c.__value__.array.__value__"
        ]
        bit_array = answer["raw"]["__value__"]["pub_results"][0]["__value__"]["data"]["__value__"]
        assert bit_array["fields"]["c"]["__value__"]["num_bits"] == 5
        assert answer["decoded"]["pubs"][0]["data"]["c"]["counts"]

    def test_plain_json_samples_are_left_out(self) -> None:
        text = (_PLAIN_FIXTURES / "sampler_v2_plain_json_raw_result.json").read_text()
        answer = bound_results_answer(text, decode_job_results(text))

        register = answer["raw"]["results"][0]["data"]["c"]
        assert register["samples"]["omitted"] is True
        assert register["num_bits"] == 2
        assert answer["raw_omitted"] == ["results[0].data.c.samples"]

    def test_include_raw_keeps_the_arrays(self) -> None:
        raw = json.loads(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)
        outcome = decode_job_results(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)

        answer = bound_results_answer(raw, outcome, include_raw=True)

        assert answer["raw"] == raw
        assert answer["raw_omitted"] == []
        assert answer["truncated"] is False

    def test_a_failed_decode_keeps_the_arrays(self) -> None:
        raw = json.loads(_EXECUTOR_V2_0_NO_SEMANTIC_ROLE_RAW_JSON)

        answer = bound_results_answer(raw, DecodeOutcome(ok=False, reason="bad"))

        assert answer["raw"] == raw
        assert answer["raw_omitted"] == []

    def test_many_pubs_list_at_most_50_paths_and_count_them_all(self) -> None:
        tensor = {"data": "QUFB" * 100, "shape": [8, 2], "dtype": "bool"}
        raw = {"data": [{"results": {"c": dict(tensor)}} for _ in range(60)]}
        outcome = DecodeOutcome(ok=True, decoded={"type": "quantum_program_result", "items": []})

        answer = bound_results_answer(raw, outcome)

        assert len(answer["raw_omitted"]) == 50
        assert any(note.startswith("60 data array(s)") for note in answer["truncation_notes"])
        assert len(json.dumps(answer)) < len(json.dumps(raw))
