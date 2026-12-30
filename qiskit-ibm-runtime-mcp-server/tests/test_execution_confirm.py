"""Tests for confirmation tokens, the confirmation mode, and the elicitation form."""

from __future__ import annotations

from types import SimpleNamespace

from mcp import types as mcp_types

from qiskit_ibm_runtime_mcp_server.domains.execution_confirm import (
    RUN_CHOICE,
    SKIP_CHOICE,
    ConfirmationTokens,
    answer_from,
    confirm_mode,
    input_required,
    read_state,
    summary_message,
)


SUMMARY = {
    "backend": "ibm_kingston",
    "instance_crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:inst::",
    "circuits": 2,
    "active_qubits": [2, 3],
    "shots": 4096,
    "twirl_gates": True,
    "twirl_measures": False,
    "randomizations": 32,
    "configurations": 64,
    "total_shots": 262144,
    "max_execution_time": 300,
}


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class TestTokens:
    def test_issued_token_checks_for_its_fingerprint(self) -> None:
        tokens = ConfirmationTokens(key=b"k" * 32)
        assert tokens.check(tokens.issue("abc"), "abc")

    def test_other_fingerprint_is_refused(self) -> None:
        tokens = ConfirmationTokens(key=b"k" * 32)
        assert not tokens.check(tokens.issue("abc"), "abd")

    def test_expired_token_is_refused(self) -> None:
        clock = _Clock()
        tokens = ConfirmationTokens(key=b"k" * 32, clock=clock)
        token = tokens.issue("abc")
        clock.now += 601
        assert not tokens.check(token, "abc")

    def test_token_from_another_process_key_is_refused(self) -> None:
        token = ConfirmationTokens(key=b"a" * 32).issue("abc")
        assert not ConfirmationTokens(key=b"b" * 32).check(token, "abc")

    def test_malformed_token_is_refused(self) -> None:
        tokens = ConfirmationTokens(key=b"k" * 32)
        assert not tokens.check("nonsense", "abc")
        assert not tokens.check("x.y", "abc")

    def test_non_ascii_token_is_refused(self) -> None:
        clock = _Clock()
        tokens = ConfirmationTokens(key=b"k" * 32, clock=clock)
        assert not tokens.check(f"{int(clock.now) + 100}.\u00e9", "abc")


def _ctx(*, protocol: str, elicitation: bool) -> SimpleNamespace:
    session = SimpleNamespace(check_client_capability=lambda capability: elicitation)
    return SimpleNamespace(
        request_context=SimpleNamespace(protocol_version=protocol), session=session
    )


class TestConfirmMode:
    def test_modern_protocol_with_elicitation_uses_input_required(self) -> None:
        assert confirm_mode(_ctx(protocol="2026-07-28", elicitation=True)) == "input_required"

    def test_older_protocol_with_elicitation_elicits_inline(self) -> None:
        assert confirm_mode(_ctx(protocol="2025-06-18", elicitation=True)) == "inline"

    def test_without_elicitation_falls_back_to_tokens(self) -> None:
        assert confirm_mode(_ctx(protocol="2025-06-18", elicitation=False)) == "none"
        assert confirm_mode(_ctx(protocol="2026-07-28", elicitation=False)) == "none"

    def test_capability_check_error_means_none(self) -> None:
        def boom(capability: object) -> bool:
            raise RuntimeError("no session")

        ctx = SimpleNamespace(
            request_context=None, session=SimpleNamespace(check_client_capability=boom)
        )
        assert confirm_mode(ctx) == "none"


class TestSummaryMessage:
    def test_with_estimate(self) -> None:
        text = summary_message(SUMMARY, {"available": True, "usage_ru": 0.8, "remaining_ru": 412.0})
        assert "ibm_kingston" in text
        assert "4,096 shots" in text
        assert "32 randomizations" in text
        assert "0.8 RU" in text and "412 RU" in text

    def test_twirling_off_and_no_estimate(self) -> None:
        text = summary_message({**SUMMARY, "twirl_gates": False, "randomizations": 0}, None)
        assert "Twirling: off" in text
        assert "No estimate" in text
        assert "using 2, 3 qubits (per circuit)" in text

    def test_without_estimate_says_why(self) -> None:
        text = summary_message(
            SUMMARY,
            {"available": False, "reason": "plan_has_no_dry_run", "message": "No mock device."},
        )
        assert "No estimate" in text and "No mock device." in text


class TestInputRequired:
    def test_form_carries_state_and_choices(self) -> None:
        result = input_required("Run?", {"fingerprint": "abc", "estimate": None})
        assert isinstance(result, mcp_types.InputRequiredResult)
        request = result.input_requests["confirm"]
        assert request.params.message == "Run?"
        schema = request.params.requested_schema
        assert schema["properties"]["choice"]["enum"] == [RUN_CHOICE, SKIP_CHOICE]
        assert read_state(result.request_state) == {"fingerprint": "abc", "estimate": None}

    def test_read_state_rejects_garbage(self) -> None:
        assert read_state(None) is None
        assert read_state("not json") is None
        assert read_state("[1, 2]") is None

    def test_answers(self) -> None:
        accept = mcp_types.ElicitResult(action="accept", content={"choice": RUN_CHOICE})
        skip = mcp_types.ElicitResult(action="accept", content={"choice": SKIP_CHOICE})
        decline = mcp_types.ElicitResult(action="decline")
        assert answer_from({"confirm": accept}) == "accept"
        assert answer_from({"confirm": skip}) == "decline"
        assert answer_from({"confirm": decline}) == "decline"
        odd = mcp_types.ElicitResult.model_construct(action="accept", content="Run it")
        assert answer_from({"confirm": odd}) == "decline"
        assert answer_from(None) is None
        assert answer_from({}) is None
