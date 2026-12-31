"""
Linear-time and bounded-scan performance tests for DI-14 (DI-WP-02 amend).
Uses benign synthetic payloads only.
"""

import statistics
import subprocess
import sys
import time

import pytest

from agentic_test.core.models import ExecutionEvidence, FailureCategory
from agentic_test.diagnosis.rules import (
    DeterministicRuleClassifier,
    _HEAD_SCAN_CHARS,
    _MAX_LINE_CHARS,
    _MAX_SCAN_CHARS,
    _TAIL_SCAN_CHARS,
)


def _make_evidence(stdout: str = "", stderr: str = "", traceback: str = "") -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id="ev-perf",
        run_id="run-perf",
        candidate_id="cand-1",
        exit_code=1,
        stdout=stdout,
        stderr=stderr,
        traceback=traceback,
        duration_sec=0.1,
    )


def _median_ms(clf: DeterministicRuleClassifier, ev: ExecutionEvidence, runs: int = 5) -> float:
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        clf.classify(ev)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def test_di14_scan_bounds_constants_documented() -> None:
    assert _HEAD_SCAN_CHARS == 256 * 1024
    assert _TAIL_SCAN_CHARS == 768 * 1024
    assert _MAX_SCAN_CHARS == _HEAD_SCAN_CHARS + _TAIL_SCAN_CHARS
    assert _MAX_LINE_CHARS == 4096


def test_di14_exception_near_head_of_large_output_still_classified() -> None:
    clf = DeterministicRuleClassifier()
    head = "src/app.py:1: in <module>\nE   ModuleNotFoundError: No module named 'x'\n"
    filler = "tests/test_ok.py:1: in test_ok\n    pass\n" * 40_000
    assert len(head) + len(filler) > _MAX_SCAN_CHARS
    res = clf.classify(_make_evidence(stdout=head + filler))
    assert res is not None
    assert res.category == FailureCategory.CONFIGURATION_ERROR


def test_di14_exception_near_tail_of_large_output_still_classified() -> None:
    clf = DeterministicRuleClassifier()
    filler = "tests/test_ok.py:1: in test_ok\n    pass\n" * 40_000
    tail = "src/app.py:1: in <module>\nE   ModuleNotFoundError: No module named 'y'\n"
    assert len(filler) + len(tail) > _MAX_SCAN_CHARS
    res = clf.classify(_make_evidence(stdout=filler + tail))
    assert res is not None
    assert res.category == FailureCategory.CONFIGURATION_ERROR


def test_di14_long_benign_first_line_does_not_hide_second_line() -> None:
    clf = DeterministicRuleClassifier()
    huge_line = ("a.b.c." * (1_048_576 // 6)) + "\n"
    second = "src/app.py:1: in <module>\nE   ModuleNotFoundError: No module named 'z'\n"
    res = clf.classify(_make_evidence(stdout=huge_line + second))
    assert res is not None
    assert res.category == FailureCategory.CONFIGURATION_ERROR


def test_di14_bound_lines_caps_total_and_line_length() -> None:
    huge = "x" * (_MAX_SCAN_CHARS + 50_000)
    lines = DeterministicRuleClassifier._bound_lines(huge)
    assert all(len(line) <= _MAX_LINE_CHARS for line in lines)
    assert len(lines) == 2

    single_long = "y" * (_MAX_LINE_CHARS + 500)
    capped = DeterministicRuleClassifier._bound_lines(single_long)
    assert len(capped) == 1
    assert len(capped[0]) == _MAX_LINE_CHARS


def test_di14_parser_itself_is_linear_without_line_cap() -> None:
    """
    Proves _extract_raised_exception_name avoids quadratic backtracking even uncapped.
    Uses a 19.2 KB dotted word line inside a subprocess with a 10.0s hard timeout so a
    quadratic regression fails fast by assertion (<250 ms target) rather than hanging.
    """
    snippet = (
        "import time; "
        "from agentic_test.diagnosis.rules import DeterministicRuleClassifier; "
        "payload = 'a.b.c.' * 3200; "
        "t0 = time.perf_counter(); "
        "res = DeterministicRuleClassifier._extract_raised_exception_name(payload); "
        "ms = (time.perf_counter() - t0) * 1000.0; "
        "assert res == (None, None), f'unexpected {res}'; "
        "print(f'{ms:.2f}')"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("Uncapped parser exceeded 10.0s hard timeout on 19.2 KB dotted line.")
    assert res.returncode == 0, f"Parser subprocess failed: {res.stderr}"
    elapsed_ms = float(res.stdout.strip())
    assert elapsed_ms < 250.0, f"Parser too slow on 19.2 KB dotted line: {elapsed_ms:.2f} ms"


def test_di14_performance_gates_and_linear_scaling() -> None:
    clf = DeterministicRuleClassifier()
    line = "tests/test_sample.py:10: in test_ok\n    assert 1 == 1\n"

    single_1mb = _make_evidence(stdout="a.b.c." * (1_048_576 // 6))
    multi_1mb = _make_evidence(stdout=line * (1_048_576 // len(line)))
    multi_5mb = _make_evidence(stdout=line * (5 * 1_048_576 // len(line)))
    e_100k = _make_evidence(stdout="E   some benign diagnostic text\n" * 100_000)

    # Generous CI margins (targets: <250ms 1MB, <1000ms 5MB/100k)
    assert _median_ms(clf, single_1mb) < 500.0
    assert _median_ms(clf, multi_1mb) < 500.0
    assert _median_ms(clf, multi_5mb) < 2000.0
    assert _median_ms(clf, e_100k) < 2000.0

    # Doubling-input scaling check inside the scanned window (n=200 KiB, 2n=400 KiB)
    n_text = line * (200_000 // len(line))
    t_n = _median_ms(clf, _make_evidence(stdout=n_text))
    t_2n = _median_ms(clf, _make_evidence(stdout=n_text * 2))
    assert t_2n <= max(t_n * 2.5, t_n + 20.0)


def test_di14_end_to_end_classify_1mb_dotted_timeout_guard() -> None:
    """
    End-to-end bounded-cost guard for DeterministicRuleClassifier.classify() on a 1 MB
    single-line dotted input (line-capped by _bound_lines before parsing). Does not claim
    to test uncapped parser complexity — see test_di14_parser_itself_is_linear_without_line_cap.
    """
    snippet = (
        "from agentic_test.core.models import ExecutionEvidence; "
        "from agentic_test.diagnosis.rules import DeterministicRuleClassifier; "
        "c = DeterministicRuleClassifier(); "
        "ev = ExecutionEvidence(evidence_id='e', run_id='r', candidate_id='c1', "
        "exit_code=1, stdout='a.b.c.' * (1_048_576 // 6), stderr='', traceback='', duration_sec=0.1); "
        "assert c.classify(ev) is None"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "Engine-1 classify() exceeded 5.0s hard bound on 1 MB single-line dotted input "
            "(likely catastrophic regex backtracking)."
        )
    assert res.returncode == 0, f"Subprocess failed: {res.stderr}"


def test_cl01_mask_secrets_1mb_benign_fast_prefilter() -> None:
    """CL-01 (row 22a): benign 1 MiB input must finish well under 100 ms via trigger prefilter."""
    from agentic_test.core.redaction import mask_secrets

    single_1mb = "def foo(x): return x + 1; " * (1_048_576 // 26)
    multi_1mb = "tests/test_sample.py:10: in test_ok\n    assert 1 == 1\n" * (1_048_576 // 54)

    timings_single = []
    timings_multi = []
    for _ in range(3):
        t0 = time.perf_counter()
        out1 = mask_secrets(single_1mb)
        timings_single.append((time.perf_counter() - t0) * 1000.0)
        assert out1 == single_1mb

        t0 = time.perf_counter()
        out2 = mask_secrets(multi_1mb)
        timings_multi.append((time.perf_counter() - t0) * 1000.0)
        assert out2 == multi_1mb

    assert sorted(timings_single)[1] < 100.0
    assert sorted(timings_multi)[1] < 100.0
