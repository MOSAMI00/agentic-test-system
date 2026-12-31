"""
CC-WP-03 regression tests (CC-DI-01, CC-DI-03, CC-DI-04).
"""

from pathlib import Path
from unittest.mock import MagicMock

from agentic_test.core.models import ExecutionEvidence, FailureCategory, TestCandidate
from agentic_test.diagnosis.llm_classifier import (
    CognitiveLLMClassifier,
    DiagnosisResponseSchema,
    _assemble_candidate_code,
)
from agentic_test.diagnosis.rules import DeterministicRuleClassifier


def _make_evidence(
    stdout: str = "",
    stderr: str = "",
    traceback: str = "",
    exit_code: int = 1,
) -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id="ev-cc-wp03",
        run_id="run-cc-wp03",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        traceback=traceback,
        duration_sec=0.1,
    )


def test_cc_di01_nested_tests_under_src_treated_as_test_path() -> None:
    nested_paths = (
        "/workspace/src/tests/test_alpha.py",
        "/workspace/src/pkg/tests/test_beta.py",
        "src/tests/test_gamma.py",
        "src/pkg/test/test_delta.py",
    )
    for p in nested_paths:
        assert DeterministicRuleClassifier._is_test_path(p) is True, f"Expected test path: {p}"
        assert DeterministicRuleClassifier._is_production_or_site_packages_path(p) is False, (
            f"Expected non-production path: {p}"
        )

    assert DeterministicRuleClassifier._is_test_path("/workspace/src/pkg/mod.py") is False
    assert DeterministicRuleClassifier._is_production_or_site_packages_path(
        "/workspace/src/pkg/mod.py"
    ) is True


def test_cc_di01_mnf_in_src_tests_not_classified_as_env_issue() -> None:
    tb = (
        '  File "/workspace/src/pkg/tests/test_foo.py", line 2, in <module>\n'
        "    import nonexistent_mod_xyz\n"
        "ModuleNotFoundError: No module named 'nonexistent_mod_xyz'\n"
    )
    evidence = _make_evidence(traceback=tb)
    result = DeterministicRuleClassifier().classify(evidence)
    assert result is None or result.category != FailureCategory.ENVIRONMENT_FAILURE


def test_cc_di03_deduplicates_traceback_already_in_stdout() -> None:
    tb = "Traceback (most recent call last):\n  File 'tests/test_a.py', line 5\nAssertionError: boom"
    stdout = f"=== FAILURES ===\n{tb}\n=== short test summary ==="
    evidence = _make_evidence(stdout=stdout, traceback=tb)

    fake_llm = MagicMock()
    fake_llm.generate_structured.return_value = DiagnosisResponseSchema(
        category=FailureCategory.APPLICATION_BUG,
        confidence=0.9,
        explanation="assertion failed",
    )
    classifier = CognitiveLLMClassifier(fake_llm)
    classifier.classify(evidence)

    prompt = fake_llm.generate_structured.call_args.kwargs["prompt"]
    assert prompt.count(tb) == 1


def test_cc_di04_assemble_candidate_code_hoists_from_future() -> None:
    candidate = TestCandidate(
        candidate_id="cand-di04",
        run_id="run-di04",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_di04.py"),
        imports=("from __future__ import annotations", "import pytest"),
        candidate_code='"""Module doc."""\nfrom __future__ import annotations\n\ndef test_ok():\n    assert True\n',
    )
    assembled = _assemble_candidate_code(candidate, None)
    assert assembled is not None
    compile(assembled, "<candidate>", "exec")
    # Ensure single from __future__ line and valid ordering after module docstring.
    assert assembled.count("from __future__ import annotations") == 1
    assert assembled.index('"""Module doc."""') < assembled.index("from __future__ import annotations")
    assert assembled.index("from __future__ import annotations") < assembled.index("import pytest")


def test_cc_di04_assemble_candidate_code_uses_explicit_override_and_preserves_future() -> None:
    candidate = TestCandidate(
        candidate_id="cand-di04-ovr",
        run_id="run-di04",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_di04.py"),
        imports=("import math",),
        candidate_code="def test_old():\n    pass\n",
    )
    override_code = 'from __future__ import annotations\n\ndef test_new() -> None:\n    assert math.isfinite(1.0)\n'
    assembled = _assemble_candidate_code(candidate, override_code)
    assert assembled is not None
    compile(assembled, "<override>", "exec")
    assert assembled.index("from __future__ import annotations") < assembled.index("import math")
    assert "def test_new" in assembled
    assert "def test_old" not in assembled
