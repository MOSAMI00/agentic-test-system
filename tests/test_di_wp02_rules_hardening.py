"""
Regression and hardening tests for DI-WP-02:
DI-02a, DI-02b, DI-03, DI-07a-d, DI-10, DI-11 (OD-DI-02 = A).
"""

from typing import Optional

import pytest

from agentic_test.core.models import ExecutionEvidence, FailureCategory, TriageEngine
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.diagnosis.rules import DeterministicRuleClassifier
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.generation.mock_llm import MockLLMService


def _make_evidence(
    *,
    candidate_id: Optional[str] = "cand-1",
    exit_code: int = 1,
    stdout: str = "",
    stderr: str = "",
    traceback: Optional[str] = None,
    timed_out: bool = False,
) -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id="ev-di-wp02-1",
        run_id="run-di-wp02",
        candidate_id=candidate_id,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        traceback=traceback,
        timed_out=timed_out,
        duration_sec=0.1,
    )


# --- DI-02a: OOM tightening ---

@pytest.mark.parametrize(
    "stdout,stderr,tb",
    [
        ("AssertionError: assert 'worker killed' == 'stopped'", "", None),
        ("logger: process ran out of memory budget warning", "", None),
        ("", "", "Traceback:\nAssertionError: killed flag was False"),
    ],
)
def test_di_wp02_plain_killed_or_oom_text_does_not_match(
    stdout: str, stderr: str, tb: Optional[str]
) -> None:
    classifier = DeterministicRuleClassifier()
    result = classifier.classify(_make_evidence(exit_code=1, stdout=stdout, stderr=stderr, traceback=tb))
    assert result is None


@pytest.mark.parametrize(
    "exit_code,stderr,tb",
    [
        (137, "", None),
        (-9, "", None),
        (1, "/bin/sh: line 1:   123 Killed                  pytest", None),
        (1, "Killed process 12345 (pytest)", None),
        (1, "Container killed by oom", None),
        (1, "", "src/app.py:10: in run\nE   MemoryError: unable to allocate"),
    ],
)
def test_di_wp02_real_oom_conditions_still_match(
    exit_code: int, stderr: str, tb: Optional[str]
) -> None:
    classifier = DeterministicRuleClassifier()
    result = classifier.classify(_make_evidence(exit_code=exit_code, stderr=stderr, traceback=tb))
    assert result is not None
    assert result.category == FailureCategory.ENVIRONMENT_FAILURE
    assert result.confidence == 1.0


# --- DI-02b: ModuleNotFoundError and ImportError origin split ---

def test_di_wp02_frameless_module_not_found_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    ev = _make_evidence(stderr="ModuleNotFoundError: No module named 'some_pkg'")
    assert classifier.classify(ev) is None


def test_di_wp02_candidate_frame_module_not_found_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        "ERROR collecting tests/test_a.py\n"
        "tests/test_a.py:1: in <module>\n"
        "    import nonexistent_test_dep_xyz\n"
        "E   ModuleNotFoundError: No module named 'nonexistent_test_dep_xyz'\n"
    )
    ev = _make_evidence(candidate_id="cand-1", exit_code=2, stdout=tb)
    assert classifier.classify(ev) is None


def test_di_wp02_production_and_site_packages_module_not_found_returns_config_error() -> None:
    classifier = DeterministicRuleClassifier()
    prod_tb = (
        "ERROR collecting tests/test_b.py\n"
        "tests/test_b.py:1: in <module>\n"
        "    from src import prod_mod\n"
        "src/prod_mod.py:1: in <module>\n"
        "    import nonexistent_prod_dep_xyz\n"
        "E   ModuleNotFoundError: No module named 'nonexistent_prod_dep_xyz'\n"
    )
    res_prod = classifier.classify(_make_evidence(exit_code=2, stdout=prod_tb))
    assert res_prod is not None
    assert res_prod.category == FailureCategory.CONFIGURATION_ERROR

    sp_tb = (
        "/usr/local/lib/python3.12/site-packages/some_lib/core.py:4: in <module>\n"
        "    import missing_extra\n"
        "E   ModuleNotFoundError: No module named 'missing_extra'\n"
    )
    res_sp = classifier.classify(_make_evidence(exit_code=2, stdout=sp_tb))
    assert res_sp is not None
    assert res_sp.category == FailureCategory.CONFIGURATION_ERROR


def test_di_wp02_import_error_origin_split() -> None:
    classifier = DeterministicRuleClassifier()
    # Candidate test frame with non-None candidate_id -> INVALID_GENERATED_TEST
    cand_tb = (
        "tests/test_calc.py:1: in <module>\n"
        "    from src.calc import bad_name\n"
        "E   ImportError: cannot import name 'bad_name' from 'src.calc'\n"
    )
    res_cand = classifier.classify(_make_evidence(candidate_id="cand-1", stdout=cand_tb))
    assert res_cand is not None
    assert res_cand.category == FailureCategory.INVALID_GENERATED_TEST

    # Production frame -> None
    prod_tb = (
        "src/calc.py:2: in <module>\n"
        "    from src.helpers import missing\n"
        "E   ImportError: cannot import name 'missing' from 'src.helpers'\n"
    )
    assert classifier.classify(_make_evidence(candidate_id="cand-1", stdout=prod_tb)) is None

    # Baseline (candidate_id=None) -> None
    assert classifier.classify(_make_evidence(candidate_id=None, stdout=cand_tb)) is None

    # Frame-less -> None
    assert classifier.classify(_make_evidence(candidate_id="cand-1", stderr="ImportError: boom")) is None


# --- DI-10: Anchored exception regexes ---

@pytest.mark.parametrize(
    "tb",
    [
        "tests/test_foo.py:10: in test_bad_import\nE   Failed: DID NOT RAISE <class 'ImportError'>\n",
        "tests/test_foo.py:10: in test_oom\nE   Failed: DID NOT RAISE <class 'MemoryError'>\n",
        "tests/test_foo.py:10: in test_raises_SyntaxError\nE   AssertionError: expected error\n",
        "tests/test_foo.py:10: in test_raises_NameError\nE   AssertionError: expected error\n",
    ],
)
def test_di_wp02_did_not_raise_and_test_names_do_not_hijack(tb: str) -> None:
    classifier = DeterministicRuleClassifier()
    assert classifier.classify(_make_evidence(traceback=tb)) is None


# --- DI-07a-d ---

def test_di_wp02_collection_warning_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    ev = _make_evidence(exit_code=1, stdout="PytestCollectionWarning: cannot collect 'TestHelper'")
    assert classifier.classify(ev) is None


def test_di_wp02_production_file_named_candidate_is_not_test_path() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        "src/hr/candidate_service.py:15: in hire\n"
        "    return missing_var\n"
        "E   NameError: name 'missing_var' is not defined\n"
    )
    assert classifier.classify(_make_evidence(candidate_id="cand-1", traceback=tb)) is None


def test_di_wp02_baseline_name_error_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        "tests/test_logic.py:10: in test_old\n"
        "    return old_symbol\n"
        "E   NameError: name 'old_symbol' is not defined\n"
    )
    assert classifier.classify(_make_evidence(candidate_id=None, traceback=tb)) is None


def test_di_wp02_non_test_syntax_error_does_not_skip_test_name_error() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        '  File "/workspace/src/app.py", line 1\n'
        "    def broken(\n"
        "SyntaxError: invalid syntax\n"
        "tests/test_app.py:5: in test_call\n"
        "    foo_bar()\n"
        "E   NameError: name 'foo_bar' is not defined\n"
    )
    res = classifier.classify(_make_evidence(candidate_id="cand-1", traceback=tb))
    assert res is not None
    assert res.category == FailureCategory.INVALID_GENERATED_TEST


# --- Positive guards ---

def test_di_wp02_positive_guards_real_candidate_syntax_and_name_errors() -> None:
    classifier = DeterministicRuleClassifier()
    syn_tb = (
        '  File "/workspace/tests/test_gen.py", line 3\n'
        "    def test_x(\n"
        "SyntaxError: invalid syntax\n"
    )
    res_syn = classifier.classify(_make_evidence(candidate_id="cand-1", traceback=syn_tb))
    assert res_syn is not None
    assert res_syn.category == FailureCategory.INVALID_GENERATED_TEST

    name_tb = (
        "tests/test_gen.py:9: in test_x\n"
        "    unknown_var + 1\n"
        "E   NameError: name 'unknown_var' is not defined\n"
    )
    res_name = classifier.classify(_make_evidence(candidate_id="cand-1", traceback=name_tb))
    assert res_name is not None
    assert res_name.category == FailureCategory.INVALID_GENERATED_TEST


# --- DI-11: Mixed-failure guard ---

def test_di_wp02_mixed_assertion_and_name_error_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        "tests/test_suite.py:5: in test_real_bug\n"
        "    assert compute(2) == 4\n"
        "E   AssertionError: assert 5 == 4\n"
        "tests/test_suite.py:12: in test_broken_sibling\n"
        "    missing_helper()\n"
        "E   NameError: name 'missing_helper' is not defined\n"
    )
    assert classifier.classify(_make_evidence(candidate_id="cand-1", traceback=tb)) is None


def test_di_wp02_mixed_assertion_and_teardown_error_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    tb = (
        "tests/test_suite.py:5: in test_real_bug\n"
        "    assert compute(2) == 4\n"
        "E   AssertionError: assert 5 == 4\n"
        "ERROR at teardown of test_real_bug: cleanup failed\n"
    )
    assert classifier.classify(_make_evidence(candidate_id="cand-1", traceback=tb)) is None


# --- DI-03: Passing evidence precondition ---

def test_di_wp02_diagnose_rejects_passing_evidence_with_zero_llm_calls() -> None:
    mock_llm = MockLLMService(
        canned_responses=[
            DiagnosisResponseSchema(
                category=FailureCategory.UNKNOWN,
                confidence=0.5,
                explanation="Should never be called",
            )
        ]
    )
    service = DiagnosisService(llm_service=mock_llm)
    with pytest.raises(ValueError, match="passing"):
        service.diagnose(_make_evidence(exit_code=0, timed_out=False, stdout="1 passed"))
    assert mock_llm.call_count == 0


def test_di_wp02_classifier_clean_run_still_returns_none() -> None:
    classifier = DeterministicRuleClassifier()
    assert classifier.classify(_make_evidence(exit_code=0, timed_out=False, stdout="1 passed")) is None


# --- DI-14 line-shape completion tests ---

def test_di_wp02_dotted_memory_error_classified_as_environment_failure() -> None:
    line = "builtins.MemoryError: out of memory"
    assert DeterministicRuleClassifier._extract_raised_exception_name(line) == ("MemoryError", None)
    mock_llm = MockLLMService()
    service = DiagnosisService(llm_service=mock_llm)
    diag = service.diagnose(_make_evidence(traceback=line))
    assert diag.canonical_category == FailureCategory.ENVIRONMENT_FAILURE
    assert diag.triage_engine == TriageEngine.DETERMINISTIC_RULE
    assert mock_llm.call_count == 0


def test_di_wp02_inline_file_e_prefix_name_error_shapes() -> None:
    prod_line = "src/app.py:12: E   NameError: name 'x' is not defined"
    assert DeterministicRuleClassifier._extract_raised_exception_name(prod_line) == (
        "NameError",
        "src/app.py",
    )
    classifier = DeterministicRuleClassifier()
    assert classifier.classify(_make_evidence(candidate_id="cand-1", traceback=prod_line)) is None

    test_line = "tests/test_x.py:12: E   NameError: name 'x' is not defined"
    assert DeterministicRuleClassifier._extract_raised_exception_name(test_line) == (
        "NameError",
        "tests/test_x.py",
    )
    mock_llm = MockLLMService()
    service = DiagnosisService(llm_service=mock_llm)
    diag = service.diagnose(_make_evidence(candidate_id="cand-1", traceback=test_line))
    assert diag.canonical_category == FailureCategory.INVALID_GENERATED_TEST
    assert diag.triage_engine == TriageEngine.DETERMINISTIC_RULE
    assert mock_llm.call_count == 0
