"""
Regression and isolation tests for DI-WP-01 (DI-01, DI-06a).

Covers:
1. AST Layer-3 isolation guard over src/agentic_test/diagnosis/*.py.
2. Class identity between core.protocols.llm and generation.exceptions re-exports
   plus existing generation.__all__ exports.
3. Immediate propagation of LLMRunAbortError through CognitiveLLMClassifier.classify()
   and DiagnosisService.diagnose().
4. Regression guards: ordinary LLMCommunicationError, TimeoutError, and
   SchemaValidationError still return LLM_FAILURE with confidence 0.0.
5. Exception hierarchy: moved classes inherit from Exception (not GenerationError)
   and preserve subclass relations among themselves.
"""

import ast
from pathlib import Path

import pytest

import agentic_test.core.protocols as core_protocols
import agentic_test.generation as generation_pkg
from agentic_test.core.models import ExecutionEvidence, FailureCategory
from agentic_test.core.protocols import llm as core_llm
from agentic_test.diagnosis.llm_classifier import CognitiveLLMClassifier
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.generation import exceptions as gen_exc
from agentic_test.generation.exceptions import GenerationError
from agentic_test.generation.mock_llm import MockLLMService

_SHARED_EXCEPTION_NAMES = (
    "LLMCommunicationError",
    "LLMRunAbortError",
    "LLMRefusalError",
    "LLMTransportError",
    "LLMNonRetryableRequestError",
    "SchemaValidationError",
)

_FORBIDDEN_PEERS = (
    "analysis",
    "planning",
    "generation",
    "validation",
    "execution",
    "workflow",
)

_FORBIDDEN_PREFIXES = (
    *(f"agentic_test.{peer}" for peer in _FORBIDDEN_PEERS),
    "langgraph",
    "typer",
    "rich",
)


def _is_forbidden_module(module_name: str) -> bool:
    return any(
        module_name == prefix or module_name.startswith(prefix + ".")
        for prefix in _FORBIDDEN_PREFIXES
    )


def _resolve_relative_module(current_module: str, level: int, module: str | None) -> str:
    """Resolves a relative ImportFrom target against current_module's package."""
    pkg_parts = current_module.split(".")[:-1]
    ascend = level - 1
    if ascend > len(pkg_parts):
        base_parts: list[str] = []
    else:
        base_parts = pkg_parts[: len(pkg_parts) - ascend]
    if module:
        return ".".join([*base_parts, *module.split(".")])
    return ".".join(base_parts)


def _find_forbidden_imports(source: str, module_name: str) -> list[str]:
    """Returns forbidden import descriptions found anywhere in source (including nested blocks)."""
    tree = ast.parse(source, filename=module_name)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_module(alias.name):
                    violations.append(f"{module_name}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            resolved = (
                _resolve_relative_module(module_name, node.level, node.module)
                if node.level > 0
                else (node.module or "")
            )
            if resolved and _is_forbidden_module(resolved):
                violations.append(f"{module_name}:{node.lineno}: from {resolved}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                if _is_forbidden_module(candidate):
                    violations.append(f"{module_name}:{node.lineno}: from {resolved} import {alias.name}")

    return violations


def _make_failing_evidence() -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id="ev-di-wp01-1",
        run_id="run-di-wp01",
        candidate_id="cand-1",
        exit_code=1,
        stdout="",
        stderr="AssertionError: expected 2 got 1",
        traceback="Traceback:\nAssertionError: expected 2 got 1",
        duration_sec=0.1,
        timed_out=False,
    )


def test_di_wp01_diagnosis_layer3_ast_isolation() -> None:
    """AST guard: diagnosis/*.py must not import peer Layer-3 or forbidden libs."""
    diag_dir = Path(__file__).resolve().parent.parent / "src" / "agentic_test" / "diagnosis"
    violations: list[str] = []

    for py_file in sorted(diag_dir.glob("*.py")):
        mod_name = (
            "agentic_test.diagnosis.__init__"
            if py_file.name == "__init__.py"
            else f"agentic_test.diagnosis.{py_file.stem}"
        )
        violations.extend(
            _find_forbidden_imports(py_file.read_text(encoding="utf-8"), mod_name)
        )

    assert violations == [], f"Forbidden imports in diagnosis/: {violations}"


@pytest.mark.parametrize(
    "source",
    [
        "import agentic_test.generation\n",
        "import agentic_test.generation.exceptions\n",
        "from agentic_test.generation.exceptions import LLMCommunicationError\n",
        "from agentic_test import analysis\n",
        "from agentic_test import planning\n",
        "from agentic_test import generation\n",
        "from agentic_test import validation\n",
        "from agentic_test import execution\n",
        "from agentic_test import workflow\n",
        "from ..generation import exceptions\n",
        "from .. import generation\n",
        "def f():\n    if True:\n        from ..generation.context import mask_secrets\n",
        "import langgraph\n",
        "from typer import Typer\n",
        "from rich.console import Console\n",
    ],
)
def test_di_wp01_ast_guard_detects_forbidden_shapes(source: str) -> None:
    """Synthetic forbidden import shapes must all be flagged by the AST guard."""
    assert _find_forbidden_imports(source, "agentic_test.diagnosis.llm_classifier") != []


@pytest.mark.parametrize(
    "source",
    [
        "from agentic_test.core import models\n",
        "from agentic_test.core.protocols.llm import LLMService\n",
        "from . import rules\n",
        "from .rules import DeterministicRuleClassifier\n",
        "from agentic_test.diagnosis.rules import DeterministicRuleClassifier\n",
    ],
)
def test_di_wp01_ast_guard_allows_benign_shapes(source: str) -> None:
    """Benign core and sibling diagnosis imports must be accepted."""
    assert _find_forbidden_imports(source, "agentic_test.diagnosis.llm_classifier") == []


def test_di_wp01_shared_exception_identity_and_exports() -> None:
    """All six shared exceptions must be identical across core, protocols, and generation."""
    for name in _SHARED_EXCEPTION_NAMES:
        core_cls = getattr(core_llm, name)
        gen_cls = getattr(gen_exc, name)
        assert core_cls is gen_cls, f"Identity mismatch for {name}"
        assert name in core_protocols.__all__, f"{name} missing from core.protocols.__all__"
        assert getattr(core_protocols, name) is core_cls, (
            f"core.protocols.{name} identity mismatch"
        )

    assert "LLMCommunicationError" in generation_pkg.__all__
    assert "SchemaValidationError" in generation_pkg.__all__
    assert generation_pkg.LLMCommunicationError is core_llm.LLMCommunicationError
    assert generation_pkg.SchemaValidationError is core_llm.SchemaValidationError


def test_di_wp01_llm_run_abort_error_propagates() -> None:
    """LLMRunAbortError must propagate immediately from classify() and diagnose()."""
    evidence = _make_failing_evidence()

    mock_classify = MockLLMService()
    mock_classify.enqueue_error(gen_exc.LLMRunAbortError("auth failed"))
    classifier = CognitiveLLMClassifier(llm_service=mock_classify)
    with pytest.raises(gen_exc.LLMRunAbortError, match="auth failed"):
        classifier.classify(evidence)

    mock_service = MockLLMService()
    mock_service.enqueue_error(gen_exc.LLMRunAbortError("budget exceeded"))
    service = DiagnosisService(llm_service=mock_service)
    with pytest.raises(gen_exc.LLMRunAbortError, match="budget exceeded"):
        service.diagnose(evidence)


@pytest.mark.parametrize(
    "error",
    [
        gen_exc.LLMCommunicationError("transient network error"),
        TimeoutError("request timed out"),
        gen_exc.SchemaValidationError("invalid structured output"),
    ],
)
def test_di_wp01_ordinary_fallbacks_preserved(error: Exception) -> None:
    """Ordinary communication, timeout, and schema errors still return LLM_FAILURE (0.0)."""
    mock_llm = MockLLMService()
    mock_llm.enqueue_error(error)
    classifier = CognitiveLLMClassifier(llm_service=mock_llm)
    result = classifier.classify(_make_failing_evidence())

    assert result.category == FailureCategory.LLM_FAILURE
    assert result.confidence == 0.0


def test_di_wp01_shared_exception_hierarchy() -> None:
    """Moved classes inherit from Exception (not GenerationError) and keep internal hierarchy."""
    for name in _SHARED_EXCEPTION_NAMES:
        cls = getattr(gen_exc, name)
        assert issubclass(cls, Exception)
        assert not issubclass(cls, GenerationError), (
            f"{name} must not inherit from GenerationError after move to core"
        )

    for sub_name in (
        "LLMRunAbortError",
        "LLMRefusalError",
        "LLMTransportError",
        "LLMNonRetryableRequestError",
    ):
        assert issubclass(getattr(gen_exc, sub_name), gen_exc.LLMCommunicationError)
