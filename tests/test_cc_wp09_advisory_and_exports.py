"""
CC-WP-09 regression tests (CC-GE-04 advisory feedback in repair_candidate, CC-GE-05 __all__ exports).
"""

from pathlib import Path
from unittest.mock import MagicMock

import agentic_test.generation as gen_pkg
from agentic_test.core.models import (
    FailureCategory,
    SymbolContract,
    SymbolType,
    TestCandidate,
    ValidationStatus,
)
from agentic_test.generation.exceptions import (
    LLMCommunicationError,
    LLMNonRetryableRequestError,
    LLMRefusalError,
    LLMRunAbortError,
    LLMTransportError,
    SchemaValidationError,
)
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService


def test_cc_ge05_all_six_shared_llm_exceptions_exported() -> None:
    expected = {
        "LLMCommunicationError": LLMCommunicationError,
        "LLMRunAbortError": LLMRunAbortError,
        "LLMRefusalError": LLMRefusalError,
        "LLMTransportError": LLMTransportError,
        "LLMNonRetryableRequestError": LLMNonRetryableRequestError,
        "SchemaValidationError": SchemaValidationError,
    }
    for name, cls in expected.items():
        assert name in gen_pkg.__all__, f"{name} missing from agentic_test.generation.__all__"
        assert getattr(gen_pkg, name) is cls, f"{name} is not identity-preserving re-export"


def test_cc_ge04_repair_candidate_wires_advisory_gate2_findings_without_pruning() -> None:
    fake_llm = MagicMock()
    # Code with a Gate-2 advisory finding (subprocess import/call) that parses cleanly.
    repaired_code = (
        "import subprocess\n"
        "def test_advisory():\n"
        "    assert subprocess is not None\n"
    )
    fake_llm.generate_structured.return_value = CandidateSynthesisSchema(
        test_code=repaired_code,
        imports=(),
        rationale="fixed",
    )
    sym = SymbolContract(
        qualified_name="pkg.mod.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 3),
        signature="def fn() -> int",
    )
    cand = TestCandidate(
        candidate_id="cand-ge04",
        run_id="run-ge04",
        target_symbol_name=sym.qualified_name,
        test_file_path=Path("tests/test_ge04.py"),
        candidate_code="def test_old():\n    assert False\n",
        retry_count=0,
    )
    service = GenerationService(llm_service=fake_llm, repo_root=Path("."))
    # Avoid disk I/O in ContextAssembler.assemble
    service._context_assembler = MagicMock()
    service._context_assembler.format_prompt.return_value = "prompt"
    service._context_assembler.max_token_budget = 4000
    service._context_assembler.estimate_tokens.return_value = 50

    result = service.repair_candidate(
        candidate=cand,
        target_symbol=sym,
        error_feedback="AssertionError: boom",
        failure_category=FailureCategory.INVALID_GENERATED_TEST,
    )

    assert result.validation_status == ValidationStatus.PENDING
    assert "def test_advisory" in result.candidate_code
    assert result.quarantine_reason is not None
    assert len(result.quarantine_reason.strip()) > 0
