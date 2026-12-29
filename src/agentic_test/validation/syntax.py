"""
Gate 1 Syntax Validator using pure static AST parsing.
Iteration 1.4 Component Architecture.
"""

import ast
from typing import Tuple

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.staging import StagingValidationError, format_candidate_artifact
from agentic_test.validation.base import BaseValidator
from agentic_test.validation.models import ValidationResult


def _has_collectable_test(tree: ast.Module) -> bool:
    """
    Checks whether a parsed module defines at least one statically collectable test:
    - a top-level ``def`` / ``async def`` whose name starts with ``test_``, or
    - a top-level ``class Test*`` that defines neither ``__init__`` nor ``__new__`` in
      its own body and defines at least one sync or async ``test_*`` method in its own body.
    Inheritance is intentionally not analyzed.
    """
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name.startswith("test_"):
                return True
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            has_ctor = False
            has_test_method = False
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if member.name in ("__init__", "__new__"):
                        has_ctor = True
                        break
                    if member.name.startswith("test_"):
                        has_test_method = True
            if not has_ctor and has_test_method:
                return True
    return False


class SyntaxValidator(BaseValidator):
    """
    Gate 1: Statically verifies that candidate code and imports form valid Python syntax
    and define at least one collectable test function or class.
    Enforces ast.parse on the unified staged artifact without executing it.
    """

    @property
    def gate_name(self) -> str:
        return "GATE_1_SYNTAX"

    def validate(self, candidate: TestCandidate) -> ValidationResult:
        """
        Assembles candidate source via ``format_candidate_artifact``, parses with
        ``ast.parse``, and verifies at least one collectable test is present.
        """
        try:
            combined_source = format_candidate_artifact(candidate)
        except StagingValidationError as err:
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=f"Invalid candidate source: {err}",
                diagnostics=(str(err),),
            )

        try:
            tree = ast.parse(combined_source)
        except SyntaxError as err:
            diag: Tuple[str, ...] = (
                f"Line {err.lineno}: {err.text.strip() if err.text else ''}",
                f"Offset: {err.offset}",
            )
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=f"SyntaxError: {err.msg} at line {err.lineno}",
                diagnostics=diag,
            )
        except Exception as err:
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=f"AST parsing failure: {err}",
                diagnostics=(str(err),),
            )

        if not _has_collectable_test(tree):
            msg = (
                "No collectable test found: expected a top-level test_* function or a "
                "Test* class without __init__/__new__ defining a test_* method."
            )
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=msg,
                diagnostics=(msg,),
            )

        return ValidationResult(
            candidate_id=candidate.candidate_id,
            status=ValidationStatus.PASSED,
            gate=self.gate_name,
            passed=True,
        )
