"""
Multi-Gate Static Candidate Validation Pipeline.
Iteration 1.4 Component Architecture.
"""

from pathlib import Path
from typing import FrozenSet, Optional, Sequence, Tuple

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.protocols.sandbox import SandboxManager
from agentic_test.validation.base import BaseValidator
from agentic_test.validation.collection import CollectionValidator
from agentic_test.validation.models import ValidationResult
from agentic_test.validation.security import SecurityValidator
from agentic_test.validation.syntax import SyntaxValidator


_TERMINAL_PRE_VALIDATION_STATUSES: FrozenSet[ValidationStatus] = frozenset(
    {
        ValidationStatus.QUARANTINED,
        ValidationStatus.REJECTED_SYNTAX,
        ValidationStatus.REJECTED_SECURITY,
        ValidationStatus.REJECTED_COLLECTION,
    }
)


class ValidationPipeline:
    """
    Orchestrates sequential static validation gates (Gate 1 Syntax, Gate 2 Security)
    and optional isolated containerized collection validation (Gate 3 Collection).
    Applies short-circuit evaluation: fails at the first broken gate.
    Does NOT invoke GenerationService or execute repair loops.

    IMPORTANT SAFETY NOTICE (INV-01):
    Gate 3 (pytest collection) is blocked on host environments and must only be executed
    within an isolated container sandbox via an injected SandboxManager. A candidate with
    ValidationStatus.PASSED indicates that both static syntax/security checks and containerized
    collection screening have passed.
    """

    def __init__(
        self,
        validators: Optional[Sequence[BaseValidator]] = None,
        collection_validator: Optional[CollectionValidator] = None,
        sandbox_manager: Optional[SandboxManager] = None,
        source_root: Optional[Path] = None,
        allow_static_only: bool = False,
    ) -> None:
        if validators is not None:
            self._validators: Tuple[BaseValidator, ...] = tuple(validators)
        else:
            self._validators = (
                SyntaxValidator(),
                SecurityValidator(),
            )

        if any(isinstance(v, CollectionValidator) for v in self._validators):
            raise ValueError(
                "CollectionValidator must be passed via 'collection_validator', not inside 'validators'."
            )

        if collection_validator is not None and sandbox_manager is not None:
            raise ValueError(
                "Cannot specify both 'collection_validator' and 'sandbox_manager'; pass only one."
            )

        if collection_validator is not None:
            self._collection_validator: Optional[CollectionValidator] = collection_validator
        elif sandbox_manager is not None:
            self._collection_validator = CollectionValidator(
                sandbox_manager=sandbox_manager,
                source_root=source_root,
            )
        else:
            self._collection_validator = None

        self._allow_static_only = allow_static_only

    @property
    def validators(self) -> Tuple[BaseValidator, ...]:
        return self._validators

    @property
    def collection_validator(self) -> Optional[CollectionValidator]:
        return self._collection_validator


    @staticmethod
    def _reconstruct_candidate(
        candidate: TestCandidate,
        status: ValidationStatus,
        quarantine_reason: Optional[str] = None,
    ) -> TestCandidate:
        """
        Reconstructs a TestCandidate with an updated validation_status via validated
        instantiation to prevent validation bypass (such as from model_copy).
        Preserves all candidate fields, identity, retry_count, and quarantine_reason.
        """
        if status == ValidationStatus.PASSED:
            effective_reason: Optional[str] = None
        elif quarantine_reason is not None:
            effective_reason = quarantine_reason
        else:
            effective_reason = candidate.quarantine_reason
        return TestCandidate(
            **{
                **candidate.__dict__,
                "validation_status": status,
                "quarantine_reason": effective_reason,
            }
        )

    def validate_candidate(
        self, candidate: TestCandidate
    ) -> Tuple[TestCandidate, ValidationResult]:
        """
        Runs candidate through configured validation gates sequentially.
        Short-circuits upon first gate failure.
        """
        # If candidate was already quarantined or rejected, do not re-evaluate
        if candidate.validation_status in _TERMINAL_PRE_VALIDATION_STATUSES:
            terminal_result = ValidationResult(
                candidate_id=candidate.candidate_id,
                status=candidate.validation_status,
                gate="PRE_VALIDATION",
                passed=False,
                error_message=(
                    candidate.quarantine_reason
                    or f"Candidate already in terminal status {candidate.validation_status.value}"
                ),
            )
            return candidate, terminal_result

        if not self._validators:
            msg = "Static validators must be configured before validating or dispatching to Gate 3."
            blocked_result = ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.QUARANTINED,
                gate="STATIC_PIPELINE",
                passed=False,
                error_message=msg,
                diagnostics=(msg,),
            )
            updated_candidate = self._reconstruct_candidate(
                candidate, ValidationStatus.QUARANTINED, quarantine_reason=msg
            )
            return updated_candidate, blocked_result

        for validator in self._validators:
            result = validator.validate(candidate)
            if not result.passed:
                # Update candidate validation status to match rejected gate via validated reconstruction
                updated_candidate = self._reconstruct_candidate(
                    candidate, result.status, quarantine_reason=result.error_message
                )
                return updated_candidate, result

        # Run Gate 3 Collection validation if configured and not already executed in self._validators
        if (
            self._collection_validator is not None
            and self._collection_validator not in self._validators
        ):
            has_syntax = any(isinstance(v, SyntaxValidator) for v in self._validators)
            has_security = any(isinstance(v, SecurityValidator) for v in self._validators)
            if not (has_syntax and has_security):
                msg = (
                    "Both SyntaxValidator (Gate 1) and SecurityValidator (Gate 2) must pass "
                    "before dispatching to Gate 3 collection validation."
                )
                blocked_result = ValidationResult(
                    candidate_id=candidate.candidate_id,
                    status=ValidationStatus.QUARANTINED,
                    gate="STATIC_PIPELINE",
                    passed=False,
                    error_message=msg,
                    diagnostics=(msg,),
                )
                updated_candidate = self._reconstruct_candidate(
                    candidate, ValidationStatus.QUARANTINED, quarantine_reason=msg
                )
                return updated_candidate, blocked_result

            coll_result = self._collection_validator.validate(
                candidate=candidate,
                static_gates_passed=True,
            )
            if not coll_result.passed:
                updated_candidate = self._reconstruct_candidate(
                    candidate, coll_result.status, quarantine_reason=coll_result.error_message
                )
                return updated_candidate, coll_result

            # Collection passed
            updated_candidate = self._reconstruct_candidate(candidate, ValidationStatus.PASSED)
            return updated_candidate, coll_result

        # All static gates passed (when no collection validator configured)
        if not self._allow_static_only:
            msg = "Gate 3 collection validator not configured; static-only validation is not allowed"
            quarantined_result = ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.QUARANTINED,
                gate="COLLECTION",
                passed=False,
                error_message=msg,
                diagnostics=(msg,),
            )
            updated_candidate = self._reconstruct_candidate(
                candidate, ValidationStatus.QUARANTINED, quarantine_reason=msg
            )
            return updated_candidate, quarantined_result

        passed_result = ValidationResult(
            candidate_id=candidate.candidate_id,
            status=ValidationStatus.PASSED,
            gate="STATIC_PIPELINE",
            passed=True,
        )
        updated_candidate = self._reconstruct_candidate(candidate, ValidationStatus.PASSED)
        return updated_candidate, passed_result


    def validate_candidates(
        self, candidates: Sequence[TestCandidate]
    ) -> Tuple[Tuple[TestCandidate, ValidationResult], ...]:
        """
        Validates a sequence of test candidates.
        """
        return tuple(self.validate_candidate(candidate) for candidate in candidates)
