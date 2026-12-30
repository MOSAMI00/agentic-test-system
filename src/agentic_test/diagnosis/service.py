"""
Dual-engine failure triage service facade.
Orchestrates deterministic rule classification (Engine 1) with fallback
to cognitive LLM reasoning (Engine 2) across the canonical 7-category taxonomy.
Stage 2 Section 4.3.1.6 [FR-18, FR-19, FR-20], Stage 3 Section 4.4.4.6.
"""

from pathlib import Path
from typing import Optional, Sequence, Union
import uuid

from agentic_test.core.models import (
    ContractChange,
    DiffHunk,
    ExecutionEvidence,
    FailureCategory,
    FailureDiagnosis,
    SymbolContract,
    SymbolType,
    TestCandidate,
    TriageEngine,
)
from agentic_test.core.protocols.llm import LLMService
from agentic_test.diagnosis.llm_classifier import CognitiveLLMClassifier
from agentic_test.diagnosis.rules import DeterministicRuleClassifier

LOW_CONFIDENCE_THRESHOLD: float = 0.70
_SPECULATIVE_CATEGORIES = (
    FailureCategory.TEST_OUTDATED,
    FailureCategory.INVALID_GENERATED_TEST,
)


class DiagnosisService:
    """
    High-level facade orchestrating dual-engine failure triage.
    Executes fast deterministic rules first; conditionally delegates ambiguous
    failures to cognitive LLM reasoning. Isolates APPLICATION_BUG diagnoses.
    Stage 2 Section 4.3.1.6 [FR-18 - FR-20], Stage 3 Section 4.4.4.6.
    """

    def __init__(
        self,
        rule_classifier: Optional[DeterministicRuleClassifier] = None,
        cognitive_classifier: Optional[CognitiveLLMClassifier] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        """
        Initializes the diagnosis service with injected classifiers or LLM service.

        :param rule_classifier: Optional DeterministicRuleClassifier (Engine 1).
        :param cognitive_classifier: Optional CognitiveLLMClassifier (Engine 2).
        :param llm_service: Optional LLMService used to construct CognitiveLLMClassifier.
        :raises ValueError: If neither cognitive_classifier nor llm_service is supplied.
        """
        self._rule_classifier = rule_classifier or DeterministicRuleClassifier()

        if cognitive_classifier is not None:
            self._cognitive_classifier = cognitive_classifier
        elif llm_service is not None:
            self._cognitive_classifier = CognitiveLLMClassifier(llm_service=llm_service)
        else:
            raise ValueError(
                "DiagnosisService requires either a CognitiveLLMClassifier or an LLMService instance."
            )

    def diagnose(
        self,
        evidence: ExecutionEvidence,
        candidate: Optional[TestCandidate] = None,
        candidate_code: Optional[str] = None,
        target_symbol: Optional[Union[str, SymbolContract]] = None,
        target_source: Optional[str] = None,
        diff_hunk: Optional[DiffHunk] = None,
        diff_content: Optional[str] = None,
        contract_changes: Sequence[ContractChange] = (),
    ) -> FailureDiagnosis:
        """
        Diagnoses execution failure using the two-tier cascade.

        Cascade:
        1. Evaluates DeterministicRuleClassifier (Engine 1) first.
        2. If a deterministic match is found, bypasses Engine 2 entirely.
        3. If ambiguous (None), invokes CognitiveLLMClassifier (Engine 2) exactly once.
        4. Constructs an immutable FailureDiagnosis with UUID4 diagnosis_id,
           evidence link, canonical category, triage engine, and is_application_bug flag.

        :param evidence: Sandbox execution evidence record.
        :param candidate: Optional TestCandidate entity.
        :param candidate_code: Optional explicit test candidate code string.
        :param target_symbol: Optional symbol name string or SymbolContract entity.
        :param target_source: Optional target symbol source code string.
        :param diff_content: Optional unified diff patch string.
        :return: Fully populated, immutable FailureDiagnosis entity.
        """
        # Step 0 (DI-03): Fail closed on passing execution evidence (zero Engine 1/2 calls)
        if evidence.exit_code == 0 and not evidence.timed_out:
            raise ValueError(
                "DiagnosisService.diagnose() requires failing or timed-out execution evidence; "
                "got passing run (exit_code=0, timed_out=False)."
            )

        # Step 1: Evaluate deterministic rules (Engine 1)
        rule_result = self._rule_classifier.classify(evidence)

        if rule_result is not None:
            return FailureDiagnosis(
                diagnosis_id=str(uuid.uuid4()),
                evidence_id=evidence.evidence_id,
                canonical_category=rule_result.category,
                confidence=rule_result.confidence,
                triage_engine=TriageEngine.DETERMINISTIC_RULE,
                explanation=rule_result.explanation,
                is_application_bug=False,
            )

        # Step 2: Preserve SymbolContract and pass target_source separately (DI-04)
        resolved_symbol_contract: Optional[SymbolContract] = None
        if isinstance(target_symbol, SymbolContract):
            resolved_symbol_contract = target_symbol
        elif isinstance(target_symbol, str):
            resolved_symbol_contract = SymbolContract(
                qualified_name=target_symbol,
                symbol_type=SymbolType.FUNCTION,
                file_path=Path("unknown"),
                line_range=(0, 0),
                signature=f"def {target_symbol}(): ...",
            )

        # Step 3: Invoke cognitive LLM triage (Engine 2) exactly once
        cognitive_result = self._cognitive_classifier.classify(
            evidence=evidence,
            candidate=candidate,
            candidate_code=candidate_code,
            target_symbol=resolved_symbol_contract,
            target_source=target_source,
            diff_hunk=diff_hunk,
            diff_content=diff_content,
            contract_changes=contract_changes,
        )

        category = cognitive_result.category
        confidence = cognitive_result.confidence
        explanation = cognitive_result.explanation

        # OD-DI-04 Option A (DI-12): keep APPLICATION_BUG at any confidence;
        # downgrade speculative Engine-2 categories below LOW_CONFIDENCE_THRESHOLD to UNKNOWN.
        if (
            category in _SPECULATIVE_CATEGORIES
            and confidence < LOW_CONFIDENCE_THRESHOLD
        ):
            original_category = category
            category = FailureCategory.UNKNOWN
            explanation = (
                f"{explanation} [Downgraded from {original_category.value} to UNKNOWN: "
                f"confidence {confidence:.2f} < {LOW_CONFIDENCE_THRESHOLD:.2f}]"
            )

        is_bug = category == FailureCategory.APPLICATION_BUG

        return FailureDiagnosis(
            diagnosis_id=str(uuid.uuid4()),
            evidence_id=evidence.evidence_id,
            canonical_category=category,
            confidence=confidence,
            triage_engine=TriageEngine.COGNITIVE_LLM,
            explanation=explanation,
            is_application_bug=is_bug,
        )
