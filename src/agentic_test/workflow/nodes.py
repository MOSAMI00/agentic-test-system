"""
Workflow state transition node adapters for the Agentic Test Generation System.
Adheres strictly to Stage 3 Section 4.4.3 and WBS 1.6.3A.

All nodes are pure adapter functions operating on immutable WorkflowState models
using model_copy(update=...). They do NOT perform direct persistence or event emission.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union
from pathlib import Path

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    ExecutionEvidence,
    ExecutionPlan,
    FailureDiagnosis,
    RepositorySnapshot,
    SymbolContract,
    TestCandidate,
    ValidationStatus,
)
from agentic_test.core.state import WorkflowState
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.execution.service import ExecutionService
from agentic_test.generation.service import GenerationService
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.validation.pipeline import ValidationPipeline


def ingest_and_analyze_node(
    state: WorkflowState,
    analysis_service: AnalysisService,
) -> WorkflowState:
    """
    Ingests and analyzes target repository AST and Git metadata.
    Populates state.snapshot with an immutable RepositorySnapshot.
    Marks final_status='FAILED' with error_message when the snapshot is invalid (A-07b).
    """
    snapshot: RepositorySnapshot = analysis_service.analyze(
        state.repo_path,
        base_commit=state.base_commit,
    )
    if not snapshot.is_valid:
        details = (
            "; ".join(snapshot.syntax_errors)
            if snapshot.syntax_errors
            else "Repository snapshot marked invalid."
        )
        return state.model_copy(
            update={
                "snapshot": snapshot,
                "final_status": "FAILED",
                "error_message": f"Analysis failed for decision-critical input(s): {details}",
            }
        )
    return state.model_copy(update={"snapshot": snapshot})


def plan_execution_node(
    state: WorkflowState,
    planner: ExecutionPlanner,
) -> WorkflowState:
    """
    Synthesizes a deterministic ExecutionPlan from the repository snapshot.
    Requires state.snapshot to be present.
    """
    if state.snapshot is None:
        raise ValueError("RepositorySnapshot is required for plan_execution_node")
    if state.bootstrap:
        if state.baseline_coverage is not None:
            plan: ExecutionPlan = planner.plan(
                state.snapshot,
                bootstrap=state.bootstrap,
                max_targets=state.max_targets,
                baseline_coverage=state.baseline_coverage,
            )
        else:
            plan = planner.plan(
                state.snapshot,
                bootstrap=state.bootstrap,
                max_targets=state.max_targets,
            )
    else:
        if state.baseline_coverage is not None:
            plan = planner.plan(
                state.snapshot,
                baseline_coverage=state.baseline_coverage,
            )
        else:
            plan = planner.plan(state.snapshot)
    return state.model_copy(update={"plan": plan})


def generate_tests_node(
    state: WorkflowState,
    generation_service: GenerationService,
) -> WorkflowState:
    """
    Generates test candidates for planned target symbols.
    Requires state.plan to be present.
    Stores generated candidates as an immutable tuple.
    """
    if state.plan is None:
        raise ValueError("ExecutionPlan is required for generate_tests_node")
    if state.snapshot is not None:
        if state.snapshot.diff_hunks:
            generated = generation_service.generate(
                state.plan,
                diff_hunks=state.snapshot.diff_hunks,
                test_conventions=state.snapshot.test_conventions,
                project_layout=state.snapshot.project_layout,
                existing_test_files=state.snapshot.existing_test_files,
            )
        else:
            generated = generation_service.generate(
                state.plan,
                test_conventions=state.snapshot.test_conventions,
                project_layout=state.snapshot.project_layout,
                existing_test_files=state.snapshot.existing_test_files,
            )
    else:
        generated = generation_service.generate(
            state.plan,
            project_layout=None,
            existing_test_files=(),
        )
    stamped = tuple(
        c if c.run_id == state.run_id else c.model_copy(update={"run_id": state.run_id})
        for c in generated
    )
    return state.model_copy(update={"candidates": stamped})


def validate_candidates_node(
    state: WorkflowState,
    validation_pipeline: ValidationPipeline,
) -> WorkflowState:
    """
    Executes multi-gate static and collection validation across all candidates.
    Updates candidate validation_status and preserves them in an immutable tuple.
    """
    results = validation_pipeline.validate_candidates(state.candidates)
    updated_candidates = tuple(candidate for candidate, _ in results)
    return state.model_copy(update={"candidates": updated_candidates})


def _can_reuse_baseline_evidence(state: WorkflowState) -> bool:
    """
    WF-01 (OD-RC-02 = A): reuse pre-planning baseline_evidence only when:
    1. baseline_evidence is present,
    2. state.baseline_coverage is not None and not collection_failed, and
    3. snapshot existing_test_files minus ignored_test_files equals
       plan.existing_tests_to_run (normalized POSIX relative paths).
    """
    if state.baseline_evidence is None or state.plan is None:
        return False
    if state.baseline_coverage is None or state.baseline_coverage.collection_failed:
        return False
    if state.snapshot is None:
        return False

    def _norm(p: Path) -> str:
        s = p.as_posix().replace("\\", "/")
        while s.startswith("./"):
            s = s[2:]
        return s

    ignored = {_norm(p) for p in state.baseline_coverage.ignored_test_files}
    executed = {_norm(p) for p in state.snapshot.existing_test_files} - ignored
    planned = {_norm(p) for p in state.plan.existing_tests_to_run}
    return executed == planned


def execute_sandbox_node(
    state: WorkflowState,
    execution_service: ExecutionService,
) -> WorkflowState:
    """
    Executes tests within isolated container sandboxes.
    Requires state.plan to be present.
    Executes only candidates with ValidationStatus.PASSED.
    Captures baseline evidence for existing regression tests if configured,
    and captures candidate execution evidences.
    """
    if state.plan is None:
        raise ValueError("ExecutionPlan is required for execute_sandbox_node")

    baseline_evidence: Optional[ExecutionEvidence] = state.baseline_evidence
    if state.plan.existing_tests_to_run and not _can_reuse_baseline_evidence(state):
        baseline_evidence = execution_service.execute_regression_baseline(
            plan=state.plan,
            run_id=state.run_id,
        )

    passed_candidates = [
        c for c in state.candidates if c.validation_status == ValidationStatus.PASSED
    ]

    if passed_candidates:
        candidate_evidences = execution_service.execute_candidates(
            plan=state.plan,
            candidates=passed_candidates,
            baseline_evidence=baseline_evidence,
            run_id=state.run_id,
        )
        evidences = tuple(candidate_evidences)
    else:
        evidences = state.evidences

    return state.model_copy(
        update={
            "baseline_evidence": baseline_evidence,
            "evidences": evidences,
        }
    )


def _read_symbol_source(
    repo_path: Path,
    symbol: Optional[Union[str, SymbolContract]],
) -> Optional[str]:
    """Best-effort confined read of a symbol's source lines for Engine-2 diagnosis."""
    if not isinstance(symbol, SymbolContract):
        return None
    from agentic_test.core.paths import is_safe_repo_file, read_python_source

    if not is_safe_repo_file(repo_path, symbol.file_path):
        return None
    try:
        full = read_python_source(repo_path / symbol.file_path)
    except (OSError, ValueError):
        return None
    start, end = symbol.line_range
    lines = full.splitlines()
    if start >= 1 and end >= start:
        sliced = lines[start - 1 : end]
        return "\n".join(sliced) if sliced else None
    return full


def diagnose_failure_node(
    state: WorkflowState,
    diagnosis_service: DiagnosisService,
) -> WorkflowState:
    """
    Triage and diagnostic classification of execution failures.
    Diagnoses only failed evidences (exit_code != 0), including baseline
    evidence and candidate execution evidence, and appends new diagnoses.
    """
    diagnoses_list: List[FailureDiagnosis] = []
    candidate_by_id = {c.candidate_id: c for c in state.candidates}

    symbol_by_name: Dict[str, SymbolContract] = {}
    if state.plan and state.plan.target_symbols:
        for s in state.plan.target_symbols:
            symbol_by_name[s.qualified_name] = s
    if state.snapshot and state.snapshot.affected_symbols:
        for s in state.snapshot.affected_symbols:
            symbol_by_name.setdefault(s.qualified_name, s)

    # 1. Check baseline evidence for failure
    snapshot_contract_changes = (
        state.snapshot.contract_changes if state.snapshot and state.snapshot.contract_changes else ()
    )
    if state.baseline_evidence is not None and state.baseline_evidence.exit_code != 0:
        baseline_diff = (
            "\n".join(h.content for h in state.snapshot.diff_hunks)
            if state.snapshot and state.snapshot.diff_hunks
            else None
        )
        baseline_sym = (
            next(iter(symbol_by_name.values()))
            if len(symbol_by_name) == 1
            else (state.snapshot.affected_symbols[0] if state.snapshot and state.snapshot.affected_symbols else None)
        )
        diag = diagnosis_service.diagnose(
            evidence=state.baseline_evidence,
            candidate=None,
            candidate_code=None,
            target_symbol=baseline_sym,
            target_source=_read_symbol_source(state.repo_path, baseline_sym),
            diff_content=baseline_diff,
            contract_changes=snapshot_contract_changes,
        )
        diagnoses_list.append(diag)

    # 2. Check candidate execution evidences for failures
    for ev in state.evidences:
        if ev.exit_code != 0:
            cand = candidate_by_id.get(ev.candidate_id) if ev.candidate_id else None
            cand_code = cand.candidate_code if cand else None
            target_sym = cand.target_symbol_name if cand else None

            resolved_symbol: Optional[Union[str, SymbolContract]] = target_sym
            candidate_diff: Optional[str] = None
            if cand and target_sym:
                symbol_contract = symbol_by_name.get(target_sym)
                if symbol_contract is not None:
                    resolved_symbol = symbol_contract
                    if state.snapshot and state.snapshot.diff_hunks:
                        relevant_hunks = [
                            h.content for h in state.snapshot.diff_hunks
                            if h.file_path == symbol_contract.file_path or h.file_path.name == symbol_contract.file_path.name
                        ]
                        if relevant_hunks:
                            candidate_diff = "\n".join(relevant_hunks)
                elif state.snapshot and state.snapshot.diff_hunks:
                    matching = [
                        h.content for h in state.snapshot.diff_hunks
                        if target_sym in h.content
                    ]
                    if matching:
                        candidate_diff = "\n".join(matching)

            candidate_contract_changes = (
                tuple(c for c in snapshot_contract_changes if c.qualified_name == target_sym)
                if target_sym
                else snapshot_contract_changes
            )
            diag = diagnosis_service.diagnose(
                evidence=ev,
                candidate=cand,
                candidate_code=cand_code,
                target_symbol=resolved_symbol,
                target_source=_read_symbol_source(state.repo_path, resolved_symbol),
                diff_content=candidate_diff,
                contract_changes=candidate_contract_changes,
            )
            diagnoses_list.append(diag)

    return state.model_copy(
        update={"diagnoses": state.diagnoses + tuple(diagnoses_list)}
    )


def report_node(state: WorkflowState) -> WorkflowState:
    """
    Finalizes workflow run status and exports run artifacts.
    Preserves final_status='FAILED' on analysis or prior failure (A-07b);
    otherwise sets final_status to 'COMPLETED' while preserving all existing state data.
    """
    is_invalid_snapshot = state.snapshot is not None and not state.snapshot.is_valid
    if state.final_status == "FAILED" or is_invalid_snapshot:
        updates: Dict[str, object] = {"final_status": "FAILED"}
        if is_invalid_snapshot and not state.error_message:
            details = (
                "; ".join(state.snapshot.syntax_errors)
                if state.snapshot and state.snapshot.syntax_errors
                else "Repository snapshot marked invalid."
            )
            updates["error_message"] = f"Analysis failed for decision-critical input(s): {details}"
        completed_state = state.model_copy(update=updates)
    else:
        completed_state = state.model_copy(update={"final_status": "COMPLETED"})
    try:
        from agentic_test.reporting.exporter import export_run_artifacts
        export_run_artifacts(completed_state)
    except Exception:
        pass
    return completed_state
