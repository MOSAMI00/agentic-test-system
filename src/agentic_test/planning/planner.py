"""
Deterministic ExecutionPlanner service.
Stage 3 Section 4.4.4.2 & Stage 2 Section 4.3.1.2.
Pure Python domain business service enforcing INV-03 (Zero-LLM Gate).

WP-09 / GATE-08 (A-11c, U-01):
- Zero imports from agentic_test.analysis.
- Consumes optional dynamic BaselineCoverageMap captured in the sandbox.
- Associates a symbol with a test file if and only if a '|run' context executed
  at least one executable body line in [body_start_line, line_range[1]].
- Import-time ('') and '|setup'-only contexts never count as association.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
import uuid

from agentic_test.core.models import (
    BaselineCoverageMap,
    ExecutionPlan,
    RepositorySnapshot,
    SymbolContract,
    WorkflowRoute,
)
from agentic_test.planning.rules import (
    are_all_hunks_non_code,
    compute_decision_hash,
    evaluate_bootstrap_rules,
    evaluate_precedence_rules,
)


def _norm_posix(path: Path) -> str:
    s = path.as_posix().replace("\\", "/")
    if s.startswith("/workspace/src/"):
        s = s[len("/workspace/src/"):]
    if s.startswith("./"):
        s = s[2:]
    return s


def _symbol_cov_keys(sym: SymbolContract, source_roots: Sequence[Path]) -> Set[str]:
    """Candidate normalized paths matching coverage.json keys for a symbol's file."""
    base = _norm_posix(sym.file_path)
    keys = {base}
    for root in source_roots:
        r_str = _norm_posix(root).rstrip("/")
        if r_str and r_str != ".":
            prefix = f"{r_str}/"
            if base.startswith(prefix):
                keys.add(base[len(prefix):])
            else:
                keys.add(f"{r_str}/{base}")
    return keys


def _extract_test_file_from_run_context(context: str) -> Optional[Path]:
    """
    Extracts normalized repository-relative test file path from a pytest-cov
    dynamic context string. Accepts ONLY '|run' contexts (rejects '' import-time
    and '|setup' / '|teardown' contexts).
    """
    if not context.endswith("|run"):
        return None
    node_id = context[:-4]
    if "::" in node_id:
        test_file_str = node_id.split("::", 1)[0]
    else:
        test_file_str = node_id
    test_file_str = test_file_str.replace("\\", "/").strip()
    if test_file_str.startswith("/workspace/src/"):
        test_file_str = test_file_str[len("/workspace/src/"):]
    if test_file_str.startswith("./"):
        test_file_str = test_file_str[2:]
    if not test_file_str:
        return None
    return Path(test_file_str)


class ExecutionPlanner:
    """
    Deterministic planning and decision routing gate.
    Stage 3 Section 4.4.4.2 & Stage 2 Section 4.3.1.2.
    Pure Python domain service enforcing INV-03 (Zero-LLM Gate).
    """

    def __init__(self) -> None:
        """Initializes pure in-memory ExecutionPlanner with zero analysis coupling."""

    def plan(
        self,
        snapshot: RepositorySnapshot,
        bootstrap: bool = False,
        max_targets: int = 5,
        baseline_coverage: Optional[BaselineCoverageMap] = None,
    ) -> ExecutionPlan:
        """
        Synthesizes an immutable ExecutionPlan from a RepositorySnapshot and optional
        dynamic BaselineCoverageMap (A-11c).

        Args:
            snapshot: Immutable point-in-time repository snapshot.
            bootstrap: If True, evaluates in cold-start bootstrap mode across clean repositories.
            max_targets: Maximum number of uncovered targets to select in bootstrap mode.
            baseline_coverage: Optional pre-planning dynamic coverage context map.

        Returns:
            Frozen ExecutionPlan containing selected route, target symbols,
            existing regression tests to run, rationale, and decision hash.
        """
        if not snapshot.is_valid:
            details = "; ".join(snapshot.syntax_errors) if snapshot.syntax_errors else "invalid snapshot"
            raise ValueError(
                f"Cannot plan execution for invalid RepositorySnapshot (A-07b): {details}"
            )

        if isinstance(max_targets, bool) or not isinstance(max_targets, int) or max_targets < 1:
            raise ValueError(
                f"max_targets must be a non-bool int >= 1, got {max_targets!r}"
            )

        # Single unified baseline_unusable rule (Planning WP-01 / PL-03):
        # - Missing baseline evidence (None) is never a failed run.
        # - collection_failed=True takes precedence over any non-empty/partial payload.
        # - Any exit_code outside (0, 1, 5) is treated as unusable regardless of payload.
        baseline_unusable = (
            baseline_coverage is not None
            and (
                baseline_coverage.collection_failed
                or baseline_coverage.exit_code not in (0, 1, 5)
            )
        )

        positively_associated_symbols: Set[str] = set()
        symbol_to_test_files: Dict[str, Set[Path]] = defaultdict(set)

        if bootstrap:
            all_actionable_symbols: List[SymbolContract] = list(snapshot.all_symbols)
        else:
            all_actionable_symbols = (
                list(snapshot.affected_symbols)
                + list(snapshot.deleted_symbols)
                + list(snapshot.indirect_affected_symbols)
            )

        # Match dynamic '|run' contexts strictly against executable body lines [body_start_line, end_line]
        # PL-08: fall back to line_range[0] when body_start_line is None (strict '|run'-only rule preserved).
        if (
            baseline_coverage is not None
            and not baseline_unusable
            and all_actionable_symbols
        ):
            cov_by_file: Dict[str, Tuple[Tuple[int, Tuple[str, ...]], ...]] = {
                _norm_posix(entry.file_path): entry.line_contexts
                for entry in baseline_coverage.files
            }
            for sym in all_actionable_symbols:
                body_start = sym.body_start_line if sym.body_start_line is not None else sym.line_range[0]
                body_end = sym.line_range[1]
                if body_end < body_start:
                    continue

                matched_line_contexts: Optional[Tuple[Tuple[int, Tuple[str, ...]], ...]] = None
                for key in _symbol_cov_keys(sym, snapshot.project_layout.source_roots):
                    if key in cov_by_file:
                        matched_line_contexts = cov_by_file[key]
                        break
                if not matched_line_contexts:
                    continue

                for line_no, ctxs in matched_line_contexts:
                    if body_start <= line_no <= body_end:
                        for ctx in ctxs:
                            test_path = _extract_test_file_from_run_context(ctx)
                            if test_path is not None:
                                positively_associated_symbols.add(sym.qualified_name)
                                symbol_to_test_files[sym.qualified_name].add(test_path)

        # Evaluate rules: dedicated independent evaluation for bootstrap vs standard diff precedence
        if bootstrap:
            decision = evaluate_bootstrap_rules(
                all_symbols=snapshot.all_symbols,
                positively_associated_symbols=positively_associated_symbols,
                symbol_to_test_files=symbol_to_test_files,
                max_bootstrap_targets=max_targets,
            )
        else:
            decision = evaluate_precedence_rules(
                diff_hunks=snapshot.diff_hunks,
                affected_symbols=snapshot.affected_symbols,
                positively_associated_symbols=positively_associated_symbols,
                symbol_to_test_files=symbol_to_test_files,
                deleted_symbols=snapshot.deleted_symbols,
                modified_test_files=snapshot.modified_test_files,
                indirect_affected_symbols=snapshot.indirect_affected_symbols,
            )

        # Safe fallback when baseline coverage is unusable (PL-03):
        # never fabricate symbol association; union non-ignored fallback tests
        # (outside Rule P1 clean tree and Rule P2 non-code exits).
        route = decision.route
        existing_tests_to_run = decision.existing_tests_to_run
        rationale = decision.rationale
        is_fast_static_exit = (not bootstrap) and (
            len(snapshot.diff_hunks) == 0 or are_all_hunks_non_code(snapshot.diff_hunks)
        )

        if baseline_unusable and not is_fast_static_exit:
            assert baseline_coverage is not None
            ignored_set = {_norm_posix(p) for p in baseline_coverage.ignored_test_files}
            fallback_source = (
                tuple(snapshot.modified_test_files)
                if snapshot.modified_test_files
                else snapshot.existing_test_files
            )
            fallback_tests = tuple(
                sorted(
                    {p for p in fallback_source if _norm_posix(p) not in ignored_set},
                    key=lambda p: p.as_posix(),
                )
            )
            if fallback_tests:
                existing_tests_to_run = tuple(
                    sorted(
                        set(existing_tests_to_run) | set(fallback_tests),
                        key=lambda p: p.as_posix(),
                    )
                )
                rationale = (
                    f"{rationale} [baseline collection failed (exit_code={baseline_coverage.exit_code}); "
                    f"falling back to {len(fallback_tests)} existing test file(s) without fabricated associations]"
                )
                if route == WorkflowRoute.ROUTE_NO_OP and not decision.target_symbols:
                    route = WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
            elif route == WorkflowRoute.ROUTE_NO_OP and not decision.target_symbols:
                rationale = (
                    f"{rationale} [baseline collection failed (exit_code={baseline_coverage.exit_code}); "
                    f"no eligible non-ignored tests remain to schedule]"
                )

        # PL-16 (OD-07 = A): exit_code == 1 with affected_symbols == () outside Rule P1/P2.
        # Schedule all eligible non-ignored existing tests unioned with eligible modified tests;
        # if no eligible test exists, schedule none and do not claim diagnosis will run.
        if (
            not bootstrap
            and not is_fast_static_exit
            and baseline_coverage is not None
            and not baseline_unusable
            and baseline_coverage.exit_code == 1
            and len(snapshot.affected_symbols) == 0
            and not decision.target_symbols
        ):
            ignored_set = {_norm_posix(p) for p in baseline_coverage.ignored_test_files}
            eligible_tests = tuple(
                sorted(
                    {
                        p
                        for p in (
                            set(snapshot.existing_test_files) | set(snapshot.modified_test_files)
                        )
                        if _norm_posix(p) not in ignored_set
                    },
                    key=lambda p: p.as_posix(),
                )
            )
            if eligible_tests:
                existing_tests_to_run = tuple(
                    sorted(
                        set(existing_tests_to_run) | set(eligible_tests),
                        key=lambda p: p.as_posix(),
                    )
                )
                route = WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
                rationale = (
                    f"{rationale} [baseline tests exited with exit_code=1 and no affected symbols; "
                    f"scheduling {len(eligible_tests)} eligible existing/modified test file(s)]"
                )
            else:
                if existing_tests_to_run and all(
                    _norm_posix(p) in ignored_set for p in existing_tests_to_run
                ):
                    existing_tests_to_run = ()
                if not existing_tests_to_run:
                    route = WorkflowRoute.ROUTE_NO_OP
                rationale = (
                    f"{rationale} [baseline tests exited with exit_code=1 and no affected symbols; "
                    f"no eligible non-ignored tests exist to schedule]"
                )

        # Planning-level consistency guard (PL-03): never return ROUTE_NO_OP with scheduled tests or targets.
        if route == WorkflowRoute.ROUTE_NO_OP:
            if decision.target_symbols:
                route = WorkflowRoute.ROUTE_TO_TEST_GENERATION
            elif existing_tests_to_run:
                route = WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION

        # Compute deterministic audit hash
        decision_hash = compute_decision_hash(
            source_tree_hash=snapshot.source_tree_hash,
            route=route,
            target_symbols=decision.target_symbols,
            existing_tests_to_run=existing_tests_to_run,
            rationale=rationale,
        )

        return ExecutionPlan(
            plan_id=str(uuid.uuid4()),
            route=route,
            rationale=rationale,
            target_symbols=decision.target_symbols,
            existing_tests_to_run=existing_tests_to_run,
            decision_hash=decision_hash,
        )
