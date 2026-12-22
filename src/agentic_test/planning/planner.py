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
)
from agentic_test.planning.rules import (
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
        if (
            baseline_coverage is not None
            and not baseline_coverage.collection_failed
            and all_actionable_symbols
        ):
            cov_by_file: Dict[str, Tuple[Tuple[int, Tuple[str, ...]], ...]] = {
                _norm_posix(entry.file_path): entry.line_contexts
                for entry in baseline_coverage.files
            }
            for sym in all_actionable_symbols:
                if sym.body_start_line is None:
                    continue
                body_start = sym.body_start_line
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

        # Safe fallback when baseline collection fails (exit code 2):
        # never fabricate symbol association; ensure affected existing tests still run.
        existing_tests_to_run = decision.existing_tests_to_run
        rationale = decision.rationale
        if (
            baseline_coverage is not None
            and baseline_coverage.collection_failed
            and snapshot.existing_test_files
            and not existing_tests_to_run
        ):
            ignored_set = {_norm_posix(p) for p in baseline_coverage.ignored_test_files}
            fallback_tests = tuple(
                sorted(
                    {
                        p
                        for p in (
                            tuple(snapshot.modified_test_files)
                            if snapshot.modified_test_files
                            else snapshot.existing_test_files
                        )
                        if _norm_posix(p) not in ignored_set
                    },
                    key=lambda p: p.as_posix(),
                )
            )
            if fallback_tests:
                existing_tests_to_run = fallback_tests
                rationale = (
                    f"{rationale} [baseline collection failed (exit_code={baseline_coverage.exit_code}); "
                    f"falling back to {len(fallback_tests)} existing test file(s) without fabricated associations]"
                )

        # Compute deterministic audit hash
        decision_hash = compute_decision_hash(
            source_tree_hash=snapshot.source_tree_hash,
            route=decision.route,
            target_symbols=decision.target_symbols,
            existing_tests_to_run=existing_tests_to_run,
            rationale=rationale,
        )

        return ExecutionPlan(
            plan_id=str(uuid.uuid4()),
            route=decision.route,
            rationale=rationale,
            target_symbols=decision.target_symbols,
            existing_tests_to_run=existing_tests_to_run,
            decision_hash=decision_hash,
        )
