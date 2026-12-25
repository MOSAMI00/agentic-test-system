"""
Deterministic routing rules and helper calculations for the Planning Subsystem.
Stage 3 Section 4.4.4.2 & Stage 2 Section 4.3.1.2.
Pure Python logic enforcing INV-03 (Zero-LLM Gate).
"""

from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import posixpath
from typing import Collection, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from agentic_test.core.models import (
    DiffHunk,
    SymbolContract,
    SymbolType,
    WorkflowRoute,
)

NON_CODE_EXTENSIONS: FrozenSet[str] = frozenset({
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".xml",
    ".csv",
    ".tsv",
    ".ini",
    ".cfg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".lock",
    ".gitignore",
    ".gitattributes",
})


PYTHON_CODE_EXTENSIONS: FrozenSet[str] = frozenset({".py", ".pyi"})

ROOT_TEST_RUNNER_CONFIGS: FrozenSet[str] = frozenset({
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "tox.ini",
    ".coveragerc",
})


def _is_python_code_path(path: Path) -> bool:
    """Checks Python suffix (.py / .pyi) before any leading-dot rule (PL-07)."""
    name = path.name.lower()
    return any(name.endswith(ext) for ext in PYTHON_CODE_EXTENSIONS)


def _is_root_test_runner_config_path(path: Path) -> bool:
    """True iff canonical repository-relative path has no directory component and is a root config (OD-05 = A)."""
    s = path.as_posix().replace("\\", "/").strip()
    while "//" in s:
        s = s.replace("//", "/")
    if s.startswith("/workspace/src/"):
        s = s[len("/workspace/src/"):]
    if not s:
        return False
    norm = posixpath.normpath(s)
    if norm in ("", ".", "..") or norm.startswith("../") or "/" in norm:
        return False
    return norm.lower() in ROOT_TEST_RUNNER_CONFIGS


def is_root_test_runner_config_hunk(hunk: DiffHunk) -> bool:
    """Returns True if either file_path or old_file_path is a root test-runner config (OD-05 = A)."""
    paths = [hunk.file_path]
    if hunk.old_file_path is not None:
        paths.append(hunk.old_file_path)
    return any(_is_root_test_runner_config_path(p) for p in paths)


def is_non_code_hunk(hunk: DiffHunk) -> bool:
    """
    Returns True if the diff hunk modifies strictly non-code files (PL-07, PL-15, OD-05 = A).
    - Checks both file_path and old_file_path.
    - Checks .py / .pyi suffix before any leading-dot rule (so .hidden.py and py->txt renames are code).
    - Root test-runner configs are test-infrastructure changes, not non-code.
    - All other non-Python files (including Dockerfile, Makefile, LICENSE, .sh, .sql, .css,
      .gitignore, and nested pyproject.toml) are non-code (Rule P2).
    """
    paths = [hunk.file_path]
    if hunk.old_file_path is not None:
        paths.append(hunk.old_file_path)
    if any(_is_python_code_path(p) for p in paths):
        return False
    if any(_is_root_test_runner_config_path(p) for p in paths):
        return False
    return True


def are_all_hunks_non_code(diff_hunks: Sequence[DiffHunk]) -> bool:
    """Returns True if all diff hunks modify strictly non-code files."""
    if not diff_hunks:
        return False
    return all(is_non_code_hunk(h) for h in diff_hunks)


def symbol_sort_key(s: SymbolContract) -> Tuple[int, str, int, str]:
    """
    Deterministic structural fallback ordering sort key.
    Stage 2 Section 4.3.2.2 UC-02 Step 5 (functions first, followed by classes/methods).
    Ties broken by POSIX file path, starting line, and qualified_name.
    """
    if s.symbol_type == SymbolType.FUNCTION:
        type_priority = 0
    elif s.symbol_type == SymbolType.CLASS:
        type_priority = 1
    elif s.symbol_type == SymbolType.METHOD:
        type_priority = 2
    else:
        type_priority = 3

    return (
        type_priority,
        s.file_path.as_posix(),
        s.line_range[0],
        s.qualified_name,
    )


def _canonical_symbol_file_posix(path: Path) -> str:
    """Pure WP-02-compatible canonical POSIX path string for SymbolContract deduplication (PL-17)."""
    s = path.as_posix().replace("\\", "/").strip()
    while "//" in s:
        s = s.replace("//", "/")
    if s.startswith("/workspace/src/"):
        s = s[len("/workspace/src/"):]
    return posixpath.normpath(s) if s else ""


def _symbol_contract_dedup_key(
    sym: SymbolContract,
) -> Tuple[str, str, SymbolType, Tuple[int, int], str, Optional[int]]:
    """
    Exact-duplicate identity key (PL-17):
    (qualified_name, canonical_file_path, symbol_type, line_range, signature, body_start_line).
    """
    return (
        sym.qualified_name,
        _canonical_symbol_file_posix(sym.file_path),
        sym.symbol_type,
        sym.line_range,
        sym.signature,
        sym.body_start_line,
    )


def _deduplicate_symbol_contracts(
    symbols: Sequence[SymbolContract],
) -> Tuple[Tuple[SymbolContract, ...], Tuple[str, ...]]:
    """
    Collapses exact duplicate SymbolContract entries deterministically (PL-17).
    Under OD-09 = B, keeps conflicting entries (same qualified_name, differing
    structural fields) separately targetable and returns sorted conflicting qualified names.
    """
    seen_keys: Set[Tuple[str, str, SymbolType, Tuple[int, int], str, Optional[int]]] = set()
    keys_by_qname: Dict[str, Set[Tuple[str, str, SymbolType, Tuple[int, int], str, Optional[int]]]] = {}
    unique_symbols: List[SymbolContract] = []

    for sym in symbols:
        key = _symbol_contract_dedup_key(sym)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_symbols.append(sym)
        keys_by_qname.setdefault(sym.qualified_name, set()).add(key)

    conflicting_names = tuple(
        sorted(qname for qname, keys in keys_by_qname.items() if len(keys) > 1)
    )
    return tuple(unique_symbols), conflicting_names


def _is_direct_child_method(cls_sym: SymbolContract, other: SymbolContract) -> bool:
    """
    Returns True if `other` is a direct child METHOD of `cls_sym` in the same
    canonical repository-relative file (PL-06).

    A direct suffix is either:
    - exactly one further segment (e.g. 'Outer.run'), or
    - a literal property accessor '<name>.getter', '<name>.setter', or '<name>.deleter'.
    Nested class methods such as 'Outer.Inner.m' are never direct children of 'Outer'.
    """
    if other.symbol_type != SymbolType.METHOD:
        return False
    if _canonical_symbol_file_posix(cls_sym.file_path) != _canonical_symbol_file_posix(other.file_path):
        return False
    prefix = f"{cls_sym.qualified_name}."
    if not other.qualified_name.startswith(prefix):
        return False
    suffix = other.qualified_name[len(prefix):]
    parts = suffix.split(".")
    if len(parts) == 1:
        return bool(parts[0])
    if len(parts) == 2:
        return bool(parts[0]) and parts[1] in ("getter", "setter", "deleter")
    return False


def _append_conflict_note(rationale: str, conflicting_names: Sequence[str]) -> str:
    if not conflicting_names:
        return rationale
    joined = ", ".join(sorted(set(conflicting_names)))
    return (
        f"{rationale} [OD-09=B: kept {len(set(conflicting_names))} conflicting symbol contracts "
        f"separately: {joined}]"
    )


def order_symbols_structurally(symbols: Collection[SymbolContract]) -> Tuple[SymbolContract, ...]:
    """
    Sorts symbol contracts deterministically using cycle-safe topological ordering
    (Kahn's algorithm with a min-heap keyed on ``symbol_sort_key``) so independent
    callees come before dependent callers within the target set (PL-11 / UC-02 Step 5).

    - Parses ``SymbolContract.dependencies`` entries of the form
      ``"pkg.mod.callee: signature"`` or ``"pkg.mod.callee"`` using exact qualified
      name matching (the segment before the first ``:``, stripped).
    - No bare-name, suffix, or basename guessing.
    - Dependencies outside the target set create no edges.
    - Output is identical to ``symbol_sort_key`` when there are no inter-target dependencies.
    - Cycles break deterministically by ``symbol_sort_key``.
    - Output is independent of input order.
    """
    items = sorted(symbols, key=symbol_sort_key)
    n = len(items)
    if n <= 1:
        return tuple(items)

    # Map exact qualified names to all indices in `items` (supports OD-09=B conflicting entries).
    indices_by_qname: Dict[str, List[int]] = {}
    for idx, sym in enumerate(items):
        indices_by_qname.setdefault(sym.qualified_name, []).append(idx)

    adj: List[Set[int]] = [set() for _ in range(n)]
    in_degree: List[int] = [0] * n

    for caller_idx, sym in enumerate(items):
        for raw_dep in sym.dependencies:
            dep_qname = raw_dep.split(":", 1)[0].strip()
            if not dep_qname:
                continue
            for callee_idx in indices_by_qname.get(dep_qname, ()):
                if callee_idx == caller_idx:
                    continue
                if caller_idx not in adj[callee_idx]:
                    adj[callee_idx].add(caller_idx)
                    in_degree[caller_idx] += 1

    ready_heap: List[Tuple[Tuple[int, str, int, str], int]] = [
        (symbol_sort_key(items[i]), i) for i in range(n) if in_degree[i] == 0
    ]
    heapq.heapify(ready_heap)

    emitted: List[bool] = [False] * n
    result: List[SymbolContract] = []

    while len(result) < n:
        if ready_heap:
            _, cur = heapq.heappop(ready_heap)
            if emitted[cur]:
                continue
        else:
            # Deterministic cycle breaker: pick the smallest unemitted symbol_sort_key.
            cur = next(i for i in range(n) if not emitted[i])
        emitted[cur] = True
        result.append(items[cur])
        for nxt in adj[cur]:
            if emitted[nxt]:
                continue
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(ready_heap, (symbol_sort_key(items[nxt]), nxt))

    return tuple(result)


def compute_decision_hash(
    source_tree_hash: str,
    route: WorkflowRoute,
    rationale: str = "",
    target_symbols: Sequence[SymbolContract] = (),
    existing_tests_to_run: Sequence[Path] = (),
) -> str:
    """
    Computes deterministic SHA-256 decision hash over canonical JSON representation
    of the structural decision determinants (PL-12, PL-18, OD-08 = A).

    The ``rationale`` parameter is retained solely for caller compatibility and
    no longer affects the digest. Path separators are normalized explicitly
    (``\\`` -> ``/``) so Linux and Windows produce identical digests, and
    ``existing_tests`` are sorted and deduplicated. ``target_symbols`` stays
    order-sensitive to reflect PL-11 ordering.
    """
    _ = rationale
    payload = {
        "existing_tests": sorted({p.as_posix().replace("\\", "/") for p in existing_tests_to_run}),
        "route": route.value,
        "source_tree_hash": source_tree_hash.lower(),
        "target_symbols": [
            f"{s.qualified_name}:{s.file_path.as_posix().replace(chr(92), '/')}:{s.line_range[0]}-{s.line_range[1]}"
            for s in target_symbols
        ],
    }
    canonical_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


@dataclass(frozen=True)
class RoutingDecision:
    """Immutable container for the result of deterministic precedence evaluation (NFR-06, PL-13)."""

    route: WorkflowRoute
    rationale: str
    target_symbols: Tuple[SymbolContract, ...]
    existing_tests_to_run: Tuple[Path, ...]


def evaluate_precedence_rules(
    diff_hunks: Sequence[DiffHunk],
    affected_symbols: Sequence[SymbolContract],
    positively_associated_symbols: Set[str],
    symbol_to_test_files: Dict[str, Set[Path]],
    deleted_symbols: Sequence[SymbolContract] = (),
    modified_test_files: Sequence[Path] = (),
    indirect_affected_symbols: Sequence[SymbolContract] = (),
) -> RoutingDecision:
    """
    Evaluates precedence rules in strict authoritative priority order:
    P1 -> P2 -> Decision 1 -> P3 -> P4.

    Args:
        diff_hunks: Sequence of unified diff change hunks.
        affected_symbols: Sequence of surviving SymbolContract records overlapping diff hunks.
        positively_associated_symbols: Set of symbol qualified names with positive test associations.
        symbol_to_test_files: Mapping from symbol qualified name to distinct test paths with positive evidence.
        deleted_symbols: Sequence of SymbolContract records deleted in the working tree diff.

    Returns:
        RoutingDecision detailing route, rationale, target symbols, and existing tests to run.
    """
    # Rule P1: Clean working tree
    if len(diff_hunks) == 0:
        return RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale="Clean working tree: zero modifications detected",
            target_symbols=(),
            existing_tests_to_run=(),
        )

    # Rule P2: Non-code modifications only
    if are_all_hunks_non_code(diff_hunks):
        return RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale="Non-code modifications only: changes restricted to documentation or configuration files",
            target_symbols=(),
            existing_tests_to_run=(),
        )

    # PL-17 (OD-09 = B): Deduplicate exact SymbolContract duplicates before partitioning/sorting.
    # Surviving contracts win over deleted entries sharing the same qualified_name (matches WP-03).
    dedup_affected, affected_conflicts = _deduplicate_symbol_contracts(affected_symbols)
    dedup_deleted_raw, deleted_conflicts = _deduplicate_symbol_contracts(deleted_symbols)
    surviving_qnames = {s.qualified_name for s in dedup_affected}
    dedup_deleted = tuple(s for s in dedup_deleted_raw if s.qualified_name not in surviving_qnames)
    all_conflicts = tuple(sorted(set(affected_conflicts) | set(deleted_conflicts)))

    # Partition surviving affected symbols into covered vs uncovered
    surviving_covered: List[SymbolContract] = []
    surviving_uncovered: List[SymbolContract] = []
    for sym in dedup_affected:
        if sym.qualified_name in positively_associated_symbols:
            surviving_covered.append(sym)
        else:
            surviving_uncovered.append(sym)

    # Partition deleted symbols into regression (covered) vs unreferenced (uncovered)
    deleted_covered: List[SymbolContract] = []
    deleted_uncovered: List[SymbolContract] = []
    for sym in dedup_deleted:
        if sym.qualified_name in positively_associated_symbols:
            deleted_covered.append(sym)
        else:
            deleted_uncovered.append(sym)

    modified_test_set: Set[Path] = set(modified_test_files)
    indirect_covered_tests: Set[Path] = set()
    for sym in indirect_affected_symbols:
        if sym.qualified_name in positively_associated_symbols:
            indirect_covered_tests.update(symbol_to_test_files.get(sym.qualified_name, set()))

    # Decision 1 & Deleted Callable handling when zero surviving affected symbols exist
    if len(dedup_affected) == 0:
        # Case A: Neither surviving nor deleted callable symbols exist
        if len(dedup_deleted) == 0:
            if modified_test_set or indirect_covered_tests:
                combined_tests = modified_test_set | indirect_covered_tests
                return RoutingDecision(
                    route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
                    rationale=f"Test-only or indirect upstream modifications detected: executing {len(combined_tests)} affected existing test file(s)",
                    target_symbols=(),
                    existing_tests_to_run=tuple(sorted(combined_tests, key=lambda p: p.as_posix())),
                )
            return RoutingDecision(
                route=WorkflowRoute.ROUTE_NO_OP,
                rationale="Python modifications contain no affected callable symbols",
                target_symbols=(),
                existing_tests_to_run=(),
            )

        # Case B: Deleted callables possess positive test associations (regression execution required)
        if len(deleted_covered) > 0:
            tests_to_run: Set[Path] = set(modified_test_set) | indirect_covered_tests
            for sym in deleted_covered:
                tests_to_run.update(symbol_to_test_files.get(sym.qualified_name, set()))

            return RoutingDecision(
                route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
                rationale=_append_conflict_note(
                    f"Deleted callables detected with positive test associations: regression execution for {len(deleted_covered)} deleted symbol(s)",
                    all_conflicts,
                ),
                target_symbols=(),
                existing_tests_to_run=tuple(sorted(tests_to_run, key=lambda p: p.as_posix())),
            )

        # Case C: All deleted callables are uncovered by existing tests (dead-code deletion)
        if modified_test_set or indirect_covered_tests:
            combined_deleted_tests = modified_test_set | indirect_covered_tests
            return RoutingDecision(
                route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
                rationale=_append_conflict_note(
                    f"Deleted callables have no direct associated tests; executing {len(combined_deleted_tests)} modified or upstream regression test file(s)",
                    all_conflicts,
                ),
                target_symbols=(),
                existing_tests_to_run=tuple(sorted(combined_deleted_tests, key=lambda p: p.as_posix())),
            )
        return RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale=_append_conflict_note(
                f"Python modifications contain no surviving affected callable symbols; {len(deleted_uncovered)} deleted symbol(s) have no associated tests (dead-code deletion)",
                all_conflicts,
            ),
            target_symbols=(),
            existing_tests_to_run=(),
        )

    # PL-06 (OD-10 = A): In Diff mode, skip an uncovered CLASS whenever any direct child METHOD
    # of the same canonical file is in dedup_affected (applied after WP-04 exact deduplication).
    diff_classes_with_methods: Set[Tuple[str, str]] = set()
    for sym in dedup_affected:
        if sym.symbol_type == SymbolType.CLASS and any(
            _is_direct_child_method(sym, other) for other in dedup_affected
        ):
            diff_classes_with_methods.add(
                (sym.qualified_name, _canonical_symbol_file_posix(sym.file_path))
            )

    # PL-04 (OD-04 = A): Exclude runtime-non-executable declarative stubs after WP-04b
    # class suppression (which uses dedup_affected BEFORE stub exclusion so a Protocol
    # class whose method stubs are excluded is never re-targeted).
    excluded_stub_count = 0
    effective_uncovered: List[SymbolContract] = []
    for sym in surviving_uncovered:
        if (
            sym.symbol_type == SymbolType.CLASS
            and (sym.qualified_name, _canonical_symbol_file_posix(sym.file_path))
            in diff_classes_with_methods
        ):
            continue
        if sym.is_declarative_stub:
            excluded_stub_count += 1
            continue
        effective_uncovered.append(sym)

    stub_note = (
        f" (excluded {excluded_stub_count} declarative stub(s))"
        if excluded_stub_count > 0
        else ""
    )

    # Rule P3: All surviving affected symbols covered (or uncovered CLASS suppressed / stubs excluded)
    if len(effective_uncovered) == 0:
        tests_to_run_p3: Set[Path] = set(modified_test_set) | indirect_covered_tests
        for sym in surviving_covered:
            tests_to_run_p3.update(symbol_to_test_files.get(sym.qualified_name, set()))
        for sym in deleted_covered:
            tests_to_run_p3.update(symbol_to_test_files.get(sym.qualified_name, set()))

        if (
            len(tests_to_run_p3) == 0
            and len(surviving_covered) == 0
            and len(deleted_covered) == 0
            and excluded_stub_count > 0
        ):
            return RoutingDecision(
                route=WorkflowRoute.ROUTE_NO_OP,
                rationale=_append_conflict_note(
                    f"All affected symbols are non-executable declarative stubs{stub_note}",
                    all_conflicts,
                ),
                target_symbols=(),
                existing_tests_to_run=(),
            )

        if len(deleted_covered) > 0:
            p3_rationale = (
                f"All {len(dedup_affected)} surviving affected symbols possess positive test associations, "
                f"plus {len(deleted_covered)} deleted symbol(s) with regression tests: regression execution{stub_note}"
            )
        else:
            p3_rationale = (
                f"All {len(dedup_affected)} affected symbols possess positive test associations: "
                f"regression execution{stub_note}"
            )

        return RoutingDecision(
            route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
            rationale=_append_conflict_note(p3_rationale, all_conflicts),
            target_symbols=(),
            existing_tests_to_run=tuple(sorted(tests_to_run_p3, key=lambda p: p.as_posix())),
        )

    # Rule P4: At least one surviving affected symbol lacks positive static test association
    # Target symbols: ONLY surviving uncovered affected symbols, ordered structurally.
    # Deleted symbols and indirect upstream callers are strictly excluded from target_symbols (INV-03 / Constraint 7).
    ordered_target_symbols = order_symbols_structurally(effective_uncovered)

    regression_tests: Set[Path] = set(modified_test_set) | indirect_covered_tests
    for sym in surviving_covered:
        regression_tests.update(symbol_to_test_files.get(sym.qualified_name, set()))
    for sym in deleted_covered:
        regression_tests.update(symbol_to_test_files.get(sym.qualified_name, set()))

    if len(deleted_covered) > 0:
        p4_rationale = (
            f"Uncovered affected symbols detected: test generation required for {len(effective_uncovered)} of "
            f"{len(dedup_affected)} symbols; {len(deleted_covered)} deleted symbol(s) included in regression tests{stub_note}"
        )
    else:
        p4_rationale = (
            f"Uncovered affected symbols detected: test generation required for {len(effective_uncovered)} of "
            f"{len(dedup_affected)} symbols{stub_note}"
        )

    return RoutingDecision(
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale=_append_conflict_note(p4_rationale, all_conflicts),
        target_symbols=ordered_target_symbols,
        existing_tests_to_run=tuple(sorted(regression_tests, key=lambda p: p.as_posix())),
    )


def evaluate_bootstrap_rules(
    all_symbols: Sequence[SymbolContract],
    positively_associated_symbols: Set[str],
    symbol_to_test_files: Dict[str, Set[Path]],
    max_bootstrap_targets: int = 5,
) -> RoutingDecision:
    """
    Evaluates cold-start bootstrap mode routing across repository symbols independently of diff hunks.

    Args:
        all_symbols: All parsed public application symbols discovered in repository.
        positively_associated_symbols: Set of symbol qualified names with positive test associations.
        symbol_to_test_files: Mapping from symbol qualified name to distinct test paths with positive evidence.
        max_bootstrap_targets: Maximum number of uncovered targets to select for generation (default: 5).

    Returns:
        RoutingDecision detailing route, rationale, target symbols, and existing tests to run.
    """
    if (
        isinstance(max_bootstrap_targets, bool)
        or not isinstance(max_bootstrap_targets, int)
        or max_bootstrap_targets < 1
    ):
        raise ValueError(
            f"max_bootstrap_targets must be a non-bool int >= 1, got {max_bootstrap_targets!r}"
        )

    # PL-17 (OD-09 = B): Deduplicate exact SymbolContract duplicates BEFORE partitioning, sorting, and capping.
    dedup_all, all_conflicts = _deduplicate_symbol_contracts(all_symbols)

    if len(dedup_all) == 0:
        return RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale="Bootstrap scan found no application symbols in repository",
            target_symbols=(),
            existing_tests_to_run=(),
        )

    # PL-06 / A-05a: Avoid redundantly targeting enclosing CLASS symbols when direct child methods
    # exist in the same canonical file (applied before sorting and max_bootstrap_targets slicing).
    classes_with_methods: Set[Tuple[str, str]] = set()
    for sym in dedup_all:
        if sym.symbol_type == SymbolType.CLASS and any(
            _is_direct_child_method(sym, other) for other in dedup_all
        ):
            classes_with_methods.add(
                (sym.qualified_name, _canonical_symbol_file_posix(sym.file_path))
            )

    covered: List[SymbolContract] = []
    uncovered: List[SymbolContract] = []
    boot_excluded_stubs = 0
    for sym in dedup_all:
        if (
            sym.symbol_type == SymbolType.CLASS
            and (sym.qualified_name, _canonical_symbol_file_posix(sym.file_path))
            in classes_with_methods
        ):
            continue
        if sym.is_declarative_stub:
            boot_excluded_stubs += 1
            continue
        if sym.qualified_name in positively_associated_symbols:
            covered.append(sym)
        else:
            uncovered.append(sym)

    boot_stub_note = (
        f" (excluded {boot_excluded_stubs} declarative stub(s))"
        if boot_excluded_stubs > 0
        else ""
    )

    if len(uncovered) == 0:
        evaluable_count = len(covered)
        return RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale=_append_conflict_note(
                f"Bootstrap scan complete: all {evaluable_count} application symbols possess positive test associations{boot_stub_note}",
                all_conflicts,
            ),
            target_symbols=(),
            existing_tests_to_run=(),
        )

    ordered_targets = order_symbols_structurally(uncovered)
    ordered_targets = ordered_targets[:max_bootstrap_targets]

    regression_tests: Set[Path] = set()
    for sym in covered:
        regression_tests.update(symbol_to_test_files.get(sym.qualified_name, set()))

    rationale = _append_conflict_note(
        f"Bootstrap mode: test generation scheduled for {len(ordered_targets)} "
        f"uncovered symbol(s) out of {len(uncovered)} total uncovered{boot_stub_note}",
        all_conflicts,
    )

    return RoutingDecision(
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale=rationale,
        target_symbols=ordered_targets,
        existing_tests_to_run=tuple(sorted(regression_tests, key=lambda p: p.as_posix())),
    )
