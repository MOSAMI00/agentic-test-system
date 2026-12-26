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
import posixpath
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple
import uuid

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    ExecutionPlan,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.planning.rules import (
    are_all_hunks_non_code,
    compute_decision_hash,
    evaluate_bootstrap_rules,
    evaluate_precedence_rules,
    is_root_test_runner_config_hunk,
)


def _canonical_rel_posix(raw: str, repo_root_posix: Optional[str] = None) -> Optional[str]:
    """
    Pure in-memory canonicalization of a repository-relative POSIX path (PL-05).
    - Normalizes backslashes, repeated slashes, './' segments, and internal 'a/../b'.
    - Strips leading '/workspace/src/' once when present, or the explicit repo_root_posix
      prefix when matching an in-repository absolute path string (zero filesystem access).
    - Rejects empty strings, remaining absolute paths, drive-letter paths, and '..' escapes.
    - Performs zero filesystem access and zero basename guessing.
    """
    s = raw.replace("\\", "/").strip()
    if not s:
        return None
    while "//" in s:
        s = s.replace("//", "/")
    if s.startswith("/workspace/src/"):
        s = s[len("/workspace/src/"):]
    elif repo_root_posix:
        root_norm = repo_root_posix.replace("\\", "/").rstrip("/")
        while "//" in root_norm:
            root_norm = root_norm.replace("//", "/")
        prefix = f"{root_norm}/"
        if root_norm and s.startswith(prefix):
            s = s[len(prefix):]
    if not s or s.startswith("/"):
        return None
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return None
    norm = posixpath.normpath(s)
    if norm in ("", ".", "..") or norm.startswith("../"):
        return None
    return norm


def _symbol_cov_keys(sym: SymbolContract, source_roots: Sequence[Path]) -> Set[str]:
    """Candidate normalized paths matching coverage.json keys for a symbol's file."""
    base = _canonical_rel_posix(sym.file_path.as_posix())
    if base is None:
        return set()
    keys = {base}
    for root in source_roots:
        r_str = _canonical_rel_posix(root.as_posix())
        if r_str:
            prefix = f"{r_str}/"
            if base.startswith(prefix):
                keys.add(base[len(prefix):])
            else:
                keys.add(f"{r_str}/{base}")
    return keys


def _build_test_path_index(
    existing_test_files: Sequence[Path],
    source_roots: Sequence[Path],
    repo_root_posix: Optional[str] = None,
) -> Dict[str, Set[Path]]:
    """
    Indexes canonical existing test files by exact normalized POSIX path and
    source_roots-stripped projections (PL-05, PL-19 / OD-06 = A).
    Never indexes by basename.
    """
    index: Dict[str, Set[Path]] = defaultdict(set)
    for tf in existing_test_files:
        norm_tf = _canonical_rel_posix(tf.as_posix(), repo_root_posix=repo_root_posix)
        if norm_tf is None:
            continue
        index[norm_tf].add(tf)
        for root in source_roots:
            r_str = _canonical_rel_posix(root.as_posix(), repo_root_posix=repo_root_posix)
            if r_str:
                prefix = f"{r_str}/"
                if norm_tf.startswith(prefix):
                    stripped = norm_tf[len(prefix):]
                    if stripped:
                        index[stripped].add(tf)
    return index


def _extract_test_file_from_run_context(
    context: str,
    repo_root_posix: Optional[str] = None,
) -> Optional[str]:
    """
    Extracts canonical normalized repository-relative test file path from a pytest-cov
    dynamic context string (PL-05). Accepts ONLY '|run' contexts (rejects '' import-time
    and '|setup' / '|teardown' contexts). Preserves parametrized IDs containing '::'
    inside brackets (e.g. 'tests/test_x.py::test_fn[a::b]|run').
    """
    if not context.endswith("|run"):
        return None
    node_id = context[:-4]
    if "::" in node_id:
        test_file_str = node_id.split("::", 1)[0]
    else:
        test_file_str = node_id
    return _canonical_rel_posix(test_file_str, repo_root_posix=repo_root_posix)


def _derive_module_name_from_path(
    file_path: Path,
    source_roots: Sequence[Path],
    repo_root_posix: Optional[str] = None,
) -> Optional[str]:
    """Pure in-memory Python module name derivation from a repository-relative path (PL-02, PL-09)."""
    norm = _canonical_rel_posix(file_path.as_posix(), repo_root_posix=repo_root_posix)
    if norm is None or not (norm.endswith(".py") or norm.endswith(".pyi")):
        return None
    parts = norm.split("/")
    best_prefix_len = 0
    for root in source_roots:
        r_str = _canonical_rel_posix(root.as_posix(), repo_root_posix=repo_root_posix)
        if not r_str:
            continue
        r_parts = r_str.split("/")
        if len(parts) > len(r_parts) and parts[: len(r_parts)] == r_parts:
            if len(r_parts) > best_prefix_len:
                best_prefix_len = len(r_parts)
    if best_prefix_len:
        parts = parts[best_prefix_len:]
    if not parts:
        return None
    last = parts[-1]
    if last in ("__init__.py", "__init__.pyi"):
        parts = parts[:-1]
        if not parts:
            return None
        return ".".join(parts)
    stem = last[:-4] if last.endswith(".pyi") else last[:-3]
    if not stem:
        return None
    return ".".join([*parts[:-1], stem])


def _is_test_file_path(norm_path: str) -> bool:
    name = norm_path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py")


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _extract_added_lines_from_hunk(hunk: DiffHunk) -> Set[int]:
    """
    Structurally extracts 1-indexed new-file line numbers added ('+') in a DiffHunk (PL-01).
    - Starts at hunk.new_start and resets on each '@@ ... +N... @@' header.
    - '+' lines emit current new-file line and increment (never checks '+++' inside a body).
    - ' ' context lines increment; '-' lines and '\\ No newline' markers do not.
    """
    if not hunk.content:
        return set()
    added: Set[int] = set()
    cur_new = hunk.new_start
    for line in hunk.content.splitlines():
        header_match = _HUNK_HEADER_RE.match(line)
        if header_match is not None:
            cur_new = int(header_match.group(1))
            continue
        if line.startswith("\\"):
            continue
        if line.startswith("+"):
            added.add(cur_new)
            cur_new += 1
        elif line.startswith(" "):
            cur_new += 1
    return added


def _qualified_import_targets_for_symbol(sym: SymbolContract) -> Set[str]:
    """
    Exact qualified import targets for a deleted or contract-changed symbol (PL-02, PL-09).
    Never emits bare symbol basenames.
    """
    targets: Set[str] = set()
    qname = sym.qualified_name
    if "." in qname:
        targets.add(qname)
        if sym.symbol_type == SymbolType.METHOD:
            enclosing = qname.rsplit(".", 1)[0]
            if "." in enclosing:
                targets.add(enclosing)
    elif sym.symbol_type == SymbolType.MODULE and qname:
        targets.add(qname)
    return targets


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

        repo_root_posix = snapshot.repo_path.as_posix()

        # Single unified ignored-test set (PL-14): takes precedence across every source route.
        ignored_set: Set[str] = set()
        if baseline_coverage is not None:
            for ignored_path in baseline_coverage.ignored_test_files:
                norm_ignored = _canonical_rel_posix(
                    ignored_path.as_posix(),
                    repo_root_posix=repo_root_posix,
                )
                if norm_ignored is not None:
                    ignored_set.add(norm_ignored)

        filtered_modified_test_files = tuple(
            p
            for p in snapshot.modified_test_files
            if (
                _canonical_rel_posix(p.as_posix(), repo_root_posix=repo_root_posix)
                not in ignored_set
            )
        )

        positively_associated_symbols: Set[str] = set()
        symbol_to_test_files: Dict[str, Set[Path]] = defaultdict(set)
        partial_coverage_regression_tests: Set[Path] = set()
        rejected_ambiguous_keys: Set[str] = set()
        rejected_unmatched_keys: Set[str] = set()

        if bootstrap:
            all_actionable_symbols: List[SymbolContract] = list(snapshot.all_symbols)
        else:
            # PL-02: NEVER match deleted_symbols historical line numbers against current-tree coverage.
            all_actionable_symbols = (
                list(snapshot.affected_symbols)
                + list(snapshot.indirect_affected_symbols)
            )

        test_path_index = _build_test_path_index(
            snapshot.existing_test_files,
            snapshot.project_layout.source_roots,
            repo_root_posix=repo_root_posix,
        )

        # Match dynamic '|run' contexts strictly against executable body lines [body_start_line, end_line]
        # PL-08: fall back to line_range[0] when body_start_line is None (strict '|run'-only rule preserved).
        if (
            baseline_coverage is not None
            and not baseline_unusable
            and all_actionable_symbols
        ):
            # PL-05: merge colliding normalized cov_by_file entries deterministically.
            # PL-01 (OD-02 = A): merge missing_lines; if any colliding entry is None, merged is None.
            cov_by_file_merged: Dict[str, Dict[int, Set[str]]] = defaultdict(lambda: defaultdict(set))
            missing_by_file_merged: Dict[str, Optional[Set[int]]] = {}
            for entry in baseline_coverage.files:
                norm_file = _canonical_rel_posix(entry.file_path.as_posix())
                if norm_file is None:
                    continue
                for line_no, ctxs in entry.line_contexts:
                    cov_by_file_merged[norm_file][line_no].update(ctxs)
                if norm_file not in missing_by_file_merged:
                    missing_by_file_merged[norm_file] = (
                        None if entry.missing_lines is None else set(entry.missing_lines)
                    )
                else:
                    existing_missing = missing_by_file_merged[norm_file]
                    if existing_missing is None or entry.missing_lines is None:
                        missing_by_file_merged[norm_file] = None
                    else:
                        existing_missing.update(entry.missing_lines)

            cov_by_file: Dict[str, Tuple[Tuple[int, Tuple[str, ...]], ...]] = {
                norm_file: tuple(
                    (ln, tuple(sorted(ctx_set)))
                    for ln, ctx_set in sorted(line_map.items())
                )
                for norm_file, line_map in cov_by_file_merged.items()
            }

            added_lines_by_file: Dict[str, Set[int]] = defaultdict(set)
            if not bootstrap:
                for hunk in snapshot.diff_hunks:
                    norm_hunk = _canonical_rel_posix(
                        hunk.file_path.as_posix(),
                        repo_root_posix=repo_root_posix,
                    )
                    if norm_hunk is not None:
                        added_lines_by_file[norm_hunk].update(_extract_added_lines_from_hunk(hunk))

            for sym in all_actionable_symbols:
                body_start = sym.body_start_line if sym.body_start_line is not None else sym.line_range[0]
                body_end = sym.line_range[1]
                if body_end < body_start:
                    continue

                matched_key: Optional[str] = None
                matched_line_contexts: Optional[Tuple[Tuple[int, Tuple[str, ...]], ...]] = None
                for key in sorted(_symbol_cov_keys(sym, snapshot.project_layout.source_roots)):
                    if key in cov_by_file:
                        matched_key = key
                        matched_line_contexts = cov_by_file[key]
                        break
                if matched_key is None or not matched_line_contexts:
                    continue

                # PL-06 / WP-08c (Finding A): Exclude same-file child method / nested class spans
                # strictly inside a CLASS symbol's line_range so child '|run' lines never cover
                # the parent CLASS. Inspect deduplicated union of snapshot.all_symbols and
                # all_actionable_symbols so unchanged children are excluded while incomplete or
                # synthetic snapshots keep working.
                child_spans_set: Set[Tuple[int, int]] = set()
                if sym.symbol_type == SymbolType.CLASS:
                    sym_norm_file = _canonical_rel_posix(
                        sym.file_path.as_posix(),
                        repo_root_posix=repo_root_posix,
                    )
                    cls_prefix = f"{sym.qualified_name}."
                    seen_child_candidates: Set[Tuple[str, str, Tuple[int, int]]] = set()
                    for other in (*snapshot.all_symbols, *all_actionable_symbols):
                        if other is sym or other.qualified_name == sym.qualified_name:
                            continue
                        if not other.qualified_name.startswith(cls_prefix):
                            continue
                        other_norm_file = _canonical_rel_posix(
                            other.file_path.as_posix(),
                            repo_root_posix=repo_root_posix,
                        )
                        if sym_norm_file is None or other_norm_file != sym_norm_file:
                            continue
                        cand_key = (other.qualified_name, other_norm_file, other.line_range)
                        if cand_key in seen_child_candidates:
                            continue
                        seen_child_candidates.add(cand_key)
                        if sym.line_range[0] <= other.line_range[0] and other.line_range[1] <= sym.line_range[1]:
                            child_spans_set.add(other.line_range)
                child_spans: List[Tuple[int, int]] = sorted(child_spans_set)

                # PL-01 (OD-02 = A): Determine whether any diff-added line inside the symbol's
                # own body is proven uncovered via missing_lines (never from |run absence alone).
                has_uncovered_added_line = False
                if not bootstrap:
                    matched_missing = missing_by_file_merged.get(matched_key)
                    if matched_missing:
                        sym_norm_path = _canonical_rel_posix(
                            sym.file_path.as_posix(),
                            repo_root_posix=repo_root_posix,
                        )
                        if sym_norm_path is not None:
                            added_for_sym = added_lines_by_file.get(sym_norm_path, set())
                            added_in_body = {
                                ln
                                for ln in added_for_sym
                                if body_start <= ln <= body_end
                                and not (child_spans and any(cs <= ln <= ce for cs, ce in child_spans))
                            }
                            if added_in_body & matched_missing:
                                has_uncovered_added_line = True

                for line_no, ctxs in matched_line_contexts:
                    if body_start <= line_no <= body_end:
                        if child_spans and any(cs <= line_no <= ce for cs, ce in child_spans):
                            continue
                        for ctx in ctxs:
                            extracted_key = _extract_test_file_from_run_context(
                                ctx,
                                repo_root_posix=repo_root_posix,
                            )
                            if extracted_key is None:
                                continue
                            # PL-19 (OD-06 = A): accept strictly 1 canonical match; reject 0 or >1.
                            matches = test_path_index.get(extracted_key, set())
                            if len(matches) == 1:
                                canonical_test_path = next(iter(matches))
                                norm_match = _canonical_rel_posix(
                                    canonical_test_path.as_posix(),
                                    repo_root_posix=repo_root_posix,
                                )
                                # PL-14: exclude ignored tests from |run associations too.
                                if norm_match in ignored_set:
                                    continue
                                if has_uncovered_added_line:
                                    # PL-01 partial coverage: keep existing regression test for
                                    # runnable symbols, but never for declarative stubs (CR-02).
                                    if not sym.is_declarative_stub:
                                        partial_coverage_regression_tests.add(canonical_test_path)
                                else:
                                    positively_associated_symbols.add(sym.qualified_name)
                                    symbol_to_test_files[sym.qualified_name].add(canonical_test_path)
                            elif len(matches) > 1:
                                rejected_ambiguous_keys.add(extracted_key)
                            else:
                                rejected_unmatched_keys.add(extracted_key)

        is_fast_static_exit = (not bootstrap) and (
            len(snapshot.diff_hunks) == 0 or are_all_hunks_non_code(snapshot.diff_hunks)
        )

        # PL-02 & PL-09: Static import-based regression-test selection.
        # STRICTLY regression selection evidence — NEVER added to positively_associated_symbols.
        deleted_import_tests_by_sym: Dict[str, Set[Path]] = defaultdict(set)
        extra_import_selected_tests: Set[Path] = set()
        if not bootstrap and not is_fast_static_exit and snapshot.test_imports:
            surviving_affected_names = {s.qualified_name for s in snapshot.affected_symbols}

            # Map each deleted symbol to its exact qualified import targets (PL-02).
            deleted_sym_targets: Dict[str, Set[str]] = {}
            deleted_module_targets: Set[str] = set()
            for sym in snapshot.deleted_symbols:
                if sym.qualified_name in surviving_affected_names:
                    continue
                tset = _qualified_import_targets_for_symbol(sym)
                if tset:
                    deleted_sym_targets[sym.qualified_name] = tset
            for hunk in snapshot.diff_hunks:
                if hunk.change_type == ChangeType.DELETED:
                    del_mod = _derive_module_name_from_path(
                        hunk.file_path,
                        snapshot.project_layout.source_roots,
                        repo_root_posix=repo_root_posix,
                    )
                    if del_mod:
                        deleted_module_targets.add(del_mod)

            # Non-body-only contract changes (PL-09): retain caller tests even with 0 |run lines.
            contract_change_targets: Set[str] = set()
            non_body_changed_names = {
                cc.qualified_name for cc in snapshot.contract_changes if not cc.is_body_only
            }
            if non_body_changed_names:
                for sym in snapshot.affected_symbols:
                    if sym.qualified_name in non_body_changed_names:
                        contract_change_targets.update(_qualified_import_targets_for_symbol(sym))
                for qname in non_body_changed_names:
                    if "." in qname:
                        contract_change_targets.add(qname)

            # Module-level constant / non-callable edits (PL-09):
            # when affected_symbols == () and deleted_symbols == (), schedule tests importing
            # any modified non-test Python module.
            module_edit_targets: Set[str] = set()
            if len(snapshot.affected_symbols) == 0 and len(snapshot.deleted_symbols) == 0:
                for hunk in snapshot.diff_hunks:
                    norm_hunk = _canonical_rel_posix(
                        hunk.file_path.as_posix(),
                        repo_root_posix=repo_root_posix,
                    )
                    if norm_hunk is None or _is_test_file_path(norm_hunk):
                        continue
                    mod_name = _derive_module_name_from_path(
                        hunk.file_path,
                        snapshot.project_layout.source_roots,
                        repo_root_posix=repo_root_posix,
                    )
                    if mod_name:
                        module_edit_targets.add(mod_name)
                    # WP-08c (Finding C): include old module identity for constant-only renames.
                    if (
                        hunk.change_type == ChangeType.RENAMED
                        and hunk.old_file_path is not None
                    ):
                        old_mod_name = _derive_module_name_from_path(
                            hunk.old_file_path,
                            snapshot.project_layout.source_roots,
                            repo_root_posix=repo_root_posix,
                        )
                        if old_mod_name:
                            module_edit_targets.add(old_mod_name)

            any_deleted_targets = (
                bool(deleted_sym_targets) or bool(deleted_module_targets)
            )
            if any_deleted_targets or contract_change_targets or module_edit_targets:
                for import_entry in snapshot.test_imports:
                    extracted_key = _canonical_rel_posix(
                        import_entry.test_file.as_posix(),
                        repo_root_posix=repo_root_posix,
                    )
                    if extracted_key is None:
                        continue
                    matches = test_path_index.get(extracted_key, set())
                    if len(matches) == 1:
                        canonical_test_path = next(iter(matches))
                        norm_match = _canonical_rel_posix(
                            canonical_test_path.as_posix(),
                            repo_root_posix=repo_root_posix,
                        )
                        if norm_match in ignored_set:
                            continue
                        imported_set = set(import_entry.imported_targets)
                        for del_qname, del_targets in deleted_sym_targets.items():
                            if imported_set & del_targets:
                                deleted_import_tests_by_sym[del_qname].add(canonical_test_path)
                        if deleted_module_targets and (imported_set & deleted_module_targets):
                            extra_import_selected_tests.add(canonical_test_path)
                        if contract_change_targets and (imported_set & contract_change_targets):
                            extra_import_selected_tests.add(canonical_test_path)
                        if module_edit_targets and (imported_set & module_edit_targets):
                            extra_import_selected_tests.add(canonical_test_path)
                    elif len(matches) > 1:
                        rejected_ambiguous_keys.add(extracted_key)
                    else:
                        rejected_unmatched_keys.add(extracted_key)

        # Evaluate rules: dedicated independent evaluation for bootstrap vs standard diff precedence
        if bootstrap:
            decision = evaluate_bootstrap_rules(
                all_symbols=snapshot.all_symbols,
                positively_associated_symbols=positively_associated_symbols,
                symbol_to_test_files=symbol_to_test_files,
                max_bootstrap_targets=max_targets,
            )
        else:
            # Keep positively_associated_symbols strictly |run-only; pass deleted-symbol
            # import matches in a separate evaluation set solely for deleted-callable routing/rationale.
            eval_positive = set(positively_associated_symbols)
            eval_symbol_to_tests: Dict[str, Set[Path]] = {
                k: set(v) for k, v in symbol_to_test_files.items()
            }
            for del_qname, del_tests in deleted_import_tests_by_sym.items():
                eval_positive.add(del_qname)
                eval_symbol_to_tests.setdefault(del_qname, set()).update(del_tests)

            decision = evaluate_precedence_rules(
                diff_hunks=snapshot.diff_hunks,
                affected_symbols=snapshot.affected_symbols,
                positively_associated_symbols=eval_positive,
                symbol_to_test_files=eval_symbol_to_tests,
                deleted_symbols=snapshot.deleted_symbols,
                modified_test_files=filtered_modified_test_files,
                indirect_affected_symbols=snapshot.indirect_affected_symbols,
            )

        # Safe fallback when baseline coverage is unusable (PL-03):
        # never fabricate symbol association; union non-ignored fallback tests
        # (outside Rule P1 clean tree and Rule P2 non-code exits).
        route = decision.route
        existing_tests_to_run = decision.existing_tests_to_run
        rationale = decision.rationale

        if extra_import_selected_tests:
            existing_tests_to_run = tuple(
                sorted(
                    set(existing_tests_to_run) | extra_import_selected_tests,
                    key=lambda p: p.as_posix(),
                )
            )
            rationale = (
                f"{rationale} [static test_imports selected {len(extra_import_selected_tests)} "
                f"regression test file(s); not treated as execution coverage]"
            )

        if partial_coverage_regression_tests:
            existing_tests_to_run = tuple(
                sorted(
                    set(existing_tests_to_run) | partial_coverage_regression_tests,
                    key=lambda p: p.as_posix(),
                )
            )
            rationale = (
                f"{rationale} [PL-01: uncovered added executable line(s) detected; "
                f"retained {len(partial_coverage_regression_tests)} existing regression test file(s)]"
            )

        # PL-07 / PL-15 (OD-05 = A): Root test-runner config edits schedule all eligible
        # (canonical, non-ignored) existing test files under ROUTE_TO_DOCKER_EXECUTION.
        if (
            not bootstrap
            and not is_fast_static_exit
            and len(snapshot.affected_symbols) == 0
            and len(snapshot.deleted_symbols) == 0
            and not decision.target_symbols
            and any(is_root_test_runner_config_hunk(h) for h in snapshot.diff_hunks)
        ):
            eligible_config_tests = tuple(
                sorted(
                    {
                        p
                        for p in snapshot.existing_test_files
                        if (
                            _canonical_rel_posix(
                                p.as_posix(),
                                repo_root_posix=repo_root_posix,
                            )
                            not in ignored_set
                        )
                    },
                    key=lambda p: p.as_posix(),
                )
            )
            if eligible_config_tests:
                existing_tests_to_run = tuple(
                    sorted(
                        set(existing_tests_to_run) | set(eligible_config_tests),
                        key=lambda p: p.as_posix(),
                    )
                )
                route = WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
                rationale = (
                    f"{rationale} [OD-05=A: root test-runner config modified; "
                    f"scheduling {len(eligible_config_tests)} eligible test file(s)]"
                )
            elif route == WorkflowRoute.ROUTE_NO_OP:
                rationale = (
                    f"{rationale} [OD-05=A: root test-runner config modified; "
                    f"no eligible non-ignored tests exist to schedule]"
                )

        if baseline_unusable and not is_fast_static_exit:
            assert baseline_coverage is not None
            # WP-08c (Finding B2): prefer eligible (canonical, non-ignored) modified tests;
            # only if none remain after filtering, fall back to eligible existing tests.
            eligible_modified_fallback = tuple(
                sorted(
                    {
                        p
                        for p in snapshot.modified_test_files
                        if (
                            _canonical_rel_posix(
                                p.as_posix(),
                                repo_root_posix=repo_root_posix,
                            )
                            not in ignored_set
                        )
                    },
                    key=lambda p: p.as_posix(),
                )
            )
            if eligible_modified_fallback:
                fallback_tests = eligible_modified_fallback
            else:
                fallback_tests = tuple(
                    sorted(
                        {
                            p
                            for p in snapshot.existing_test_files
                            if (
                                _canonical_rel_posix(
                                    p.as_posix(),
                                    repo_root_posix=repo_root_posix,
                                )
                                not in ignored_set
                            )
                        },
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
            eligible_tests = tuple(
                sorted(
                    {
                        p
                        for p in (
                            set(snapshot.existing_test_files) | set(snapshot.modified_test_files)
                        )
                        if (
                            _canonical_rel_posix(
                                p.as_posix(),
                                repo_root_posix=repo_root_posix,
                            )
                            not in ignored_set
                        )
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
                    (
                        _canonical_rel_posix(
                            p.as_posix(),
                            repo_root_posix=repo_root_posix,
                        )
                        in ignored_set
                    )
                    for p in existing_tests_to_run
                ):
                    existing_tests_to_run = ()
                if not existing_tests_to_run:
                    route = WorkflowRoute.ROUTE_NO_OP
                rationale = (
                    f"{rationale} [baseline tests exited with exit_code=1 and no affected symbols; "
                    f"no eligible non-ignored tests exist to schedule]"
                )

        # PL-14: Final defense-in-depth exclusion of ignored_test_files from existing_tests_to_run.
        if ignored_set and existing_tests_to_run:
            existing_tests_to_run = tuple(
                sorted(
                    {
                        p
                        for p in existing_tests_to_run
                        if (
                            _canonical_rel_posix(
                                p.as_posix(),
                                repo_root_posix=repo_root_posix,
                            )
                            not in ignored_set
                        )
                    },
                    key=lambda p: p.as_posix(),
                )
            )

        # Deterministic rejection summary for PL-19 (OD-06 = A).
        if rejected_ambiguous_keys:
            ambig_summary = ", ".join(sorted(rejected_ambiguous_keys))
            rationale = (
                f"{rationale} [rejected {len(rejected_ambiguous_keys)} ambiguous coverage test path(s): "
                f"{ambig_summary}]"
            )
        if rejected_unmatched_keys:
            unmatched_summary = ", ".join(sorted(rejected_unmatched_keys))
            rationale = (
                f"{rationale} [rejected {len(rejected_unmatched_keys)} unmatched coverage test path(s): "
                f"{unmatched_summary}]"
            )

        # Planning-level consistency guard (PL-03 / PL-14):
        # never return ROUTE_NO_OP with scheduled tests or targets, and never return
        # ROUTE_TO_DOCKER_EXECUTION with zero scheduled tests.
        if route == WorkflowRoute.ROUTE_NO_OP:
            if decision.target_symbols:
                route = WorkflowRoute.ROUTE_TO_TEST_GENERATION
            elif existing_tests_to_run:
                route = WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
        elif route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION and not existing_tests_to_run:
            route = (
                WorkflowRoute.ROUTE_TO_TEST_GENERATION
                if decision.target_symbols
                else WorkflowRoute.ROUTE_NO_OP
            )

        # PL-13: Annotate rationale when generation is planned with baseline_coverage=None
        # despite existing test files being present in the repository.
        if (
            route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
            and baseline_coverage is None
            and snapshot.existing_test_files
        ):
            rationale = (
                f"{rationale} [baseline_coverage=None despite "
                f"{len(snapshot.existing_test_files)} existing test file(s)]"
            )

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
