"""
AnalysisService: High-level facade coordinating Git inspection, static AST traversal,
and test discovery into an immutable RepositorySnapshot.
Stage 3 Section 4.4.4.1 Listing 4.1 & Figures 4.4 / 4.8.
Enforces INV-01 and INV-02: Zero target application code execution during analysis.
"""

import ast
from datetime import datetime, timezone
from pathlib import Path
import posixpath
from typing import Dict, List, Optional, Set

from agentic_test.analysis.ast_analyzer import (
    PythonASTAnalyzer,
    _derive_module_name,
    normalize_repo_rel_posix,
)
from agentic_test.analysis.dependency_graph import StaticDependencyGraph
from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService, ReferenceFileNotFoundError
import re
from agentic_test.core.models import (
    ChangeType,
    ContractChange,
    ProjectLayout,
    RepositorySnapshot,
    RepositoryValidationError,
    SymbolContract,
    SymbolType,
    TestFileImports,
)
from agentic_test.core.paths import is_confined_repo_path, read_python_source
from agentic_test.core.protocols.analyzer import CodeAnalyzer, SyntaxParsingError
from agentic_test.core.topology import discover_project_layout


class AnalysisService:
    """
    High-level facade coordinating Git inspection, static AST traversal,
    and test discovery into an immutable RepositorySnapshot.
    Stage 3 Section 4.4.4.1.
    """

    def __init__(
        self,
        git_service: Optional[GitService] = None,
        analyzer: Optional[CodeAnalyzer] = None,
        test_discovery: Optional[TestDiscovery] = None,
        *,
        include_dependencies: bool = False,
    ) -> None:
        """
        Initializes AnalysisService with optional adapter dependencies for testability.

        :param git_service: Optional GitService adapter.
        :param analyzer: Optional CodeAnalyzer adapter (defaults to PythonASTAnalyzer).
        :param test_discovery: Optional TestDiscovery service.
        :param include_dependencies: Opt-in flag to populate SymbolContract.dependencies (DFR-WP-11).
        """
        self._git_service = git_service
        self._analyzer = analyzer
        self._test_discovery = test_discovery
        self._include_dependencies = include_dependencies

    def analyze(
        self,
        repo_path: Path,
        base_commit: Optional[str] = None,
    ) -> RepositorySnapshot:
        """
        Coordinates Git inspection and static AST analysis to assemble an immutable RepositorySnapshot.
        Catches SyntaxParsingError per file, recording errors into snapshot.syntax_errors
        without halting execution across other valid files.
        Enforces INV-01 and INV-02: pure static analysis; zero target code execution.

        :param repo_path: Absolute or relative path to target repository root.
        :param base_commit: Optional explicit base commit reference.
        :return: Fully populated, immutable RepositorySnapshot.
        """
        git_svc = self._git_service or GitService(repo_path)
        git_svc.validate_repository(repo_path)

        current_commit = git_svc.get_head_commit()
        resolved_base = git_svc.get_base_commit(base_commit)
        branch_name = git_svc.get_branch_name()
        source_tree_hash = git_svc.compute_source_tree_hash()
        diff_hunks = git_svc.compute_diff(resolved_base)
        tracked_files = git_svc.list_tracked_files()
        existing_test_files = git_svc.list_existing_test_files()

        project_layout = discover_project_layout(repo_path)

        # Configure analyzer through the CodeAnalyzer protocol without isinstance checks (A-06a)
        analyzer: CodeAnalyzer = (
            self._analyzer if self._analyzer is not None else PythonASTAnalyzer(root_path=repo_path)
        )

        all_symbols: List[SymbolContract] = []
        file_contents: Dict[str, str] = {}
        syntax_errors: List[str] = []
        diff_files = {hunk.file_path for hunk in diff_hunks}
        diff_files_norm = {normalize_repo_rel_posix(p, repo_path) for p in diff_files}
        has_diff_syntax_error = False
        failed_current_files: Set[str] = set()

        # Internal analysis union: include tracked Python files and diff-added/renamed Python files,
        # strictly excluding test files, conftest.py, test-support modules, and non-app tooling (A-16a).
        existing_test_set = set(existing_test_files)
        diff_added_files = {
            hunk.file_path
            for hunk in diff_hunks
            if hunk.change_type in (ChangeType.ADDED, ChangeType.RENAMED) and hunk.file_path.suffix == ".py"
        }
        all_py_union = set(tracked_files) | diff_added_files
        analyzable_files = sorted(
            f for f in all_py_union
            if not self._is_non_target_file(f, existing_test_set, project_layout, repo_path)
        )
        analyzable_files_norm = {normalize_repo_rel_posix(f, repo_path) for f in analyzable_files}

        # Traverse analyzable Python files with WP-11.1 split confinement/existence check
        for rel_path in analyzable_files:
            if rel_path.suffix != ".py":
                continue

            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            abs_path = repo_path / rel_path
            if not is_confined_repo_path(repo_path, rel_path):
                label = "conftest.py" if rel_path.name == "conftest.py" else "file"
                syntax_errors.append(
                    f"{rel_path}: Refused to read {label} outside permitted repository boundary."
                )
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue
            if not abs_path.exists():
                # WP-11.1: Unstaged deletion or staged-add-then-delete; skip cleanly so
                # deleted_symbols reconciliation runs naturally.
                continue
            if not abs_path.is_file():
                label = "conftest.py" if rel_path.name == "conftest.py" else "file"
                syntax_errors.append(
                    f"{rel_path}: Refused to read {label} outside permitted repository boundary."
                )
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue
            try:
                content = read_python_source(abs_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError) as err:
                syntax_errors.append(f"{rel_path}: {err}")
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            file_contents[rel_norm] = content

            try:
                symbols = analyzer.parse_symbols(
                    rel_path,
                    content,
                    root_path=repo_path,
                    source_roots=project_layout.source_roots,
                )
                all_symbols.extend(symbols)
            except SyntaxParsingError as err:
                # Per-file syntax isolation: record error and continue to valid files
                syntax_errors.append(f"{rel_path}: {err}")
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True

        # A-18a / A-19a / A-18b / A-16a: Statically syntax-check existing test files, conftest.py,
        # and Python test-support files not already parsed above.
        # A parse/read/decode/confinement failure in a changed file invalidates the snapshot;
        # unchanged file failures are recorded as non-blocking warnings.
        test_and_support_candidates: Set[Path] = set(existing_test_set)
        for f in all_py_union:
            if self._is_test_or_support_file(f, existing_test_set, project_layout, repo_path):
                test_and_support_candidates.add(f)

        parsed_test_asts: Dict[str, ast.Module] = {}
        conftest_files: List[Path] = []
        test_files_to_check = sorted(
            f
            for f in test_and_support_candidates
            if f.suffix == ".py" and normalize_repo_rel_posix(f, repo_path) not in analyzable_files_norm
        )
        for rel_path in test_files_to_check:
            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            abs_path = repo_path / rel_path
            if not is_confined_repo_path(repo_path, rel_path):
                syntax_errors.append(
                    f"{rel_path}: Refused to read test file outside permitted repository boundary."
                )
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue
            if not abs_path.exists():
                # WP-11.1: Unstaged deletion of test/conftest/support file; skip cleanly.
                continue
            if not abs_path.is_file():
                syntax_errors.append(
                    f"{rel_path}: Refused to read test file outside permitted repository boundary."
                )
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            try:
                test_content = read_python_source(abs_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError) as err:
                syntax_errors.append(f"{rel_path}: {err}")
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            try:
                parsed_tree = ast.parse(test_content, filename=str(rel_path))
                parsed_test_asts[rel_norm] = parsed_tree
                # WP-11.10: Add conftest.py to scan list ONLY after successful parse.
                if rel_path.name == "conftest.py":
                    conftest_files.append(rel_path)
            except SyntaxError as err:
                syntax_errors.append(f"{rel_path}: Syntax error parsing {rel_path}: {err}")
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True

        # Intersect parsed symbols with diff hunks
        affected_symbols = analyzer.resolve_affected_symbols(all_symbols, diff_hunks)

        # WP-11.3: When a .py file moves from non-target/excluded scope into application scope,
        # promote ALL extracted symbols of the destination file to affected_symbols regardless
        # of rename similarity percentage.
        promoted_dest_norms: Set[str] = set()
        for hunk in diff_hunks:
            if hunk.file_path.suffix != ".py":
                continue
            if hunk.change_type == ChangeType.RENAMED and hunk.old_file_path is not None:
                if (
                    self._is_non_target_file(hunk.old_file_path, existing_test_set, project_layout, repo_path)
                    and not self._is_non_target_file(hunk.file_path, existing_test_set, project_layout, repo_path)
                ):
                    promoted_dest_norms.add(normalize_repo_rel_posix(hunk.file_path, repo_path))
            elif hunk.change_type == ChangeType.ADDED and hunk.old_file_path is not None:
                if not self._is_non_target_file(hunk.file_path, existing_test_set, project_layout, repo_path):
                    promoted_dest_norms.add(normalize_repo_rel_posix(hunk.file_path, repo_path))
        if promoted_dest_norms:
            already_affected = {s.qualified_name for s in affected_symbols}
            for sym in all_symbols:
                if (
                    sym.qualified_name not in already_affected
                    and normalize_repo_rel_posix(sym.file_path, repo_path) in promoted_dest_norms
                ):
                    affected_symbols.append(sym.model_copy(update={"is_affected": True}))
                    already_affected.add(sym.qualified_name)

        # Baseline AST reconciliation for deleted and renamed callable symbols (Decision B / A-07a / A-02a)
        # Apply the exact same test file exclusion policy so modified/deleted/renamed tests
        # are not treated as deleted target application symbols.
        # Exclude files whose current version failed to read or parse (A-07a).
        deleted_symbols: List[SymbolContract] = []
        # Map (baseline_lookup_path, target_file_path) for reconciliation.
        # For RENAMED hunks, baseline_lookup_path is hunk.old_file_path (historical Git path).
        reconciliation_targets: Set[tuple[Path, Path]] = set()
        for hunk in diff_hunks:
            if hunk.change_type == ChangeType.RENAMED:
                lookup_path = hunk.old_file_path if hunk.old_file_path is not None else hunk.file_path
                lookup_is_app = not self._is_non_target_file(
                    lookup_path, existing_test_set, project_layout, repo_path
                )
                target_is_app = not self._is_non_target_file(
                    hunk.file_path, existing_test_set, project_layout, repo_path
                )
                # WP-11.3: reconcile when the old path was an application target, even if moved
                # into a non-target directory (e.g. docs/mod.py).
                if lookup_is_app and (
                    not target_is_app
                    or normalize_repo_rel_posix(hunk.file_path, repo_path) not in failed_current_files
                ):
                    reconciliation_targets.add((lookup_path, hunk.file_path))
            elif (
                (hunk.old_lines > 0 or hunk.change_type in (ChangeType.MODIFIED, ChangeType.DELETED))
                and not self._is_non_target_file(hunk.file_path, existing_test_set, project_layout, repo_path)
                and normalize_repo_rel_posix(hunk.file_path, repo_path) not in failed_current_files
            ):
                reconciliation_targets.add((hunk.file_path, hunk.file_path))

        surviving_qualnames = {s.qualified_name for s in all_symbols}
        current_by_qualname: Dict[str, SymbolContract] = {s.qualified_name: s for s in all_symbols}
        affected_qualnames: Set[str] = {s.qualified_name for s in affected_symbols}
        contract_changes_list: List[ContractChange] = []
        seen_contract_changes: Set[str] = set()

        for lookup_path, target_path in sorted(
            reconciliation_targets, key=lambda pair: (pair[0].as_posix(), pair[1].as_posix())
        ):
            if lookup_path.suffix != ".py":
                continue

            target_norm = normalize_repo_rel_posix(target_path, repo_path)
            try:
                base_content = git_svc.get_file_content_at_commit(resolved_base, lookup_path)
            except ReferenceFileNotFoundError:
                # A-18b: Confirmed absence at the reference commit means there are no
                # baseline symbols to reconcile as deleted; not a read/decode failure.
                continue
            except (RepositoryValidationError, OSError, UnicodeDecodeError, LookupError, SyntaxError) as err:
                # A-07a / A-07b / A-02a: When deletion reconciliation is required for an in-scope
                # file (or old side of a rename) and its reference version cannot be read/decoded,
                # record the cause, infer no deletion, and invalidate the snapshot.
                syntax_errors.append(f"[base:{resolved_base[:8]}] {lookup_path}: {err}")
                has_diff_syntax_error = True
                continue

            try:
                base_symbols = analyzer.parse_symbols(
                    lookup_path,
                    base_content,
                    root_path=repo_path,
                    source_roots=project_layout.source_roots,
                )
            except SyntaxParsingError as err:
                # A-07a / A-07b: Same explicit rule for reference-version parse failures.
                syntax_errors.append(f"[base:{resolved_base[:8]}] {lookup_path}: {err}")
                has_diff_syntax_error = True
                continue

            # Identify symbols present in baseline AST that are absent from surviving AST,
            # and compare surviving baseline symbols for advisory ContractChange evidence (A-13).
            file_hunks = [
                h for h in diff_hunks if normalize_repo_rel_posix(h.file_path, repo_path) == target_norm
            ]
            for sym in base_symbols:
                if sym.qualified_name in surviving_qualnames:
                    cur_sym = current_by_qualname.get(sym.qualified_name)
                    if cur_sym is not None and sym.qualified_name not in seen_contract_changes:
                        change = self._compare_symbol_contract(sym, cur_sym)
                        if not change.is_body_only:
                            contract_changes_list.append(change)
                            seen_contract_changes.add(sym.qualified_name)
                            if sym.qualified_name not in affected_qualnames:
                                affected_symbols.append(
                                    cur_sym.model_copy(update={"is_affected": True})
                                )
                                affected_qualnames.add(sym.qualified_name)
                        elif sym.qualified_name in affected_qualnames:
                            contract_changes_list.append(change)
                            seen_contract_changes.add(sym.qualified_name)
                    continue

                sym_start, sym_end = sym.line_range
                is_deleted = False
                for hunk in file_hunks:
                    if hunk.change_type in (ChangeType.DELETED, ChangeType.RENAMED):
                        is_deleted = True
                        break
                    hunk_old_start = hunk.old_start
                    hunk_old_end = hunk.old_start + max(hunk.old_lines - 1, 0) if hunk.old_lines > 0 else hunk.old_start
                    if max(sym_start, hunk_old_start) <= min(sym_end, hunk_old_end):
                        is_deleted = True
                        break

                if is_deleted:
                    deleted_symbols.append(
                        sym.model_copy(update={"is_affected": True})
                    )

        # A-16b / WP-11.3: Collect eligible current repository-relative test files impacted by the diff.
        # Deleted test files themselves stay excluded, but deleting or moving a conftest.py or
        # test-support file schedules surviving tests in the affected old and/or new subtrees.
        existing_test_norm_map: Dict[str, Path] = {
            normalize_repo_rel_posix(t, repo_path): Path(normalize_repo_rel_posix(t, repo_path))
            for t in existing_test_files
        }
        modified_tests_set: Set[Path] = set()

        def _surviving_tests_under(rel_norm_path: str) -> List[Path]:
            parent_dir = posixpath.dirname(rel_norm_path)
            matched: List[Path] = []
            for t_norm, t_rel in existing_test_norm_map.items():
                if not parent_dir or parent_dir == ".":
                    matched.append(t_rel)
                elif self._is_under_dir(t_norm, parent_dir):
                    matched.append(t_rel)
            return matched

        def _add_surviving_tests_under(rel_norm_path: str) -> None:
            for t_rel in _surviving_tests_under(rel_norm_path):
                modified_tests_set.add(t_rel)

        for hunk in diff_hunks:
            if hunk.file_path.suffix != ".py":
                continue
            h_norm = normalize_repo_rel_posix(hunk.file_path, repo_path)
            if hunk.change_type == ChangeType.DELETED:
                if (
                    h_norm not in existing_test_norm_map
                    and self._is_test_or_support_file(hunk.file_path, existing_test_set, project_layout, repo_path)
                    and not (hunk.file_path.name.startswith("test_") or hunk.file_path.name.endswith("_test.py"))
                ):
                    _add_surviving_tests_under(h_norm)
                continue
            if h_norm in existing_test_norm_map:
                modified_tests_set.add(existing_test_norm_map[h_norm])
            elif self._is_test_or_support_file(hunk.file_path, existing_test_set, project_layout, repo_path):
                _add_surviving_tests_under(h_norm)
            if hunk.change_type == ChangeType.RENAMED and hunk.old_file_path is not None and hunk.old_file_path.suffix == ".py":
                if (
                    self._is_test_or_support_file(hunk.old_file_path, existing_test_set, project_layout, repo_path)
                    and not (
                        hunk.old_file_path.name.startswith("test_")
                        or hunk.old_file_path.name.endswith("_test.py")
                    )
                ):
                    _add_surviving_tests_under(normalize_repo_rel_posix(hunk.old_file_path, repo_path))
        modified_test_files = tuple(sorted(modified_tests_set, key=lambda p: p.as_posix()))

        # A-12a / A-12b / WP-11.7: Build ephemeral static internal dependency graph without code
        # execution or extra file/Git reads. Populate SymbolContract.dependencies (keeping
        # all_symbols intact per Option C1) and compute bounded upstream indirect_affected_symbols.
        dep_graph = StaticDependencyGraph(
            all_symbols=all_symbols,
            file_contents=file_contents,
            repo_path=repo_path,
            source_roots=project_layout.source_roots,
            deleted_symbols=deleted_symbols,
        )
        all_symbols = dep_graph.populate_symbol_dependencies(all_symbols)
        affected_symbols = dep_graph.populate_symbol_dependencies(affected_symbols)

        renamed_old_modules: List[str] = sorted(
            {
                _derive_module_name(
                    h.old_file_path,
                    repo_path,
                    source_roots=project_layout.source_roots,
                )
                for h in diff_hunks
                if h.change_type == ChangeType.RENAMED
                and h.old_file_path is not None
                and h.old_file_path.suffix == ".py"
            }
        )
        indirect_affected_symbols = dep_graph.resolve_upstream_impact(
            affected_symbols=affected_symbols,
            deleted_symbols=deleted_symbols,
            renamed_old_modules=renamed_old_modules,
        )

        # A-11b / WP-11.9b / WP-11.10: Reuse ONLY successfully parsed, confined ASTs in
        # parsed_test_asts so malformed or boundary-rejected test/conftest files are never re-read.
        test_discovery = (
            self._test_discovery
            if self._test_discovery is not None
            else TestDiscovery(repo_root=repo_path)
        )
        parsed_existing_tests = [
            t for t in existing_test_files
            if normalize_repo_rel_posix(t, repo_path) in parsed_test_asts
        ]
        test_conventions = test_discovery.scan_test_conventions(
            repo_path=repo_path,
            test_files=parsed_existing_tests,
            conftest_files=conftest_files,
            pre_parsed_asts=parsed_test_asts,
        )
        test_imports = test_discovery.extract_test_imports(
            repo_path=repo_path,
            test_files=parsed_existing_tests,
            pre_parsed_asts=parsed_test_asts,
        )
        # WP-08f (Option (a)): Extract imports from already-parsed conftest.py files
        # (reusing parsed_test_asts; zero extra file reads) and propagate them to surviving
        # eligible tests under each conftest.py's directory subtree. Never add conftest.py
        # itself to test_imports or scheduled tests.
        if conftest_files:
            conftest_imports = test_discovery.extract_test_imports(
                repo_path=repo_path,
                test_files=conftest_files,
                pre_parsed_asts=parsed_test_asts,
            )
            if conftest_imports:
                imports_by_test: Dict[str, Set[str]] = {}
                test_path_by_norm: Dict[str, Path] = {}
                for entry in test_imports:
                    norm_t = normalize_repo_rel_posix(entry.test_file, repo_path)
                    test_path_by_norm.setdefault(norm_t, entry.test_file)
                    imports_by_test.setdefault(norm_t, set()).update(entry.imported_targets)
                propagated = False
                for cf_entry in conftest_imports:
                    cf_norm = normalize_repo_rel_posix(cf_entry.test_file, repo_path)
                    extra_targets: Set[str] = set()
                    cf_tree = parsed_test_asts.get(cf_norm)
                    if cf_tree is not None:
                        extra_targets.update(
                            self._resolve_conftest_relative_imports(cf_norm, cf_tree)
                        )
                        extra_targets.update(self._extract_pytest_plugins(cf_tree))
                    combined_targets = set(cf_entry.imported_targets) | extra_targets
                    if not combined_targets:
                        continue
                    for t_rel in _surviving_tests_under(cf_norm):
                        t_norm = normalize_repo_rel_posix(t_rel, repo_path)
                        test_path_by_norm.setdefault(t_norm, t_rel)
                        imports_by_test.setdefault(t_norm, set()).update(combined_targets)
                        propagated = True
                if propagated:
                    test_imports = tuple(
                        TestFileImports(
                            test_file=test_path_by_norm[t_norm],
                            imported_targets=tuple(sorted(imports_by_test[t_norm])),
                        )
                        for t_norm in sorted(imports_by_test.keys())
                        if imports_by_test[t_norm]
                    )

        # Snapshot is invalid if any file touched by the working-tree diff contains syntax errors
        is_valid = not has_diff_syntax_error

        return RepositorySnapshot(
            repo_path=repo_path,
            current_commit=current_commit,
            base_commit=resolved_base,
            branch_name=branch_name,
            tracked_files=tuple(tracked_files),
            existing_test_files=tuple(existing_test_files),
            source_tree_hash=source_tree_hash,
            is_valid=is_valid,
            created_at=datetime.now(timezone.utc),
            diff_hunks=tuple(diff_hunks),
            affected_symbols=tuple(affected_symbols),
            deleted_symbols=tuple(deleted_symbols),
            syntax_errors=tuple(syntax_errors),
            all_symbols=tuple(all_symbols),
            project_layout=project_layout,
            modified_test_files=modified_test_files,
            contract_changes=tuple(
                sorted(contract_changes_list, key=lambda c: c.qualified_name)
            ),
            indirect_affected_symbols=indirect_affected_symbols,
            test_conventions=test_conventions,
            test_imports=test_imports,
        )

    @staticmethod
    def _resolve_conftest_relative_imports(cf_norm: str, tree: ast.Module) -> Set[str]:
        """Resolves relative ImportFrom targets in conftest.py strictly inside repo root (row 16i)."""
        resolved: Set[str] = set()
        pkg_parts = cf_norm.split("/")[:-1]
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level <= 0:
                continue
            up = node.level - 1
            if up > len(pkg_parts):
                continue
            base_parts = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
            mod_parts = node.module.split(".") if node.module else []
            full_parts = [*base_parts, *mod_parts]
            if not full_parts:
                continue
            mod_target = ".".join(full_parts)
            resolved.add(mod_target)
            for alias in node.names:
                if alias.name != "*":
                    resolved.add(f"{mod_target}.{alias.name}")
        return resolved

    @staticmethod
    def _extract_pytest_plugins(tree: ast.Module) -> Set[str]:
        """Extracts only top-level string-literal pytest_plugins list/tuple/str entries (row 16j)."""
        plugins: Set[str] = set()
        for stmt in tree.body:
            value: Optional[ast.expr] = None
            if isinstance(stmt, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "pytest_plugins" for t in stmt.targets):
                    value = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                if isinstance(stmt.target, ast.Name) and stmt.target.id == "pytest_plugins":
                    value = stmt.value
            if value is None:
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value:
                plugins.add(value.value)
            elif isinstance(value, (ast.List, ast.Tuple)):
                for elt in value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value:
                        plugins.add(elt.value)
        return plugins

    @staticmethod
    def _split_decorators_and_header(signature: str) -> tuple[list[str], str]:
        decorators: list[str] = []
        headers: list[str] = []
        for line in signature.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("@"):
                decorators.append(stripped)
            else:
                headers.append(stripped)
        return decorators, "\n".join(headers)

    @staticmethod
    def _parse_all_func_headers(header: str) -> List[ast.FunctionDef | ast.AsyncFunctionDef]:
        """Parses every folded ``def`` / ``async def`` header line in a signature (WP-11.6)."""
        parsed: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for line in header.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("def ", "async def ")):
                continue
            try:
                tree = ast.parse(f"{stripped}:\n    pass\n")
            except SyntaxError:
                continue
            if tree.body and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                parsed.append(tree.body[0])
        return parsed

    # Match only the trailing generated " [__init__(...)]" summary emitted by _format_class_signature,
    # allowing nested brackets such as list[int], Optional[str], and [] defaults (WP-11.5 follow-up).
    _CLASS_INIT_SUFFIX_RE = re.compile(r" \[__init__\(.*\)\]\s*$")

    @classmethod
    def _compare_symbol_contract(
        cls,
        old_sym: SymbolContract,
        new_sym: SymbolContract,
    ) -> ContractChange:
        """
        Compares baseline and current SymbolContract signatures statically (A-13, WP-11.5, WP-11.6).
        Detects parameter, default-value, return-annotation, and decorator drift.
        """
        old_decs, old_hdr = cls._split_decorators_and_header(old_sym.signature)
        new_decs, new_hdr = cls._split_decorators_and_header(new_sym.signature)
        decorators_changed = old_decs != new_decs

        # WP-11.5: Strip trailing [__init__(...)] summary when comparing CLASS contracts so
        # constructor edits stay attributed to Class.__init__ rather than duplicating onto CLASS.
        if new_sym.symbol_type == SymbolType.CLASS or old_sym.symbol_type == SymbolType.CLASS:
            old_cmp_hdr = cls._CLASS_INIT_SUFFIX_RE.sub("", old_hdr).strip()
            new_cmp_hdr = cls._CLASS_INIT_SUFFIX_RE.sub("", new_hdr).strip()
            parameters_changed = old_cmp_hdr != new_cmp_hdr
            defaults_changed = False
            return_annotation_changed = False
        else:
            old_fns = cls._parse_all_func_headers(old_hdr)
            new_fns = cls._parse_all_func_headers(new_hdr)

            if old_fns and new_fns:
                def _param_shape(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
                    def _fmt_arg(a: ast.arg) -> str:
                        ann = ast.unparse(a.annotation) if a.annotation is not None else ""
                        return f"{a.arg}:{ann}"

                    posonly = [_fmt_arg(a) for a in fn.args.posonlyargs]
                    args = [_fmt_arg(a) for a in fn.args.args]
                    vararg = _fmt_arg(fn.args.vararg) if fn.args.vararg else ""
                    kwonly = [_fmt_arg(a) for a in fn.args.kwonlyargs]
                    kwarg = _fmt_arg(fn.args.kwarg) if fn.args.kwarg else ""
                    return f"{posonly}|{args}|{vararg}|{kwonly}|{kwarg}"

                def _defaults_shape(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
                    pos_defs = [ast.unparse(d) for d in fn.args.defaults]
                    kw_defs = [ast.unparse(d) if d is not None else "None" for d in fn.args.kw_defaults]
                    return f"{pos_defs}|{kw_defs}"

                parameters_changed = len(old_fns) != len(new_fns)
                defaults_changed = False
                return_annotation_changed = False
                for old_fn, new_fn in zip(old_fns, new_fns):
                    if _param_shape(old_fn) != _param_shape(new_fn) or (
                        isinstance(old_fn, ast.AsyncFunctionDef)
                        != isinstance(new_fn, ast.AsyncFunctionDef)
                    ):
                        parameters_changed = True
                    if _defaults_shape(old_fn) != _defaults_shape(new_fn):
                        defaults_changed = True
                    old_ret = ast.unparse(old_fn.returns) if old_fn.returns is not None else ""
                    new_ret = ast.unparse(new_fn.returns) if new_fn.returns is not None else ""
                    if old_ret != new_ret:
                        return_annotation_changed = True
            else:
                parameters_changed = old_hdr != new_hdr
                defaults_changed = False
                return_annotation_changed = False

        is_body_only = not (
            parameters_changed
            or defaults_changed
            or return_annotation_changed
            or decorators_changed
        )
        return ContractChange(
            qualified_name=new_sym.qualified_name,
            old_signature=old_sym.signature,
            new_signature=new_sym.signature,
            parameters_changed=parameters_changed,
            defaults_changed=defaults_changed,
            return_annotation_changed=return_annotation_changed,
            decorators_changed=decorators_changed,
            is_body_only=is_body_only,
        )

    @staticmethod
    def _is_file_in_diff(
        file_path: Path,
        diff_files: Set[Path],
        root_path: Optional[Path] = None,
    ) -> bool:
        """
        Determines whether file_path matches any file touched by unified diff hunks.
        Uses exact normalized repository-relative POSIX path equality (A-06b).
        """
        p_norm = normalize_repo_rel_posix(file_path, root_path)
        return any(normalize_repo_rel_posix(df, root_path) == p_norm for df in diff_files)

    _NON_TARGET_TOOLING_FILES = frozenset({"setup.py", "noxfile.py", "fabfile.py"})
    _NON_TARGET_TOOLING_DIRS = frozenset({"docs", "scripts", "benchmarks", "examples"})

    @staticmethod
    def _is_under_dir(rel_norm: str, dir_norm: str) -> bool:
        clean_dir = dir_norm.strip("/")
        if not clean_dir or clean_dir == ".":
            return True
        return rel_norm == clean_dir or rel_norm.startswith(f"{clean_dir}/")

    @classmethod
    def _is_test_or_support_file(
        cls,
        file_path: Path,
        existing_tests: Set[Path],
        project_layout: ProjectLayout,
        root_path: Optional[Path] = None,
    ) -> bool:
        """
        Returns True for test files, ``conftest.py`` at any depth, and Python files under
        ``tests/``, ``test/``, or configured ``ProjectLayout.test_paths`` (A-16a).
        """
        if file_path.suffix != ".py":
            return False
        if file_path.name == "conftest.py":
            return True
        if cls._is_test_file(file_path, existing_tests, root_path):
            return True
        p_norm = normalize_repo_rel_posix(file_path, root_path)
        parts = [pt for pt in p_norm.split("/") if pt and pt != "."]
        if parts and parts[0] in ("tests", "test"):
            return True
        for tpath in project_layout.test_paths:
            t_norm = posixpath.normpath(tpath.as_posix())
            if t_norm and t_norm != "." and cls._is_under_dir(p_norm, t_norm):
                return True
        return False

    @classmethod
    def _is_non_target_tooling_file(
        cls,
        file_path: Path,
        project_layout: ProjectLayout,
        root_path: Optional[Path] = None,
    ) -> bool:
        """
        Returns True for non-application tooling files/dirs (``setup.py``, ``noxfile.py``,
        ``fabfile.py``, ``docs/``, ``scripts/``, ``benchmarks/``, ``examples/``) unless covered
        by an explicitly configured non-dot ``source_root`` (A-16a).
        """
        p_norm = normalize_repo_rel_posix(file_path, root_path)
        for sroot in project_layout.source_roots:
            if sroot != Path("."):
                s_norm = posixpath.normpath(sroot.as_posix())
                if cls._is_under_dir(p_norm, s_norm):
                    return False

        parts = [pt for pt in p_norm.split("/") if pt and pt != "."]
        if not parts:
            return False
        if len(parts) == 1 and parts[0] in cls._NON_TARGET_TOOLING_FILES:
            return True
        if parts[0] in cls._NON_TARGET_TOOLING_DIRS:
            return True
        return False

    @classmethod
    def _is_non_target_file(
        cls,
        file_path: Path,
        existing_tests: Set[Path],
        project_layout: ProjectLayout,
        root_path: Optional[Path] = None,
    ) -> bool:
        return cls._is_test_or_support_file(
            file_path, existing_tests, project_layout, root_path
        ) or cls._is_non_target_tooling_file(file_path, project_layout, root_path)

    @staticmethod
    def _is_test_file(
        file_path: Path,
        existing_tests: Set[Path],
        root_path: Optional[Path] = None,
    ) -> bool:
        """
        Determines whether file_path represents a test file to exclude from target symbol analysis.
        Matches pytest conventions (test_*.py, *_test.py) and exact normalized repository-relative
        existing test file paths (A-06b).
        """
        if file_path.suffix == ".py" and (file_path.name.startswith("test_") or file_path.name.endswith("_test.py")):
            return True
        p_norm = normalize_repo_rel_posix(file_path, root_path)
        return any(normalize_repo_rel_posix(et, root_path) == p_norm for et in existing_tests)

