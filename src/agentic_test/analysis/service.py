"""
AnalysisService: High-level facade coordinating Git inspection, static AST traversal,
and test discovery into an immutable RepositorySnapshot.
Stage 3 Section 4.4.4.1 Listing 4.1 & Figures 4.4 / 4.8.
Enforces INV-01 and INV-02: Zero target application code execution during analysis.
"""

import ast
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Set

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer, normalize_repo_rel_posix
from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService, ReferenceFileNotFoundError
from agentic_test.core.models import (
    ChangeType,
    RepositorySnapshot,
    RepositoryValidationError,
    SymbolContract,
)
from agentic_test.core.paths import is_safe_repo_file, read_python_source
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
    ) -> None:
        """
        Initializes AnalysisService with optional adapter dependencies for testability.

        :param git_service: Optional GitService adapter.
        :param analyzer: Optional CodeAnalyzer adapter (defaults to PythonASTAnalyzer).
        :param test_discovery: Optional TestDiscovery service.
        """
        self._git_service = git_service
        self._analyzer = analyzer
        self._test_discovery = test_discovery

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
        syntax_errors: List[str] = []
        diff_files = {hunk.file_path for hunk in diff_hunks}
        diff_files_norm = {normalize_repo_rel_posix(p, repo_path) for p in diff_files}
        has_diff_syntax_error = False
        failed_current_files: Set[str] = set()

        # Internal analysis union: include tracked Python files and diff-added Python files,
        # strictly excluding test files from target symbol extraction.
        existing_test_set = set(existing_test_files)
        diff_added_files = {
            hunk.file_path
            for hunk in diff_hunks
            if hunk.change_type in (ChangeType.ADDED, ChangeType.RENAMED) and hunk.file_path.suffix == ".py"
        }
        analyzable_files = sorted(
            f for f in (set(tracked_files) | diff_added_files)
            if not self._is_test_file(f, existing_test_set, repo_path)
        )
        analyzable_files_norm = {normalize_repo_rel_posix(f, repo_path) for f in analyzable_files}

        # Traverse analyzable Python files with A-19a confinement and A-18b strict decoding
        for rel_path in analyzable_files:
            if rel_path.suffix != ".py":
                continue

            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            if not is_safe_repo_file(repo_path, rel_path):
                label = "conftest.py" if rel_path.name == "conftest.py" else "file"
                syntax_errors.append(
                    f"{rel_path}: Refused to read {label} outside permitted repository boundary."
                )
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            abs_path = repo_path / rel_path
            try:
                content = read_python_source(abs_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError) as err:
                syntax_errors.append(f"{rel_path}: {err}")
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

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

        # A-18a / A-19a / A-18b: Statically syntax-check existing test files not already parsed
        # above (conftest.py is currently inside analyzable_files and checked without duplication).
        # A parse/read/decode/confinement failure in a changed test file invalidates the snapshot;
        # unchanged test file failures are recorded as non-blocking warnings.
        test_files_to_check = sorted(
            f
            for f in existing_test_set
            if f.suffix == ".py" and normalize_repo_rel_posix(f, repo_path) not in analyzable_files_norm
        )
        for rel_path in test_files_to_check:
            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            if not is_safe_repo_file(repo_path, rel_path):
                syntax_errors.append(
                    f"{rel_path}: Refused to read test file outside permitted repository boundary."
                )
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            abs_path = repo_path / rel_path
            try:
                test_content = read_python_source(abs_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError) as err:
                syntax_errors.append(f"{rel_path}: {err}")
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            try:
                ast.parse(test_content, filename=str(rel_path))
            except SyntaxError as err:
                syntax_errors.append(f"{rel_path}: Syntax error parsing {rel_path}: {err}")
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True

        # Intersect parsed symbols with diff hunks
        affected_symbols = analyzer.resolve_affected_symbols(all_symbols, diff_hunks)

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
                if (
                    not self._is_test_file(lookup_path, existing_test_set, repo_path)
                    and not self._is_test_file(hunk.file_path, existing_test_set, repo_path)
                    and normalize_repo_rel_posix(hunk.file_path, repo_path) not in failed_current_files
                ):
                    reconciliation_targets.add((lookup_path, hunk.file_path))
            elif (
                (hunk.old_lines > 0 or hunk.change_type in (ChangeType.MODIFIED, ChangeType.DELETED))
                and not self._is_test_file(hunk.file_path, existing_test_set, repo_path)
                and normalize_repo_rel_posix(hunk.file_path, repo_path) not in failed_current_files
            ):
                reconciliation_targets.add((hunk.file_path, hunk.file_path))

        surviving_qualnames = {s.qualified_name for s in all_symbols}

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

            # Identify symbols present in baseline AST that are absent from surviving AST
            file_hunks = [
                h for h in diff_hunks if normalize_repo_rel_posix(h.file_path, repo_path) == target_norm
            ]
            for sym in base_symbols:
                if sym.qualified_name in surviving_qualnames:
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
                        SymbolContract(
                            qualified_name=sym.qualified_name,
                            symbol_type=sym.symbol_type,
                            file_path=sym.file_path,
                            line_range=sym.line_range,
                            signature=sym.signature,
                            docstring=sym.docstring,
                            dependencies=sym.dependencies,
                            is_affected=True,
                        )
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

