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
from agentic_test.analysis.git_service import GitService
from agentic_test.core.models import (
    ChangeType,
    RepositorySnapshot,
    RepositoryValidationError,
    SymbolContract,
)
from agentic_test.core.protocols.analyzer import CodeAnalyzer, SyntaxParsingError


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

        # Configure analyzer with explicit repository root if not pre-configured
        if self._analyzer is not None:
            analyzer = self._analyzer
            if isinstance(analyzer, PythonASTAnalyzer) and analyzer._root_path is None:
                analyzer = PythonASTAnalyzer(root_path=repo_path)
        else:
            analyzer = PythonASTAnalyzer(root_path=repo_path)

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
            if hunk.change_type == ChangeType.ADDED and hunk.file_path.suffix == ".py"
        }
        analyzable_files = sorted(
            f for f in (set(tracked_files) | diff_added_files)
            if not self._is_test_file(f, existing_test_set, repo_path)
        )
        analyzable_files_norm = {normalize_repo_rel_posix(f, repo_path) for f in analyzable_files}

        # Traverse analyzable Python files and parse symbols statically
        repo_root_resolved = repo_path.resolve()
        for rel_path in analyzable_files:
            if rel_path.suffix != ".py":
                continue

            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            if rel_path.name == "conftest.py" and not self._is_safe_a18a_test_read(
                repo_path, repo_root_resolved, rel_path
            ):
                syntax_errors.append(
                    f"{rel_path}: Refused to read conftest.py outside permitted repository boundary."
                )
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            abs_path = repo_path / rel_path
            if not abs_path.is_file():
                continue

            try:
                content = abs_path.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
                syntax_errors.append(f"{rel_path}: {err}")
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            try:
                symbols = analyzer.parse_symbols(rel_path, content)
                all_symbols.extend(symbols)
            except SyntaxParsingError as err:
                # Per-file syntax isolation: record error and continue to valid files
                syntax_errors.append(f"{rel_path}: {err}")
                failed_current_files.add(rel_norm)
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True

        # A-18a: Statically syntax-check existing test files not already parsed above
        # (conftest.py is currently inside analyzable_files and checked without duplication).
        # Verify repository-root boundary and reject symlinks at the read point (minimal
        # safeguard for A-18a reads only; full A-19a remains deferred to WP-02).
        # A parse/read/confinement failure in a changed test file invalidates the snapshot;
        # unchanged test file failures are recorded as non-blocking warnings.
        test_files_to_check = sorted(
            f
            for f in existing_test_set
            if f.suffix == ".py" and normalize_repo_rel_posix(f, repo_path) not in analyzable_files_norm
        )
        for rel_path in test_files_to_check:
            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            if not self._is_safe_a18a_test_read(repo_path, repo_root_resolved, rel_path):
                syntax_errors.append(
                    f"{rel_path}: Refused to read test file outside permitted repository boundary."
                )
                if rel_norm in diff_files_norm:
                    has_diff_syntax_error = True
                continue

            abs_path = (repo_path / rel_path).resolve()
            if not abs_path.is_file():
                continue

            try:
                test_content = abs_path.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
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

        # Baseline AST reconciliation for deleted callable symbols (Decision B / A-07a)
        # Apply the exact same test file exclusion policy so modified/deleted tests
        # are not treated as deleted target application symbols.
        # Exclude files whose current version failed to read or parse (A-07a).
        deleted_symbols: List[SymbolContract] = []
        files_with_deletions = {
            hunk.file_path
            for hunk in diff_hunks
            if (hunk.old_lines > 0 or hunk.change_type in (ChangeType.MODIFIED, ChangeType.DELETED))
            and not self._is_test_file(hunk.file_path, existing_test_set, repo_path)
            and normalize_repo_rel_posix(hunk.file_path, repo_path) not in failed_current_files
        }
        surviving_qualnames = {s.qualified_name for s in all_symbols}

        for rel_path in sorted(files_with_deletions):
            if rel_path.suffix != ".py" or self._is_test_file(rel_path, existing_test_set, repo_path):
                continue

            rel_norm = normalize_repo_rel_posix(rel_path, repo_path)
            try:
                base_content = git_svc.get_file_content_at_commit(resolved_base, rel_path)
            except (RepositoryValidationError, OSError, UnicodeDecodeError) as err:
                # A-07a / A-07b: When deletion reconciliation is required for an in-scope file
                # and its reference version cannot be read, record the cause, infer no deletion
                # for that file, and invalidate the snapshot. A known surviving affected symbol
                # in the same file does not remove the deletion-reconciliation requirement.
                syntax_errors.append(f"[base:{resolved_base[:8]}] {rel_path}: {err}")
                has_diff_syntax_error = True
                continue

            try:
                base_symbols = analyzer.parse_symbols(rel_path, base_content)
            except SyntaxParsingError as err:
                # A-07a / A-07b: Same explicit rule for reference-version parse failures.
                syntax_errors.append(f"[base:{resolved_base[:8]}] {rel_path}: {err}")
                has_diff_syntax_error = True
                continue

            # Identify symbols present in baseline AST that are absent from surviving AST
            file_hunks = [
                h for h in diff_hunks if normalize_repo_rel_posix(h.file_path, repo_path) == rel_norm
            ]
            for sym in base_symbols:
                if sym.qualified_name in surviving_qualnames:
                    continue

                sym_start, sym_end = sym.line_range
                is_deleted = False
                for hunk in file_hunks:
                    if hunk.change_type == ChangeType.DELETED:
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
        )

    @staticmethod
    def _is_safe_a18a_test_read(repo_path: Path, repo_root_resolved: Path, rel_path: Path) -> bool:
        """
        Minimal repository-confinement guard scoped strictly to A-18a static test-file reads.
        Rejects absolute paths, parent traversals, symlinks at any path component below
        repo_path, and targets resolving outside repo_root_resolved.
        Does NOT complete the broader A-19a confinement work in WP-02.
        """
        if rel_path.is_absolute() or ".." in rel_path.parts:
            return False

        curr = repo_path
        for part in rel_path.parts:
            curr = curr / part
            if curr.is_symlink():
                return False

        try:
            resolved = curr.resolve()
        except OSError:
            return False

        if not resolved.is_relative_to(repo_root_resolved):
            return False

        return resolved.is_file()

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

