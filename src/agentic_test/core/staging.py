"""
Private execution-subsystem candidate file staging helper.
Iteration 1.5.1 Slice B.2 Architecture.

DISCLAIMER ON EXECUTION BOUNDARY:
Candidate staging serializes statically validated candidates to an isolated,
ephemeral staging directory (fulfilling Safety Invariant INV-04). Staging does
NOT equal execution authorization and does NOT bypass Gate 3 collection screening.
Container collection and dynamic test execution require separate, explicit
downstream orchestrator gates.
"""

import ast
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.paths import is_safe_repo_file

MARKER_FILENAME = ".agentic_staging_marker"


def _apply_ro_permissions(path: Path, is_dir: bool) -> None:
    """
    Applies explicit POSIX permissions for read-only mounted staging paths (OD-EX-03 = A):
    ``0o755`` for staged directories and ``0o644`` for staged files.
    Note: on Windows, ``os.chmod`` toggles only the read-only attribute and does not
    enforce POSIX mode bits.
    """
    os.chmod(path, 0o755 if is_dir else 0o644)


def _assert_no_symlink_in_path(path: Path, stop_at: Optional[Path] = None) -> None:
    """
    Inspects every unresolved path component of ``path`` (walking upward until
    ``stop_at`` or the filesystem root) for symlinks **before** calling ``.resolve()``.
    """
    curr = path
    while True:
        if os.path.islink(curr):
            raise StagingPathError(f"Refusing to write to or through symlink: {curr}")
        if stop_at is not None and curr == stop_at:
            break
        parent = curr.parent
        if parent == curr:
            break
        curr = parent


def _mkdir_ro_chain(target_dir: Path, base_dir: Path) -> None:
    """Creates ``target_dir`` under ``base_dir`` and applies ``0o755`` to every created/existing dir."""
    rel_parts = target_dir.relative_to(base_dir).parts if target_dir != base_dir else ()
    curr = base_dir
    if not curr.exists():
        curr.mkdir(parents=True, exist_ok=True)
    _apply_ro_permissions(curr, is_dir=True)
    for part in rel_parts:
        curr = curr / part
        if not curr.exists():
            curr.mkdir(exist_ok=True)
        _apply_ro_permissions(curr, is_dir=True)


class StagingError(Exception):
    """Base exception for candidate staging errors."""
    pass


class StagingPathError(StagingError):
    """Raised when a candidate test_file_path attempts traversal or is absolute."""
    pass


class StagingValidationError(StagingError):
    """Raised when attempting to stage a candidate that does not have PASSED status or has invalid code."""
    pass


def _legacy_format_candidate_artifact(candidate: TestCandidate) -> str:
    """Legacy text-join fallback used byte-for-byte when ``candidate_code`` fails ``ast.parse``."""
    sections: List[str] = []
    if candidate.imports:
        import_lines = [imp.strip() for imp in candidate.imports if imp.strip()]
        if import_lines:
            sections.append("\n".join(import_lines))
    code = candidate.candidate_code.strip()
    if code:
        sections.append(code)
    return "\n\n".join(sections) + "\n"


def _import_statement_key(node: ast.stmt) -> Optional[Tuple[Any, ...]]:
    """
    Returns a canonical whole-statement key for an ``ast.Import`` or ``ast.ImportFrom``.
    Returns ``None`` for non-import statements.
    """
    if isinstance(node, ast.Import):
        return (
            "import",
            tuple(sorted((alias.name, alias.asname) for alias in node.names)),
        )
    if isinstance(node, ast.ImportFrom):
        return (
            "from",
            node.level,
            node.module,
            tuple(sorted((alias.name, alias.asname) for alias in node.names)),
        )
    return None


def _is_future_import(node: ast.stmt) -> bool:
    return isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "__future__"


def _split_ast_lines(text: str) -> List[str]:
    """
    Splits source text strictly on ``\\n``, ``\\r\\n``, and ``\\r`` to match Python's
    ``ast`` line numbering (never splitting on ``\\x0b``, ``\\x0c``, ``\\x1c``-``\\x1e``,
    ``\\x85``, ``\\u2028``, or ``\\u2029``). Normalizes ``\\r\\n`` and ``\\r`` to ``\\n``.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _stmt_start_line(node: ast.stmt) -> int:
    """
    Returns the true 1-based start line of a top-level statement, including any
    leading decorators on ``FunctionDef``, ``AsyncFunctionDef``, or ``ClassDef``.
    """
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.decorator_list:
        return min(min(dec.lineno for dec in node.decorator_list), node.lineno)
    return node.lineno


def _statement_shares_line(node: ast.stmt, all_stmts: List[ast.stmt]) -> bool:
    """True if ``node`` shares its start or end line with another top-level statement."""
    n_start = _stmt_start_line(node)
    n_end = node.end_lineno if node.end_lineno is not None else node.lineno
    for other in all_stmts:
        if other is node:
            continue
        o_start = _stmt_start_line(other)
        o_end = other.end_lineno if other.end_lineno is not None else other.lineno
        if not (n_end < o_start or o_end < n_start):
            return True
    return False


def format_candidate_artifact(candidate: TestCandidate) -> str:
    """
    Combines candidate imports and test code into a single Python source artifact
    without using ``ast.unparse`` (edits by top-level node ``lineno``/``end_lineno``).

    - Rejects empty or whitespace-only ``candidate_code`` with ``StagingValidationError``.
    - Preserves leading shebang/encoding/comment lines (including ``# GENERATION-NOTE:``)
      and an optional module docstring above hoisted ``from __future__`` imports.
    - Uses ``min(decorator.lineno, node.lineno)`` for decorated functions/classes so
      imports and hoisted ``from __future__`` lines always precede the first decorator.
    - Splits lines strictly on ``\\n``, ``\\r\\n``, and ``\\r`` to match ``ast`` line
      numbers (form feeds, ``\\u2028``, etc. never shift ranges). Only ``\\r\\n`` and
      ``\\r`` line endings in the body are normalized to ``\\n``.
    - Deduplicates ``candidate.imports`` entries (among themselves and against imports
      already in ``candidate_code``) at whole-statement granularity.
    - On Python 3.12, ``ast.parse`` accepts a top-level ``from __future__`` statement
      after other code (``compile()`` rejects it), so it is hoisted from the body.
    - Never rewrites body statements except removing hoisted ``from __future__`` lines
      that occupy their own line range.
    - If ``ast.parse`` raises ``SyntaxError``, returns the legacy text-join output
      byte-for-byte.
    """
    if not candidate.candidate_code or not candidate.candidate_code.strip():
        raise StagingValidationError(
            f"Candidate '{candidate.candidate_id}' cannot be formatted: candidate_code is empty or whitespace."
        )

    raw_body = candidate.candidate_code.strip()
    try:
        tree = ast.parse(raw_body)
    except SyntaxError:
        return _legacy_format_candidate_artifact(candidate)

    body_lines = _split_ast_lines(raw_body)
    top_stmts = list(tree.body)

    # Identify optional module docstring.
    doc_end_line = 0
    if (
        top_stmts
        and isinstance(top_stmts[0], ast.Expr)
        and isinstance(top_stmts[0].value, ast.Constant)
        and isinstance(top_stmts[0].value.value, str)
    ):
        doc_end_line = top_stmts[0].end_lineno or top_stmts[0].lineno

    # Determine leading header end line (shebang, encoding, leading comments, and docstring).
    first_non_doc_line = (
        _stmt_start_line(top_stmts[1])
        if (doc_end_line and len(top_stmts) > 1)
        else (_stmt_start_line(top_stmts[0]) if not doc_end_line and top_stmts else len(body_lines) + 1)
    )
    if doc_end_line:
        header_end_idx = doc_end_line  # 0-based slice end covering through docstring
    else:
        header_end_idx = max(0, first_non_doc_line - 1)

    header_lines = body_lines[:header_end_idx]

    # Collect body import keys and hoisted __future__ lines (own-line range only).
    seen_future_keys: Set[Tuple[Any, ...]] = set()
    seen_import_keys: Set[Tuple[Any, ...]] = set()
    future_lines_out: List[str] = []
    removed_line_nums: Set[int] = set()

    for stmt in top_stmts:
        key = _import_statement_key(stmt)
        if key is None:
            continue
        if _is_future_import(stmt):
            if not _statement_shares_line(stmt, top_stmts):
                start = stmt.lineno
                end = stmt.end_lineno if stmt.end_lineno is not None else start
                if key not in seen_future_keys:
                    seen_future_keys.add(key)
                    future_lines_out.append("\n".join(body_lines[start - 1 : end]).strip())
                for ln in range(start, end + 1):
                    removed_line_nums.add(ln)
            else:
                seen_future_keys.add(key)
        else:
            seen_import_keys.add(key)

    # Process candidate.imports: hoist __future__ and deduplicate regular imports whole-statement.
    extra_import_lines: List[str] = []
    if candidate.imports:
        for raw_imp in candidate.imports:
            imp_text = raw_imp.strip()
            if not imp_text:
                continue
            try:
                imp_tree = ast.parse(imp_text)
            except SyntaxError:
                if imp_text not in extra_import_lines:
                    extra_import_lines.append(imp_text)
                continue
            if len(imp_tree.body) == 1:
                stmt = imp_tree.body[0]
                key = _import_statement_key(stmt)
                if key is not None:
                    if _is_future_import(stmt):
                        if key not in seen_future_keys:
                            seen_future_keys.add(key)
                            future_lines_out.append(imp_text)
                        continue
                    if key in seen_import_keys:
                        continue
                    seen_import_keys.add(key)
                    extra_import_lines.append(imp_text)
                    continue
            if imp_text not in extra_import_lines:
                extra_import_lines.append(imp_text)

    # Keep remaining body lines untouched except removing hoisted __future__ lines.
    remaining_body_lines: List[str] = []
    for idx in range(header_end_idx, len(body_lines)):
        line_no = idx + 1
        if line_no in removed_line_nums:
            continue
        remaining_body_lines.append(body_lines[idx])

    # Trim only blank lines introduced right after header removal.
    while remaining_body_lines and not remaining_body_lines[0].strip():
        remaining_body_lines.pop(0)
    while header_lines and not header_lines[-1].strip():
        header_lines.pop()

    # If there are no header lines, no hoisted futures, and no extra imports, keep body verbatim.
    sections: List[str] = []
    if header_lines:
        sections.append("\n".join(header_lines))
    if future_lines_out:
        sections.append("\n".join(future_lines_out))
    if extra_import_lines:
        sections.append("\n".join(extra_import_lines))
    if remaining_body_lines:
        sections.append("\n".join(remaining_body_lines))

    return "\n\n".join(sections) + "\n"


class CandidateStagingArea:
    """
    Private execution-subsystem staging manager.

    Maintains run-scoped ephemeral staging under `staging_root / "tests"` for
    read-only volume mounting into the runner container at `/workspace/tests:ro`.

    Enforces:
    1. Writes strictly beneath run-scoped staging_root.
    2. Path traversal, symlink, and absolute/drive path rejection.
    3. Deterministic candidate destination paths.
    4. Collision avoidance for multiple candidates targeting the same file stem.
    5. Exclusion of non-PASSED and empty/whitespace candidates.
    6. Fail-closed and idempotent cleanup semantics via ownership marker.
    """

    def __init__(
        self,
        staging_root: Path,
        auto_cleanup: bool = False,
        source_root: Optional[Path] = None,
        test_paths: Tuple[Path, ...] = (),
    ) -> None:
        """
        Initializes the candidate staging area.

        :param staging_root: Root directory for run artifacts (e.g. .agentic_test/runs/<run_id>/).
        :param auto_cleanup: If True, cleans up staging directory on context exit.
        :param source_root: Optional repository root for overlap checks (EX-17) and safe
                            ``conftest.py`` mirroring (OD-EX-05 = A).
        :param test_paths: Optional configured ``ProjectLayout.test_paths`` roots to strip
                           alongside ``"tests"`` (OD-EX-05 = A).
        :raises StagingPathError: If staging_root or any parent component is a symlink.
        :raises StagingError: If staging_root is a home directory, root anchor, overlaps
                              ``source_root`` (outside ``.agentic_test``), or is a pre-existing
                              unmarked directory.
        """
        # EX-09: preserve exact leaf message for existing contract, then check every unresolved ancestor.
        if staging_root.is_symlink():
            raise StagingPathError(f"Staging root must not be a symlink: {staging_root}")
        raw_root = staging_root if staging_root.is_absolute() else (Path.cwd() / staging_root)
        _assert_no_symlink_in_path(raw_root)

        self._staging_root: Path = raw_root.resolve()

        # Fail-closed safety guards: protect system roots and user home
        try:
            home = Path.home().resolve()
            if self._staging_root == home or self._staging_root in home.parents:
                raise StagingError(f"Staging root cannot be user home or system root: {self._staging_root}")
        except RuntimeError:
            pass  # Handle environment without user home if applicable

        if len(self._staging_root.parts) <= 1 or self._staging_root == Path(self._staging_root.anchor):
            raise StagingError(f"Staging root cannot be a system drive or root anchor: {self._staging_root}")

        # EX-17: validate optional source_root and reject overlap outside .agentic_test.
        self._source_root: Optional[Path] = None
        if source_root is not None:
            resolved_source = source_root.resolve()
            if not resolved_source.exists() or not resolved_source.is_dir():
                raise StagingError(f"source_root does not exist or is not a directory: {resolved_source}")
            agentic_dir = resolved_source / ".agentic_test"
            inside_agentic_dir = (
                self._staging_root == agentic_dir
                or self._staging_root.is_relative_to(agentic_dir)
            )
            overlaps = (
                self._staging_root == resolved_source
                or resolved_source.is_relative_to(self._staging_root)
                or self._staging_root.is_relative_to(resolved_source)
            )
            if overlaps and not inside_agentic_dir:
                raise StagingError(
                    f"Staging root '{self._staging_root}' overlaps source_root '{resolved_source}' "
                    "outside '.agentic_test'."
                )
            self._source_root = resolved_source

        self._test_paths: Tuple[Path, ...] = tuple(test_paths)
        self._marker_file: Path = self._staging_root / MARKER_FILENAME
        self._tests_dir: Path = self._staging_root / "tests"
        self._auto_cleanup: bool = auto_cleanup

        self._candidate_to_path: Dict[str, Path] = {}
        self._path_to_candidate: Dict[Path, str] = {}

        # Establish staging root ownership with marker and explicit :ro dir/file modes.
        if self._staging_root.exists():
            if not self._marker_file.exists():
                # Directory exists; only accept if completely empty, otherwise reject as foreign
                if any(self._staging_root.iterdir()):
                    raise StagingError(
                        f"Staging root '{self._staging_root}' is a pre-existing unmarked non-empty directory."
                    )
                self._marker_file.write_text("agentic-staging-area\n", encoding="utf-8")
                _apply_ro_permissions(self._marker_file, is_dir=False)
            _apply_ro_permissions(self._staging_root, is_dir=True)
        else:
            self._staging_root.mkdir(parents=True, exist_ok=True)
            _apply_ro_permissions(self._staging_root, is_dir=True)
            self._marker_file.write_text("agentic-staging-area\n", encoding="utf-8")
            _apply_ro_permissions(self._marker_file, is_dir=False)

    @property
    def staging_root(self) -> Path:
        """Absolute resolved path to the staging root."""
        return self._staging_root

    @property
    def tests_dir(self) -> Path:
        """Absolute resolved path to the staged tests directory."""
        return self._tests_dir

    @property
    def staged_count(self) -> int:
        """Total number of uniquely staged candidates."""
        return len(self._candidate_to_path)

    def _normalize_relative_path(self, path: Path) -> Path:
        """
        Validates and normalizes candidate relative path.

        :param path: candidate.test_file_path.
        :return: Normalized relative Path under tests directory.
        :raises StagingPathError: If path is absolute, has a drive letter, or traverses '../'.
        """
        # Convert separators to forward slashes for uniform cross-platform parsing
        path_str = str(path).replace("\\", "/")

        # 1. Drive-letter check (Windows compatibility)
        if path.drive or re.match(r"^[a-zA-Z]:", str(path)) or re.match(r"^[a-zA-Z]:", path_str):
            raise StagingPathError(f"Drive-letter path rejected: {path}")

        # 2. Absolute or root-prefixed path check
        if path.is_absolute() or path_str.startswith("/"):
            raise StagingPathError(f"Absolute path rejected: {path}")

        # 3. Path traversal check on normalized string
        normalized_path = Path(path_str)
        if ".." in normalized_path.parts:
            raise StagingPathError(f"Path traversal ('..') rejected: {path}")

        # 4. Strip redundant leading configured test_paths root (or default 'tests')
        parts = list(normalized_path.parts)
        matched_root = False
        for tp in self._test_paths:
            tp_parts = [p for p in Path(str(tp).replace("\\", "/")).parts if p and p != "."]
            if tp_parts and parts[: len(tp_parts)] == tp_parts:
                parts = parts[len(tp_parts) :]
                matched_root = True
                break
        if not matched_root and parts and parts[0] == "tests":
            parts = parts[1:]

        if not parts:
            raise StagingPathError("Path must specify a test filename, not an empty path.")

        return Path(*parts)

    def _matched_test_root(self, path: Path) -> Optional[Path]:
        """Returns the matching ``test_paths`` root (or ``Path('tests')``) inside ``source_root``."""
        norm_parts = list(Path(str(path).replace("\\", "/")).parts)
        for tp in self._test_paths:
            tp_parts = [p for p in Path(str(tp).replace("\\", "/")).parts if p and p != "."]
            if tp_parts and norm_parts[: len(tp_parts)] == tp_parts:
                return Path(*tp_parts)
        if norm_parts and norm_parts[0] == "tests":
            return Path("tests")
        if self._test_paths:
            first_parts = [p for p in Path(str(self._test_paths[0]).replace("\\", "/")).parts if p and p != "."]
            if first_parts:
                return Path(*first_parts)
        return Path("tests")

    def mirror_ancestor_conftest(self, candidate_rel_path: Path) -> List[Path]:
        """
        Mirrors safe ancestor ``conftest.py`` files for the directory chain **inside**
        the configured ``test_paths`` root (or ``tests`` by default), from that root down
        to the candidate's directory (never the repository-root ``conftest.py``).

        - With ``source_root=None``, mirrors nothing and returns ``[]``.
        - Verifies every candidate source file with ``is_safe_repo_file`` (rejecting
          symlinks and path escapes).
        - Applies ``0o755`` to created staging dirs and ``0o644`` to copied files.
        """
        if self._source_root is None:
            return []
        if not self._source_root.exists() or not self._source_root.is_dir():
            raise StagingError(f"source_root does not exist or is not a directory: {self._source_root}")

        test_root = self._matched_test_root(candidate_rel_path)
        if test_root is None:
            return []

        rel_inside = self._normalize_relative_path(candidate_rel_path)
        # Directory chain inside test_root from root down to candidate parent directory.
        chain: List[Path] = [Path(".")]
        curr_sub = Path(".")
        for part in rel_inside.parent.parts:
            if part in ("", "."):
                continue
            curr_sub = Path(part) if curr_sub == Path(".") else (curr_sub / part)
            chain.append(Path(curr_sub))

        copied: List[Path] = []
        for sub_dir in chain:
            src_rel = (test_root / "conftest.py") if sub_dir == Path(".") else (test_root / sub_dir / "conftest.py")
            if not is_safe_repo_file(self._source_root, src_rel):
                continue
            src_full = self._source_root / src_rel
            dest_dir = self._tests_dir if sub_dir == Path(".") else (self._tests_dir / sub_dir)
            dest_file = dest_dir / "conftest.py"
            _assert_no_symlink_in_path(dest_file, stop_at=self._staging_root)
            _mkdir_ro_chain(dest_dir, self._staging_root)
            dest_file.write_bytes(src_full.read_bytes())
            _apply_ro_permissions(dest_file, is_dir=False)
            copied.append(dest_file)
        return copied

    def _assert_no_symlink_components(self, target_path: Path) -> None:
        """
        Verifies that neither target_path nor any of its parent directories (unresolved)
        are symlinks before resolving.

        :param target_path: Destination path to inspect.
        :raises StagingPathError: If any path component is a symlink.
        """
        _assert_no_symlink_in_path(target_path, stop_at=self._staging_root)

    def _write_candidate_artifact(self, candidate: TestCandidate) -> Path:
        """
        Internal helper to normalize destination, verify boundaries, and write candidate artifact.
        """
        # Idempotent re-staging: if candidate was already assigned a path, re-use it
        if candidate.candidate_id in self._candidate_to_path:
            target_path = self._candidate_to_path[candidate.candidate_id]
            self._assert_no_symlink_components(target_path)
            _mkdir_ro_chain(target_path.parent, self._staging_root)
            artifact_content = format_candidate_artifact(candidate)
            target_path.write_text(artifact_content, encoding="utf-8")
            _apply_ro_permissions(target_path, is_dir=False)
            return target_path

        # Validate and normalize path
        rel_path = self._normalize_relative_path(candidate.test_file_path)
        unresolved_dest = self._tests_dir / rel_path
        # EX-09: check every unresolved component BEFORE calling resolve().
        self._assert_no_symlink_components(unresolved_dest)
        candidate_dest = unresolved_dest.resolve()

        # Enforce boundary: must reside strictly under staging_root / tests
        if not candidate_dest.is_relative_to(self._tests_dir):
            raise StagingPathError(
                f"Resolved destination '{candidate_dest}' escapes staging root '{self._staging_root}'."
            )

        # Collision avoidance: if path is already claimed by another candidate, append sanitized candidate_id
        if candidate_dest in self._path_to_candidate:
            stem = candidate_dest.stem
            suffix = candidate_dest.suffix or ".py"
            # Sanitize candidate_id to strictly alphanumeric/underscore characters
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", candidate.candidate_id)
            unresolved_disamb = candidate_dest.parent / f"{stem}_{safe_id}{suffix}"
            # EX-09: check disambiguated path BEFORE resolve().
            self._assert_no_symlink_components(unresolved_disamb)
            candidate_dest = unresolved_disamb.resolve()

            # Re-verify disambiguated path boundary
            if not candidate_dest.is_relative_to(self._tests_dir):
                raise StagingPathError(
                    f"Disambiguated destination '{candidate_dest}' escapes staging tests directory."
                )

        # Ensure parent directory exists under staging root with explicit 0o755 mode
        _mkdir_ro_chain(candidate_dest.parent, self._staging_root)

        # Write single artifact (imports + code) with explicit 0o644 mode
        artifact_content = format_candidate_artifact(candidate)
        candidate_dest.write_text(artifact_content, encoding="utf-8")
        _apply_ro_permissions(candidate_dest, is_dir=False)

        # Register mappings
        self._candidate_to_path[candidate.candidate_id] = candidate_dest
        self._path_to_candidate[candidate_dest] = candidate.candidate_id

        return candidate_dest

    def stage_candidate(self, candidate: TestCandidate) -> Path:
        """
        Stages a single statically validated test candidate to disk.

        :param candidate: TestCandidate with validation_status == PASSED.
        :return: Absolute Path to the staged Python test file.
        :raises StagingValidationError: If candidate is not PASSED or has empty code.
        :raises StagingPathError: If candidate.test_file_path violates isolation boundaries or is a symlink.
        """
        # Gate check 1: rejected or unvalidated candidates must NEVER be staged for execution
        if candidate.validation_status != ValidationStatus.PASSED:
            raise StagingValidationError(
                f"Candidate '{candidate.candidate_id}' cannot be staged for execution: "
                f"validation_status is '{candidate.validation_status.value}', "
                f"expected '{ValidationStatus.PASSED.value}'."
            )

        # Gate check 2: reject empty or whitespace-only candidate code
        if not candidate.candidate_code or not candidate.candidate_code.strip():
            raise StagingValidationError(
                f"Candidate '{candidate.candidate_id}' cannot be staged: candidate_code is empty or whitespace."
            )

        return self._write_candidate_artifact(candidate)

    def stage_candidate_for_collection(
        self,
        candidate: TestCandidate,
        static_gates_passed: bool = False,
    ) -> Path:
        """
        Stages a single candidate to disk strictly for isolated containerized collection validation (Gate 3).

        :param candidate: TestCandidate that has verified static gate approval.
        :param static_gates_passed: Explicit boolean certifying that Gates 1 and 2 passed.
        :return: Absolute Path to the staged Python test file.
        :raises StagingValidationError: If static_gates_passed is False, candidate status is invalid, or code is empty.
        """
        if not static_gates_passed:
            raise StagingValidationError(
                f"Candidate '{candidate.candidate_id}' cannot be staged for collection: "
                "static_gates_passed=True is required (Gates 1 & 2 must pass before collection staging)."
            )

        if candidate.validation_status not in (ValidationStatus.PENDING, ValidationStatus.PASSED):
            raise StagingValidationError(
                f"Candidate '{candidate.candidate_id}' has validation_status='{candidate.validation_status.value}'. "
                "Rejected or quarantined candidates must never be staged for collection."
            )

        if not candidate.candidate_code or not candidate.candidate_code.strip():
            raise StagingValidationError(
                f"Candidate '{candidate.candidate_id}' cannot be staged for collection: code is empty or whitespace."
            )

        return self._write_candidate_artifact(candidate)

    def stage_candidates(self, candidates: Iterable[TestCandidate]) -> List[Path]:
        """
        Stages multiple test candidates sequentially, avoiding collisions.

        :param candidates: Iterable of TestCandidate entities.
        :return: List of absolute Paths to staged test files.
        """
        return [self.stage_candidate(cand) for cand in candidates]

    def get_staged_path(self, candidate_id: str) -> Optional[Path]:
        """Returns the staged path for a candidate ID, or None if not staged."""
        return self._candidate_to_path.get(candidate_id)

    def cleanup(self, strict: bool = False) -> None:
        """
        Safely and idempotently removes the staging root and all its contents.

        Fails closed:
        - Refuses to delete if staging root is unmarked (missing marker file).
        - Refuses to delete system root, user home, or drive root.
        - With ``strict=False`` (default), preserves legacy behavior identically.
        - With ``strict=True``, verifies directory removal after ``shutil.rmtree``;
          raises ``StagingError`` and preserves internal registries if still present.
        """
        if not self._staging_root.exists():
            return

        resolved = self._staging_root.resolve()
        # Verify marker presence before deleting
        if not (resolved / MARKER_FILENAME).exists():
            raise StagingError(f"Refusing to delete unmarked directory: {resolved}")

        # Safety guard: refuse to delete if path is root or single-part anchor
        if len(resolved.parts) <= 1 or resolved == Path(resolved.anchor):
            raise StagingError(f"Refusing to delete unsafe root path: {resolved}")

        # Protect user home
        try:
            home = Path.home().resolve()
            if resolved == home or resolved in home.parents:
                raise StagingError(f"Refusing to delete home directory path: {resolved}")
        except RuntimeError:
            pass

        shutil.rmtree(resolved, ignore_errors=True)
        if strict and resolved.exists():
            raise StagingError(f"Failed to remove staging directory: {resolved}")
        self._candidate_to_path.clear()
        self._path_to_candidate.clear()

    def __enter__(self) -> "CandidateStagingArea":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._auto_cleanup:
            self.cleanup()


class CollectionStagingArea(CandidateStagingArea):
    """
    Dedicated ephemeral staging boundary for Gate 3 pytest collection validation.
    Enforces that only candidates with verified static gate approval (Gates 1 & 2)
    can be staged for container collection.
    """

    def stage_candidate(
        self,
        candidate: TestCandidate,
        static_gates_passed: bool = False,
    ) -> Path:

        """
        Stages a single candidate strictly for collection validation.

        :param candidate: TestCandidate that passed static validation.
        :param static_gates_passed: Explicit flag indicating Gates 1 and 2 passed.
        :return: Absolute Path to the staged Python test file.
        """
        return self.stage_candidate_for_collection(
            candidate=candidate,
            static_gates_passed=static_gates_passed,
        )
