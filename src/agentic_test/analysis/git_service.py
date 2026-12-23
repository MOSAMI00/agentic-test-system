"""
Git repository inspection and unified diff extraction service.
Adheres strictly to FR-01, FR-02, NFR-01, and Stage 3 Section 4.4.4.1.
"""

import configparser
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import List, Optional, Set, Tuple

import git
from git.exc import BadName, BadObject, GitError, InvalidGitRepositoryError, NoSuchPathError

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    RepositorySnapshot,
    RepositoryValidationError,
)
from agentic_test.core.paths import (
    ANYWHERE_EXCLUDED_DIRS as ANYWHERE_EXCLUDED_DIRS,
    BINARY_EXTENSIONS as BINARY_EXTENSIONS,
    EXCLUDED_DIR_NAMES as EXCLUDED_DIR_NAMES,
    ROOT_SCOPED_EXCLUDED_DIRS as ROOT_SCOPED_EXCLUDED_DIRS,
    decode_python_bytes,
    hash_relative_files,
    is_excluded_path as is_excluded_path,
    is_safe_repo_file,
    read_python_source,
)

HUNK_HEADER_REGEX = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$", re.MULTILINE
)


def _unquote_git_path(raw: str) -> str:
    """
    Decodes Git C-style quoted paths (e.g. ``"src/\\330\\255\\330\\263/calc.py"``).
    Unquoted inputs are returned unchanged (A-19c).
    """
    if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
        return raw

    inner = raw[1:-1]
    buf = bytearray()
    i = 0
    n = len(inner)
    simple_escapes = {
        "\\": 0x5C,
        '"': 0x22,
        "a": 0x07,
        "b": 0x08,
        "f": 0x0C,
        "n": 0x0A,
        "r": 0x0D,
        "t": 0x09,
        "v": 0x0B,
    }
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt in simple_escapes:
                buf.append(simple_escapes[nxt])
                i += 2
                continue
            if i + 3 < n and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                buf.append(int(inner[i + 1 : i + 4], 8))
                i += 4
                continue
        buf.extend(ch.encode("utf-8"))
        i += 1
    return buf.decode("utf-8", errors="surrogateescape")


def _strip_diff_prefix(path_str: str, prefix: str) -> str:
    """
    Unquotes a Git header path (``---`` / ``+++``) and strips its leading
    ``a/`` or ``b/`` prefix without splitting on spaces or `` b/``.
    Preserves ``/dev/null`` unchanged.
    """
    cleaned = _unquote_git_path(path_str.rstrip("\t"))
    if cleaned == "/dev/null":
        return cleaned
    if cleaned.startswith(prefix):
        return cleaned[len(prefix) :]
    return cleaned


def _is_safe_historical_rel_path(rel_path: Path) -> bool:
    """
    Validates historical repository-relative Git paths (old side of a rename or deletion)
    without requiring the file to exist in the current working tree (A-19c).
    """
    return bool(rel_path.parts) and not rel_path.is_absolute() and ".." not in rel_path.parts


class ReferenceFileNotFoundError(RepositoryValidationError):
    """Raised when a file is confirmed absent at the requested Git reference commit."""
    pass


class GitService:
    """
    Deterministic Git repository inspection service.
    Extracts Git metadata and unified diff hunks without importing or executing application code.
    """

    def __init__(self, repo_path: Path) -> None:
        self.repo_path = Path(repo_path).resolve()
        self._repo: Optional[git.Repo] = None

    def _get_repo(self) -> git.Repo:
        """Lazily obtains and caches the git.Repo instance, verifying repository validity."""
        if self._repo is None:
            self.validate_repository(self.repo_path)
            try:
                self._repo = git.Repo(str(self.repo_path))
            except (InvalidGitRepositoryError, NoSuchPathError) as exc:
                raise RepositoryValidationError(
                    f"Path '{self.repo_path}' is not a valid Git repository: {exc}"
                ) from exc
        return self._repo

    def validate_repository(self, path: Path) -> bool:
        """
        Validates that target directory exists and is an initialized Git repository.
        FR-01: Rejects non-existent or uninitialized directories with RepositoryValidationError.
        """
        p = Path(path).resolve()
        if not p.exists():
            raise RepositoryValidationError(f"Repository path does not exist: {p}")
        if not p.is_dir():
            raise RepositoryValidationError(f"Repository path is not a directory: {p}")
        try:
            repo = git.Repo(str(p))
            # Test that git directory exists
            if not repo.git_dir or not Path(repo.git_dir).exists():
                raise RepositoryValidationError(f"Directory is not a Git repository: {p}")
            return True
        except (InvalidGitRepositoryError, NoSuchPathError) as exc:
            raise RepositoryValidationError(
                f"Directory is not a valid Git repository: {p}"
            ) from exc

    def get_head_commit(self) -> str:
        """
        Retrieves the 40-character SHA-1 hex string of the current HEAD commit.
        FR-01.
        """
        repo = self._get_repo()
        try:
            head_commit = repo.head.commit.hexsha
            if len(head_commit) != 40:
                raise RepositoryValidationError(f"Invalid HEAD commit SHA format: {head_commit}")
            return head_commit
        except (ValueError, AttributeError) as exc:
            raise RepositoryValidationError(
                f"Repository at '{self.repo_path}' has no commits: {exc}"
            ) from exc

    def get_branch_name(self) -> str:
        """
        Retrieves active branch name, or 'HEAD' if in detached HEAD state.
        FR-01.
        """
        repo = self._get_repo()
        try:
            return repo.active_branch.name
        except TypeError:
            # Detached HEAD state
            return "HEAD"

    def get_remote_origin(self) -> Optional[str]:
        """
        Retrieves the URL of the remote named 'origin'.
        FR-01: Returns None if no 'origin' remote is configured.
        Raises RepositoryValidationError if reading the Git configuration fails.
        """
        repo = self._get_repo()
        try:
            for remote in repo.remotes:
                if remote.name == "origin":
                    return str(remote.url)
            return None
        except (GitError, configparser.Error, OSError) as exc:
            raise RepositoryValidationError(
                f"Failed to read Git remote configuration from '{self.repo_path}': {exc}"
            ) from exc

    def get_base_commit(self, explicit_base: Optional[str] = None) -> str:
        """
        Resolves the baseline comparison commit SHA.
        If not explicitly specified, defaults to HEAD (A-01a).
        """
        repo = self._get_repo()
        if explicit_base:
            try:
                commit_obj = repo.commit(explicit_base)
                return commit_obj.hexsha
            except (GitError, BadName, BadObject, ValueError) as exc:
                raise RepositoryValidationError(
                    f"Specified base commit '{explicit_base}' not found: {exc}"
                ) from exc

        # Default baseline is HEAD (A-01a)
        try:
            return repo.head.commit.hexsha
        except (GitError, ValueError, AttributeError) as exc:
            raise RepositoryValidationError(
                f"Repository at '{self.repo_path}' has no HEAD commit: {exc}"
            ) from exc

    def get_file_content_at_commit(self, commit_sha: str, rel_path: Path) -> str:
        """
        Retrieves decoded text content of a tracked file at a specific Git commit SHA.
        FR-01 / FR-02 / A-18b: Reads raw Git blob bytes without executing code, decoding
        Python sources strictly via ``decode_python_bytes`` (UTF-8 BOM and PEP 263 aware).
        Distinguishes confirmed absence at ``commit_sha`` (``ReferenceFileNotFoundError``)
        from Git, read, or decoding failures (``RepositoryValidationError``).
        """
        if not _is_safe_historical_rel_path(rel_path):
            raise RepositoryValidationError(
                f"Failed to retrieve file '{rel_path}' at commit '{commit_sha}': invalid repository-relative path."
            )

        repo = self._get_repo()
        posix_path = rel_path.as_posix()
        try:
            commit_obj = repo.commit(commit_sha)
        except (GitError, BadName, BadObject, ValueError) as exc:
            raise RepositoryValidationError(
                f"Failed to resolve commit '{commit_sha}': {exc}"
            ) from exc

        try:
            blob = commit_obj.tree / posix_path
        except KeyError as exc:
            raise ReferenceFileNotFoundError(
                f"Failed to retrieve file '{rel_path}' at commit '{commit_sha}': file does not exist at commit."
            ) from exc

        try:
            raw: bytes = blob.data_stream.read()
        except (GitError, OSError, AttributeError) as exc:
            raise RepositoryValidationError(
                f"Failed to retrieve file '{rel_path}' at commit '{commit_sha}': {exc}"
            ) from exc

        if rel_path.suffix == ".py":
            try:
                return decode_python_bytes(raw)
            except (UnicodeDecodeError, LookupError, SyntaxError) as exc:
                raise RepositoryValidationError(
                    f"Failed to decode Python file '{rel_path}' at commit '{commit_sha}': {exc}"
                ) from exc

        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RepositoryValidationError(
                f"Failed to decode file '{rel_path}' at commit '{commit_sha}': {exc}"
            ) from exc


    def list_tracked_files(self) -> List[Path]:
        """
        Lists all files currently tracked by Git in the repository using NUL-delimited output
        (``git ls-files -z``), preserving non-ASCII and space-containing paths (A-19c).
        Raises RepositoryValidationError if reading tracked files from Git fails.
        """
        repo = self._get_repo()
        tracked: List[Path] = []
        try:
            raw_output: str = repo.git.ls_files("-z")
            for item in raw_output.split("\0"):
                if not item:
                    continue
                file_rel = Path(item)
                if not _is_safe_historical_rel_path(file_rel):
                    continue
                if not is_excluded_path(file_rel, repo_root=self.repo_path):
                    tracked.append(file_rel)
        except GitError as exc:
            raise RepositoryValidationError(
                f"Failed to list tracked files in '{self.repo_path}': {exc}"
            ) from exc
        return sorted(tracked)

    def _list_untracked_files(self) -> List[Path]:
        """
        Lists non-ignored untracked repository-relative paths using NUL-delimited Git output
        with command-local ``core.quotepath=false`` (WP-11.2). Validates every path and wraps
        ``GitError`` in ``RepositoryValidationError``.
        """
        repo = self._get_repo()
        try:
            raw_output: str = str(
                repo.git.execute(
                    ["git", "-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "-z"]
                )
            )
        except GitError as exc:
            raise RepositoryValidationError(
                f"Failed to list untracked files in '{self.repo_path}': {exc}"
            ) from exc

        untracked: List[Path] = []
        for entry in raw_output.split("\0"):
            if not entry:
                continue
            rel_path = Path(entry)
            if not _is_safe_historical_rel_path(rel_path):
                continue
            untracked.append(rel_path)
        return sorted(set(untracked), key=lambda p: p.as_posix())

    def list_existing_test_files(self) -> List[Path]:
        """
        Discovers existing test files matching pytest conventions (test_*.py or *_test.py)
        from the sorted, deduplicated union of tracked files and non-ignored untracked files
        (A-19b). Tracked files are retained even when matching .gitignore. Applies A-02c
        exclusions and A-19a confinement; never falls back to raw disk scan on Git failure.
        """
        candidates: Set[Path] = set(self.list_tracked_files())
        candidates.update(self._list_untracked_files())

        test_files: List[Path] = []
        for rel in sorted(candidates, key=lambda p: p.as_posix()):
            if rel.suffix != ".py":
                continue
            if not (rel.name.startswith("test_") or rel.name.endswith("_test.py")):
                continue
            if is_excluded_path(rel, repo_root=self.repo_path):
                continue
            if not is_safe_repo_file(self.repo_path, rel):
                continue
            test_files.append(rel)

        return sorted(set(test_files), key=lambda p: p.as_posix())

    def compute_source_tree_hash(self) -> str:
        """
        Computes a deterministic cryptographic SHA-256 hash of eligible tracked files
        and non-ignored eligible untracked files (A-03a, A-19a, A-02c, A-03b).
        Tracked files are retained even if they match a .gitignore pattern.
        """
        candidates: Set[Path] = set(self.list_tracked_files())
        for rel_path in self._list_untracked_files():
            if not is_excluded_path(rel_path, repo_root=self.repo_path):
                candidates.add(rel_path)

        eligible = [
            rel_path
            for rel_path in candidates
            if is_safe_repo_file(self.repo_path, rel_path)
        ]
        return hash_relative_files(self.repo_path, eligible)

    def compute_diff(self, base_commit: Optional[str] = None) -> List[DiffHunk]:
        """
        Computes unified diff between working tree and baseline reference commit.
        FR-02: Extracts file paths, change types (ADDED, MODIFIED, DELETED),
        and individual change hunks with exact line spans.
        Ignores binary files, virtualenvs, caches, and .git.
        """
        repo = self._get_repo()
        resolved_base = self.get_base_commit(base_commit)

        diff_hunks: List[DiffHunk] = []

        # 1. Extract diff against resolved base including working tree changes.
        # Command-local core.quotepath=false and explicit -M rename detection (A-19c, A-02a).
        try:
            diff_text: str = str(
                repo.git.execute(
                    ["git", "-c", "core.quotepath=false", "diff", "-M", "--unified=3", resolved_base]
                )
            )
        except GitError as exc:
            raise RepositoryValidationError(
                f"Failed to compute diff against baseline commit '{resolved_base}': {exc}"
            ) from exc

        if diff_text:
            diff_hunks.extend(self._parse_unified_diff(diff_text))

        # 2. Check for untracked new files that are not yet in git index (WP-11.2)
        for rel_path in self._list_untracked_files():
            if is_excluded_path(rel_path, repo_root=self.repo_path):
                continue
            if not is_safe_repo_file(self.repo_path, rel_path):
                continue
            full_path = self.repo_path / rel_path
            # Treat untracked file as an ADDED hunk, ignoring binary files
            try:
                with full_path.open("rb") as bf:
                    if b"\x00" in bf.read(8192):
                        continue
                if rel_path.suffix == ".py":
                    try:
                        content = read_python_source(full_path)
                    except (UnicodeDecodeError, LookupError, SyntaxError):
                        # Surface unreadable/undecodable Python file as an ADDED hunk so
                        # AnalysisService records the strict decoding failure explicitly.
                        diff_hunks.append(
                            DiffHunk(
                                file_path=rel_path,
                                old_start=0,
                                old_lines=0,
                                new_start=1,
                                new_lines=1,
                                change_type=ChangeType.ADDED,
                                content="@@ -0,0 +1,1 @@\n",
                            )
                        )
                        continue
                else:
                    content = full_path.read_text(encoding="utf-8", errors="replace")
                lines = content.splitlines(keepends=True)
                if not lines:
                    # A-02b: Zero-byte untracked file emits @@ -0,0 +0,0 @@ with no fabricated line
                    diff_hunks.append(
                        DiffHunk(
                            file_path=rel_path,
                            old_start=0,
                            old_lines=0,
                            new_start=0,
                            new_lines=0,
                            change_type=ChangeType.ADDED,
                            content="@@ -0,0 +0,0 @@",
                        )
                    )
                else:
                    line_count = len(lines)
                    hunk_header = f"@@ -0,0 +1,{line_count} @@"
                    # A-02b: Unconditionally prefix every source line with '+'
                    hunk_content = hunk_header + "\n" + "".join(f"+{l}" for l in lines)
                    diff_hunks.append(
                        DiffHunk(
                            file_path=rel_path,
                            old_start=0,
                            old_lines=0,
                            new_start=1,
                            new_lines=line_count,
                            change_type=ChangeType.ADDED,
                            content=hunk_content,
                        )
                    )
            except OSError:
                continue

        return diff_hunks

    def _parse_unified_diff(self, diff_text: str) -> List[DiffHunk]:
        """
        Parses raw git unified diff output into structured DiffHunk value objects.
        Uses ``rename from``/``rename to`` and ``---``/``+++`` headers with C-style
        unquoting instead of splitting on spaces or ambiguous `` b/`` substrings (A-19c, A-02a).
        """
        hunks: List[DiffHunk] = []
        if not diff_text or not diff_text.strip():
            return hunks

        # Split diff by file chunks: 'diff --git '
        file_chunks = re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE)

        for chunk in file_chunks:
            chunk = chunk.strip()
            if not chunk or not chunk.startswith("diff --git "):
                continue

            # Parse header lines before the first @@ hunk header
            first_hunk = HUNK_HEADER_REGEX.search(chunk)
            header_section = chunk[: first_hunk.start()] if first_hunk else chunk

            rename_from: Optional[str] = None
            rename_to: Optional[str] = None
            minus_path: Optional[str] = None
            plus_path: Optional[str] = None
            is_new_file = False
            is_deleted_file = False
            is_binary = False

            for hline in header_section.splitlines():
                if hline.startswith("rename from "):
                    rename_from = _unquote_git_path(hline[len("rename from ") :])
                elif hline.startswith("rename to "):
                    rename_to = _unquote_git_path(hline[len("rename to ") :])
                elif hline.startswith("--- "):
                    minus_path = _strip_diff_prefix(hline[4:], "a/")
                elif hline.startswith("+++ "):
                    plus_path = _strip_diff_prefix(hline[4:], "b/")
                elif hline.startswith("new file mode "):
                    is_new_file = True
                elif hline.startswith("deleted file mode "):
                    is_deleted_file = True
                elif hline.startswith("Binary files ") or hline == "GIT binary patch":
                    is_binary = True

            if is_binary:
                continue

            old_file_path: Optional[Path] = None
            if rename_from is not None and rename_to is not None:
                old_file_path = Path(rename_from)
                rel_path = Path(rename_to)
                if not _is_safe_historical_rel_path(old_file_path) or not _is_safe_historical_rel_path(rel_path):
                    continue
                old_excluded = is_excluded_path(old_file_path, repo_root=self.repo_path)
                new_excluded = is_excluded_path(rel_path, repo_root=self.repo_path)
                if old_excluded and new_excluded:
                    continue
                if not old_excluded and new_excluded:
                    # WP-11.3: moving out of non-excluded scope into excluded dir emits DELETED on old path
                    rel_path = old_file_path
                    change_type = ChangeType.DELETED
                elif old_excluded and not new_excluded:
                    # WP-11.3: moving from excluded dir into non-excluded scope emits ADDED on new path
                    change_type = ChangeType.ADDED
                else:
                    change_type = ChangeType.RENAMED
            else:
                old_path_str = minus_path
                new_path_str = plus_path
                if old_path_str is None and new_path_str is None:
                    continue
                chosen = new_path_str if (new_path_str is not None and new_path_str != "/dev/null") else old_path_str
                if not chosen or chosen == "/dev/null":
                    continue
                rel_path = Path(chosen)
                if not _is_safe_historical_rel_path(rel_path):
                    continue

                if is_new_file or old_path_str == "/dev/null":
                    change_type = ChangeType.ADDED
                elif is_deleted_file or new_path_str == "/dev/null":
                    change_type = ChangeType.DELETED
                else:
                    change_type = ChangeType.MODIFIED

            # Check exclusion filtering
            if is_excluded_path(rel_path, repo_root=self.repo_path):
                continue

            # Split into individual hunks starting with @@
            hunk_matches = list(HUNK_HEADER_REGEX.finditer(chunk))
            if change_type in (ChangeType.RENAMED, ChangeType.DELETED, ChangeType.ADDED) and not hunk_matches:
                # Pure rename, pure cross-boundary deletion, or pure cross-boundary addition (A-02a, WP-11.3)
                hunks.append(
                    DiffHunk(
                        file_path=rel_path,
                        old_file_path=old_file_path,
                        old_start=0,
                        old_lines=0,
                        new_start=0,
                        new_lines=0,
                        change_type=change_type,
                        content="",
                    )
                )
                continue

            for i, match in enumerate(hunk_matches):
                old_start = int(match.group(1))
                old_lines = int(match.group(2)) if match.group(2) is not None else 1
                new_start = int(match.group(3))
                new_lines = int(match.group(4)) if match.group(4) is not None else 1

                # Extract hunk body from this header to next header or end of chunk
                start_pos = match.start()
                end_pos = hunk_matches[i + 1].start() if i + 1 < len(hunk_matches) else len(chunk)
                hunk_content = chunk[start_pos:end_pos].strip()

                hunks.append(
                    DiffHunk(
                        file_path=rel_path,
                        old_file_path=old_file_path,
                        old_start=old_start,
                        old_lines=old_lines,
                        new_start=new_start,
                        new_lines=new_lines,
                        change_type=change_type,
                        content=hunk_content,
                    )
                )

        return hunks

    def create_snapshot(self, base_commit: Optional[str] = None) -> RepositorySnapshot:
        """
        Coordinates Git inspection to assemble an immutable RepositorySnapshot.
        Enforces FR-01 and Option A contract clarification.
        """
        self.validate_repository(self.repo_path)
        current_commit = self.get_head_commit()
        resolved_base = self.get_base_commit(base_commit)
        branch_name = self.get_branch_name()
        tracked_files = self.list_tracked_files()
        test_files = self.list_existing_test_files()
        source_hash = self.compute_source_tree_hash()
        diff_hunks = self.compute_diff(resolved_base)

        return RepositorySnapshot(
            repo_path=self.repo_path,
            current_commit=current_commit,
            base_commit=resolved_base,
            branch_name=branch_name,
            tracked_files=tuple(tracked_files),
            existing_test_files=tuple(test_files),
            source_tree_hash=source_hash,
            is_valid=True,
            created_at=datetime.now(timezone.utc),
            diff_hunks=tuple(diff_hunks),
            affected_symbols=(),  # Populated during Iteration 1.2
            syntax_errors=(),     # Populated during Iteration 1.2
        )
