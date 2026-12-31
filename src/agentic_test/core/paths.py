"""
Shared repository path, exclusion, host-read confinement, hashing, and Python decoding utilities.
Layer 2 core primitive module: zero imports from Layer 3+ packages (analysis, execution, etc.).
Implements WP-02: A-03b, A-19a (Option A), A-18b, and A-02c.
"""

import hashlib
import io
import os
from pathlib import Path
import stat
import tokenize
from typing import Callable, Iterable, Optional, Set

# Directory names excluded regardless of depth inside a repository (A-02c).
ANYWHERE_EXCLUDED_DIRS: Set[str] = {
    ".git",
    ".agentic_test",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
}

# Directory names excluded only when located at the repository root (A-02c).
ROOT_SCOPED_EXCLUDED_DIRS: Set[str] = {
    "build",
    "dist",
    "env",
    "venv",
}

# Combined set preserved for backward-compatibility re-exports.
EXCLUDED_DIR_NAMES: Set[str] = ANYWHERE_EXCLUDED_DIRS | ROOT_SCOPED_EXCLUDED_DIRS

# Binary extensions excluded from static ingestion and source hashing.
BINARY_EXTENSIONS: Set[str] = {
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip",
    ".tar", ".gz", ".db", ".sqlite", ".bin",
}

# SQLite sidecar filename suffixes excluded alongside .db / .sqlite (ST-01, OD-RC-01 = A).
SQLITE_SIDECAR_SUFFIXES = (
    ".db-wal", ".db-shm", ".db-journal",
    ".sqlite-wal", ".sqlite-shm", ".sqlite-journal",
    ".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal",
)


def _is_binary_or_sqlite_sidecar(path: Path) -> bool:
    name_lower = path.name.lower()
    return path.suffix.lower() in BINARY_EXTENSIONS or name_lower.endswith(SQLITE_SIDECAR_SUFFIXES)


def is_excluded_path(path: Path, repo_root: Optional[Path] = None) -> bool:
    """
    Checks whether a repository-relative path falls into an excluded directory,
    a nested virtual environment containing ``pyvenv.cfg``, or has a binary extension.

    - ``ANYWHERE_EXCLUDED_DIRS`` and ``*.egg-info`` are excluded at any depth.
    - ``ROOT_SCOPED_EXCLUDED_DIRS`` (``build``, ``dist``, ``env``, ``venv``) are
      excluded only at repository root (first path segment).
    - When ``repo_root`` is provided, any nested directory containing ``pyvenv.cfg``
      is excluded.
    - If ``path`` is absolute and ``repo_root`` is provided, it is converted to a
      repository-relative path first so host parent directory names (e.g. ``/build/repo``)
      do not falsely exclude repository files.
    """
    rel_path = path
    if repo_root is not None and path.is_absolute():
        try:
            rel_path = path.relative_to(repo_root)
        except ValueError:
            try:
                rel_path = path.relative_to(repo_root.resolve())
            except ValueError:
                return _is_binary_or_sqlite_sidecar(path)

    parts = rel_path.parts
    if not parts:
        return False

    # 1. Anywhere-excluded directory names and *.egg-info
    for part in parts:
        if part in ANYWHERE_EXCLUDED_DIRS or part.endswith(".egg-info"):
            return True

    # 2. Root-scoped directory names (only first segment of repo-relative path)
    if parts[0] in ROOT_SCOPED_EXCLUDED_DIRS:
        return True

    # 3. Nested virtual environments identified by pyvenv.cfg (when repo_root is known)
    if repo_root is not None and len(parts) > 1:
        curr = repo_root
        for part in parts[:-1]:
            curr = curr / part
            try:
                if (curr / "pyvenv.cfg").is_file():
                    return True
            except OSError:
                continue

    # 4. Binary file extensions and SQLite sidecar files (ST-01)
    if _is_binary_or_sqlite_sidecar(rel_path):
        return True

    return False


def is_confined_repo_path(repo_root: Path, candidate_path: Path) -> bool:
    """
    Host-side repository-path confinement guard (A-19a Option A, WP-11.1).

    Rejects:
    - paths containing parent traversals (``..``),
    - absolute paths outside ``repo_root`` (or ``repo_root.resolve()``),
    - symbolic links at ANY path component below ``repo_root`` (including
      intra-repository symlinks and dangling symlinks), and
    - paths resolving outside ``repo_root.resolve()``.

    Does NOT require the terminal path to exist on disk, allowing callers to
    distinguish unstaged deletions from security boundary violations.
    """
    try:
        repo_root_resolved = repo_root.resolve()
    except OSError:
        return False

    if candidate_path.is_absolute():
        base = repo_root
        try:
            rel_path = candidate_path.relative_to(repo_root)
        except ValueError:
            try:
                rel_path = candidate_path.relative_to(repo_root_resolved)
                base = repo_root_resolved
            except ValueError:
                return False
    else:
        base = repo_root
        rel_path = candidate_path

    if not rel_path.parts or ".." in rel_path.parts:
        return False

    curr = base
    for part in rel_path.parts:
        curr = curr / part
        try:
            if curr.is_symlink():
                return False
        except OSError:
            return False

    try:
        resolved = curr.resolve()
    except OSError:
        return False

    return resolved.is_relative_to(repo_root_resolved)


def is_safe_repo_file(repo_root: Path, candidate_path: Path) -> bool:
    """
    Host-side repository-read confinement guard (A-19a, Option A).

    Enforces ``is_confined_repo_path`` AND requires the terminal target to be an
    existing regular file.
    """
    if not is_confined_repo_path(repo_root, candidate_path):
        return False

    target = candidate_path if candidate_path.is_absolute() else (repo_root / candidate_path)
    try:
        return target.resolve().is_file()
    except OSError:
        return False


def hash_relative_files(root: Path, rel_paths: Iterable[Path]) -> str:
    """
    Computes a deterministic SHA-256 digest over ``rel_paths`` under ``root``.

    Deduplicates and sorts paths canonically by ``rel.as_posix()``, serializing
    each readable regular file as ``f"{rel.as_posix()}:{sha256_hex}\\n"``.

    NOTE: This helper intentionally does NOT apply ``is_safe_repo_file`` so callers
    retain independent file-selection and confinement policies (e.g. Execution's
    ``INV-02`` disk collector remains unchanged in WP-02).
    """
    hasher = hashlib.sha256()
    unique_sorted = sorted(set(rel_paths), key=lambda p: p.as_posix())
    for rel_path in unique_sorted:
        full_path = root / rel_path
        if full_path.is_file():
            try:
                file_hash = hashlib.sha256(full_path.read_bytes()).hexdigest()
                hasher.update(f"{rel_path.as_posix()}:{file_hash}\n".encode("utf-8"))
            except OSError:
                continue
    return hasher.hexdigest()


def _digest_records(records: Iterable[tuple[str, str, str]]) -> str:
    """
    Canonically sorts and digests ``(kind, rel_posix, payload)`` records into a
    SHA-256 hex string using unambiguous NUL-separated UTF-8 encoding with
    ``surrogateescape`` so undecodable filesystem bytes never fail encoding.
    Any residual ``UnicodeEncodeError`` is surfaced as ``OSError``.
    """
    sorted_records = sorted(records, key=lambda item: (item[1], item[0], item[2]))
    hasher = hashlib.sha256()
    for kind, rel_posix, payload in sorted_records:
        try:
            encoded = f"{kind}\0{rel_posix}\0{payload}\0".encode("utf-8", "surrogateescape")
        except UnicodeEncodeError as err:
            raise OSError(f"Failed to encode tree-hash record for {rel_posix!r}: {err}") from err
        hasher.update(encoded)
    return hasher.hexdigest()


def hash_tree_safe(
    root: Path,
    *,
    exclude_fn: Optional[Callable[[Path, Path], bool]] = None,
) -> str:
    """
    Computes a deterministic, symlink-safe SHA-256 tree hash under ``root``.

    - Leaves ``hash_relative_files`` untouched (additive primitive for VE-WP-02 / EX-15).
    - Fails closed on missing roots (``FileNotFoundError``), non-directory roots
      (``NotADirectoryError``), and unreadable directories or files (``OSError``).
    - Traverses with ``os.walk(root, followlinks=False, onerror=...)`` so symlinks
      beneath ``root`` are NEVER dereferenced.
    - Every symlink (file symlink, directory symlink, dangling symlink, external symlink)
      found in ``dirnames`` or ``filenames`` is recorded literally without dereferencing
      as ``("L", rel.as_posix(), os.readlink(full_path))``.
    - Every non-symlink entry in ``filenames`` is checked with ``os.lstat`` and
      ``stat.S_ISREG`` before reading; FIFOs, sockets, devices, or other non-regular
      entries raise ``OSError`` (fail closed) and are never opened or read.
    - Every regular file is recorded as ``("F", rel.as_posix(), sha256_hex)``.
    - Records are sorted canonically and encoded as unambiguous NUL-separated UTF-8
      fields with ``surrogateescape`` (``b"<kind>\\x00<posix rel>\\x00<payload>\\x00"``)
      via ``_digest_records`` so filenames containing ``:``, newlines, or undecodable
      bytes cannot forge records or raise ``UnicodeEncodeError``. Residual encoding
      errors surface as ``OSError``.
    - Empty directories are not part of the hash (matching ``compute_tree_hash``).
    - Default exclusion uses ``is_excluded_path(rel, repo_root=root)``.
    - Note: if ``root`` itself is a symlink to a directory, ``os.walk`` follows it;
      this helper intentionally documents rather than rejects that case.
    """
    if not os.path.lexists(root) or not root.exists():
        raise FileNotFoundError(f"Tree-hash root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Tree-hash root is not a directory: {root}")

    effective_exclude = exclude_fn if exclude_fn is not None else lambda rel, r: is_excluded_path(rel, repo_root=r)

    def _raise_os_error(err: OSError) -> None:
        raise err

    records: list[tuple[str, str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_raise_os_error):
        dir_p = Path(dirpath)

        # Inspect dirnames for directory symlinks and excluded directories.
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            full_d = dir_p / dname
            rel_d = full_d.relative_to(root)
            if effective_exclude(rel_d, root):
                continue
            if os.path.islink(full_d):
                target = os.readlink(full_d)
                records.append(("L", rel_d.as_posix(), target))
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            full_f = dir_p / fname
            rel_f = full_f.relative_to(root)
            if effective_exclude(rel_f, root):
                continue
            if os.path.islink(full_f):
                target = os.readlink(full_f)
                records.append(("L", rel_f.as_posix(), target))
            else:
                st = os.lstat(full_f)
                if not stat.S_ISREG(st.st_mode):
                    raise OSError(f"Non-regular file encountered during tree hashing: {full_f}")
                file_hash = hashlib.sha256(full_f.read_bytes()).hexdigest()
                records.append(("F", rel_f.as_posix(), file_hash))

    return _digest_records(records)


def decode_python_bytes(raw: bytes) -> str:
    """
    Decodes raw Python source bytes strictly without executing code (A-18b).

    Uses ``tokenize.detect_encoding`` to respect UTF-8 BOM (``utf-8-sig``) and
    PEP 263 encoding cookies (e.g. ``# -*- coding: cp1256 -*-`` or ``latin-1``).
    Never silently replaces invalid bytes; raises ``UnicodeDecodeError``,
    ``LookupError``, or ``SyntaxError`` on invalid encodings or byte sequences.
    """
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    return raw.decode(encoding)


def read_python_source(path: Path) -> str:
    """
    Reads a Python source file from disk and decodes it strictly via
    ``decode_python_bytes`` (UTF-8 BOM and PEP 263 aware, zero code execution).
    """
    return decode_python_bytes(path.read_bytes())
