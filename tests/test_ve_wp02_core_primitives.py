"""
Focused unit tests for VE-WP-02 core primitives:
- Additive ``hash_tree_safe`` in ``agentic_test.core.paths`` (EX-15 core primitive).
- Frozen ``SandboxConfig`` / ``ExecutionRawResult`` and strict bounds validators (EX-11, EX-16).
"""

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError
import pytest

from agentic_test.core.paths import hash_tree_safe
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig


# ---------------------------------------------------------------------------
# EX-15: hash_tree_safe
# ---------------------------------------------------------------------------


def test_hash_tree_safe_regular_and_nested_files_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "pkg" / "b.py").write_text("y = 2\n", encoding="utf-8")

    h1 = hash_tree_safe(root)
    h2 = hash_tree_safe(root)
    assert h1 == h2
    assert len(h1) == 64

    (root / "pkg" / "b.py").write_text("y = 3\n", encoding="utf-8")
    h3 = hash_tree_safe(root)
    assert h3 != h1


def test_hash_tree_safe_respects_exclusions(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    cache = root / "__pycache__"
    cache.mkdir(parents=True)
    (root / "mod.py").write_text("v = 1\n", encoding="utf-8")

    h_before = hash_tree_safe(root)
    (cache / "mod.cpython-312.pyc").write_bytes(b"bytecode")
    h_after = hash_tree_safe(root)
    assert h_after == h_before

    custom_h1 = hash_tree_safe(root, exclude_fn=lambda rel, _r: rel.name == "ignored.py")
    (root / "ignored.py").write_text("ignored = True\n", encoding="utf-8")
    custom_h2 = hash_tree_safe(root, exclude_fn=lambda rel, _r: rel.name == "ignored.py")
    assert custom_h2 == custom_h1


def test_hash_tree_safe_missing_or_file_root_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        hash_tree_safe(missing)

    regular_file = tmp_path / "file.py"
    regular_file.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        hash_tree_safe(regular_file)


def test_hash_tree_safe_unreadable_entry_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    secret_dir = root / "secret_dir"
    secret_dir.mkdir(parents=True)
    (root / "ok.py").write_text("ok = True\n", encoding="utf-8")
    (secret_dir / "hidden.py").write_text("hidden = True\n", encoding="utf-8")

    # Verify os.walk onerror propagates OSError fail-closed.
    def _walk_with_onerror(
        top: Any,
        followlinks: bool = False,
        onerror: Any = None,
    ) -> Any:
        if onerror is not None:
            onerror(PermissionError(13, "Permission denied", str(secret_dir)))
        return iter(())

    with patch("agentic_test.core.paths.os.walk", side_effect=_walk_with_onerror):
        with pytest.raises(OSError, match="Permission denied"):
            hash_tree_safe(root)

    # On POSIX hosts with non-root UID, also exercise a real chmod(0o000) directory.
    if os.name == "nt":
        pytest.skip("Windows does not reliably deny owner directory reads via chmod(0o000)")
    if getattr(os, "geteuid", lambda: -1)() == 0:
        pytest.skip("Running as root bypasses chmod(0o000) directory permission denial")
    secret_dir.chmod(0o000)
    try:
        with pytest.raises(OSError):
            hash_tree_safe(root)
    finally:
        secret_dir.chmod(0o755)


def test_hash_tree_safe_symlinks_literal_and_non_dereferencing(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "real.py").write_text("real = 1\n", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.py"
    outside_file.write_text("SECRET = 'v1'\n", encoding="utf-8")

    file_link = root / "link_to_file.py"
    dir_link = root / "link_to_dir"
    dangling_link = root / "dangling.py"
    ext_link = root / "ext_link.py"
    try:
        file_link.symlink_to(root / "real.py")
        dir_link.symlink_to(outside_dir, target_is_directory=True)
        dangling_link.symlink_to(root / "nonexistent_target.py")
        ext_link.symlink_to(outside_file)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")

    h1 = hash_tree_safe(root)

    # Modifying external target content must NOT affect hash (no dereferencing).
    outside_file.write_text("SECRET = 'v2'\n", encoding="utf-8")
    h2 = hash_tree_safe(root)
    assert h2 == h1

    # Changing a symlink's literal target MUST change the hash.
    dangling_link.unlink()
    dangling_link.symlink_to(root / "other_missing.py")
    h3 = hash_tree_safe(root)
    assert h3 != h1


def test_hash_tree_safe_follows_symlinked_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real_root"
    real_root.mkdir()
    (real_root / "a.py").write_text("x = 1\n", encoding="utf-8")
    link_root = tmp_path / "link_root"
    try:
        link_root.symlink_to(real_root, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit creating directory symlinks in this environment")

    assert hash_tree_safe(link_root) == hash_tree_safe(real_root)


# ---------------------------------------------------------------------------
# EX-11 & EX-16: SandboxConfig and ExecutionRawResult
# ---------------------------------------------------------------------------


def test_sandbox_config_and_raw_result_are_frozen() -> None:
    config = SandboxConfig()
    with pytest.raises(ValidationError):
        config.timeout_sec = 10.0

    raw = ExecutionRawResult(
        exit_code=0,
        stdout="ok",
        stderr="",
        duration_sec=0.1,
        timed_out=False,
        oom_killed=False,
    )
    with pytest.raises(ValidationError):
        raw.exit_code = 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout_sec", True),
        ("timeout_sec", False),
        ("timeout_sec", "30"),
        ("timeout_sec", float("nan")),
        ("timeout_sec", float("inf")),
        ("timeout_sec", float("-inf")),
        ("timeout_sec", 0),
        ("timeout_sec", -1.5),
        ("cpu_quota", True),
        ("cpu_quota", False),
        ("cpu_quota", "1.0"),
        ("cpu_quota", float("nan")),
        ("cpu_quota", float("inf")),
        ("cpu_quota", float("-inf")),
        ("cpu_quota", 0.0),
        ("cpu_quota", -0.5),
        ("pids_limit", True),
        ("pids_limit", False),
        ("pids_limit", "100"),
        ("pids_limit", 1.5),
        ("pids_limit", 0),
        ("pids_limit", -1),
        ("image_tag", ""),
        ("image_tag", "   "),
        ("memory_limit", ""),
        ("memory_limit", "  "),
    ],
)
def test_sandbox_config_rejects_invalid_numeric_bounds(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        SandboxConfig(**{field: value})


def test_sandbox_config_accepts_valid_values_and_defaults() -> None:
    default_cfg = SandboxConfig()
    assert default_cfg.image_tag == "agentic-runner:0.1.0"
    assert default_cfg.timeout_sec == 30.0
    assert default_cfg.memory_limit == "512m"
    assert default_cfg.cpu_quota == 1.0
    assert default_cfg.pids_limit == 100
    assert default_cfg.network_disabled is True

    custom_cfg = SandboxConfig(
        image_tag="custom-runner:v2",
        timeout_sec=0.05,
        memory_limit="1024m",
        cpu_quota=2,
        pids_limit=50,
    )
    assert custom_cfg.timeout_sec == 0.05
    assert custom_cfg.cpu_quota == 2.0
    assert custom_cfg.pids_limit == 50


def test_sandbox_config_mutable_dict_behavior_documented() -> None:
    config = SandboxConfig()
    assert isinstance(config.read_only_mounts, dict)
    assert isinstance(config.read_write_mounts, dict)
    assert isinstance(config.environment_vars, dict)

    # Because mount/env fields remain Dict (Q1), hashing SandboxConfig raises TypeError.
    with pytest.raises(TypeError, match="unhashable type"):
        hash(config)


# ---------------------------------------------------------------------------
# VE-WP-02 (2/2): hardened hash_tree_safe tests
# ---------------------------------------------------------------------------


def test_hash_tree_safe_empty_directories_excluded_from_hash(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")

    h_before = hash_tree_safe(root)
    (root / "empty_sub" / "nested_empty").mkdir(parents=True)
    h_after = hash_tree_safe(root)
    assert h_after == h_before


def test_hash_tree_safe_unreadable_dir_real_os_walk_onerror(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    secret_dir = root / "secret_dir"
    secret_dir.mkdir(parents=True)
    (root / "ok.py").write_text("ok = True\n", encoding="utf-8")

    real_scandir = os.scandir

    def _scandir_fail(path: Any = ".") -> Any:
        if Path(path) == secret_dir:
            raise PermissionError(13, "Permission denied", str(secret_dir))
        return real_scandir(path)

    # Exercises the REAL stdlib os.walk onerror callback cross-platform.
    with patch("os.scandir", side_effect=_scandir_fail):
        with pytest.raises(OSError, match="Permission denied"):
            hash_tree_safe(root)


def test_hash_tree_safe_unreadable_file_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    target = root / "locked.py"
    target.write_text("secret = 1\n", encoding="utf-8")

    real_read_bytes = Path.read_bytes

    def _read_fail(self: Path) -> bytes:
        if self == target:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_bytes(self)

    with patch.object(Path, "read_bytes", _read_fail):
        with pytest.raises(OSError, match="Permission denied"):
            hash_tree_safe(root)


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX filenames with ':' and newline are not permitted on Windows",
)
def test_hash_tree_safe_crafted_names_unambiguous_records(tmp_path: Path) -> None:
    tree_a = tmp_path / "tree_a"
    tree_b = tmp_path / "tree_b"
    tree_a.mkdir()
    tree_b.mkdir()

    # Crafted name containing ':' and newline that could forge old "kind:rel:payload\n" records.
    (tree_a / "a:dead\nL:b").write_text("one", encoding="utf-8")
    (tree_b / "a").write_text("dead", encoding="utf-8")
    (tree_b / "b").write_text("one", encoding="utf-8")

    ha1 = hash_tree_safe(tree_a)
    ha2 = hash_tree_safe(tree_a)
    hb = hash_tree_safe(tree_b)
    assert ha1 == ha2
    assert ha1 != hb


@pytest.mark.skipif(os.name == "nt", reason="os.mkfifo is POSIX-only")
def test_hash_tree_safe_fifo_raises_os_error_without_hanging(tmp_path: Path) -> None:
    import signal

    mkfifo_fn = getattr(os, "mkfifo", None)
    sigalrm = getattr(signal, "SIGALRM", None)
    alarm_fn = getattr(signal, "alarm", None)
    if mkfifo_fn is None or sigalrm is None or alarm_fn is None:
        pytest.skip("POSIX mkfifo/SIGALRM unavailable in this environment")

    root = tmp_path / "repo"
    root.mkdir()
    fifo_path = root / "pipe.fifo"
    mkfifo_fn(fifo_path)

    def _timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("hash_tree_safe hung on FIFO entry")

    old_handler = signal.signal(sigalrm, _timeout)
    alarm_fn(5)
    try:
        with pytest.raises(OSError, match="Non-regular file"):
            hash_tree_safe(root)
    finally:
        alarm_fn(0)
        signal.signal(sigalrm, old_handler)


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows does not reliably deny owner directory reads via chmod(0o000)",
)
@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="Running as root bypasses chmod(0o000) directory permission denial",
)
def test_hash_tree_safe_chmod_unreadable_dir_posix(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    secret_dir = root / "secret_dir"
    secret_dir.mkdir(parents=True)
    (secret_dir / "hidden.py").write_text("x = 1\n", encoding="utf-8")
    secret_dir.chmod(0o000)
    try:
        with pytest.raises(OSError):
            hash_tree_safe(root)
    finally:
        secret_dir.chmod(0o755)


# ---------------------------------------------------------------------------
# VE-WP-02 (3/3): _digest_records collision & surrogateescape tests
# ---------------------------------------------------------------------------


def test_digest_records_prevents_collisions_and_handles_surrogateescape() -> None:
    from agentic_test.core.paths import _digest_records

    # Record lists that would serialize identically under "kind:rel:payload\n":
    rec_a = [("F", "a:dead\nL:b", "one")]
    rec_b = [("F", "a", "dead"), ("L", "b", "one")]
    assert _digest_records(rec_a) != _digest_records(rec_b)
    assert _digest_records(rec_a) == _digest_records(list(rec_a))

    # Surrogate-escaped bytes (e.g., POSIX raw b"\xff") encode cleanly without UnicodeEncodeError.
    bad_name_1 = os.fsdecode(b"bad_\xff_1.py") if os.name != "nt" else "bad_\udcff_1.py"
    bad_name_2 = os.fsdecode(b"bad_\xfe_2.py") if os.name != "nt" else "bad_\udcfe_2.py"
    h1 = _digest_records([("F", bad_name_1, "abc")])
    h2 = _digest_records([("F", bad_name_2, "abc")])
    assert h1 == _digest_records([("F", bad_name_1, "abc")])
    assert h1 != h2


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows rejects undecodable raw bytes in filesystem filenames",
)
def test_hash_tree_safe_undecodable_filename_bytes_posix(tmp_path: Path) -> None:
    tree_a = tmp_path / "tree_a"
    tree_b = tmp_path / "tree_b"
    tree_a.mkdir()
    tree_b.mkdir()

    name_a = os.fsdecode(b"file_\xff_a.py")
    name_b = os.fsdecode(b"file_\xfe_b.py")
    (tree_a / name_a).write_text("x = 1\n", encoding="utf-8")
    (tree_b / name_b).write_text("x = 1\n", encoding="utf-8")

    ha1 = hash_tree_safe(tree_a)
    ha2 = hash_tree_safe(tree_a)
    hb = hash_tree_safe(tree_b)
    assert ha1 == ha2
    assert ha1 != hb
