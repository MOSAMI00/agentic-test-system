"""
Focused unit tests for VE-WP-01 (3/3):
- EX-09 pre-resolve symlink component rejection
- EX-17 staging_root-vs-source_root overlap (with .agentic_test exemption) & cleanup(strict=...)
- OD-EX-03 = A explicit :ro os.chmod (0o755 dirs, 0o644 files)
- OD-EX-05 = A custom test_paths stripping & safe ancestor conftest.py mirroring
"""

import os
from pathlib import Path
import stat
from typing import List, Tuple
from unittest.mock import patch

import pytest

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.staging import CandidateStagingArea, StagingError, StagingPathError


def _cand(cid: str = "c1", path: Path = Path("tests/test_a.py")) -> TestCandidate:
    return TestCandidate(
        candidate_id=cid,
        run_id="run_harden",
        target_symbol_name="pkg.mod.fn",
        test_file_path=path,
        candidate_code="def test_a():\n    assert True\n",
        imports=("import pytest",),
        validation_status=ValidationStatus.PASSED,
    )


def test_ro_permissions_recorded_via_os_chmod(tmp_path: Path) -> None:
    calls: List[Tuple[Path, int]] = []
    real_chmod = os.chmod

    def _record(path: Path, mode: int, *args: object, **kwargs: object) -> None:
        calls.append((Path(path), mode))
        real_chmod(path, mode)

    staging_root = tmp_path / "staging"
    with patch("agentic_test.core.staging.os.chmod", side_effect=_record):
        area = CandidateStagingArea(staging_root)
        staged = area.stage_candidate(_cand(path=Path("tests/sub/test_a.py")))

    assert (staging_root.resolve(), 0o755) in calls
    assert ((staging_root / "tests").resolve(), 0o755) in calls
    assert ((staging_root / "tests" / "sub").resolve(), 0o755) in calls
    assert (staged.resolve(), 0o644) in calls


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits are not enforced on Windows")
def test_ro_permissions_real_mode_bits_posix(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    area = CandidateStagingArea(staging_root)
    staged = area.stage_candidate(_cand(path=Path("tests/sub/test_a.py")))
    assert stat.S_IMODE(staging_root.stat().st_mode) == 0o755
    assert stat.S_IMODE((staging_root / "tests" / "sub").stat().st_mode) == 0o755
    assert stat.S_IMODE(staged.stat().st_mode) == 0o644


def test_ex09_symlink_parent_rejected_before_resolve(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_parent = tmp_path / "link_parent"
    try:
        link_parent.symlink_to(real_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not permitted in this environment")

    with pytest.raises(StagingPathError, match="symlink"):
        CandidateStagingArea(link_parent / "staging")


def test_ex17_overlap_guard_and_agentic_test_exemption(tmp_path: Path) -> None:
    source_root = tmp_path / "repo"
    source_root.mkdir()

    # Equal to source_root
    with pytest.raises(StagingError, match="overlaps source_root"):
        CandidateStagingArea(source_root, source_root=source_root)

    # Contains source_root
    with pytest.raises(StagingError, match="overlaps source_root"):
        CandidateStagingArea(tmp_path, source_root=source_root)

    # Inside source_root outside .agentic_test
    with pytest.raises(StagingError, match="overlaps source_root"):
        CandidateStagingArea(source_root / "staging", source_root=source_root)

    # Inside source_root/.agentic_test is permitted
    ok_root = source_root / ".agentic_test" / "runs" / "r1"
    area = CandidateStagingArea(ok_root, source_root=source_root)
    assert area.staging_root == ok_root.resolve()


def test_ex17_cleanup_default_vs_strict(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    area = CandidateStagingArea(staging_root)
    area.stage_candidate(_cand())
    assert area.staged_count == 1

    # Simulate rmtree leaving the directory behind.
    with patch("agentic_test.core.staging.shutil.rmtree"):
        with pytest.raises(StagingError, match="Failed to remove staging directory"):
            area.cleanup(strict=True)
        assert area.staged_count == 1

        # Default strict=False preserves legacy behavior (clears registries without raising).
        area.cleanup(strict=False)
        assert area.staged_count == 0


def test_test_paths_custom_root_stripping_and_default(tmp_path: Path) -> None:
    area_custom = CandidateStagingArea(tmp_path / "s1", test_paths=(Path("spec"),))
    staged = area_custom.stage_candidate(_cand(path=Path("spec/unit/test_a.py")))
    assert staged == (tmp_path / "s1" / "tests" / "unit" / "test_a.py").resolve()

    area_default = CandidateStagingArea(tmp_path / "s2")
    staged_def = area_default.stage_candidate(_cand(path=Path("tests/unit/test_a.py")))
    assert staged_def == (tmp_path / "s2" / "tests" / "unit" / "test_a.py").resolve()


def test_conftest_mirroring_chain_and_safety(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "spec" / "unit").mkdir(parents=True)
    (repo / "conftest.py").write_text("# repo root conftest must NOT be mirrored\n", encoding="utf-8")
    (repo / "spec" / "conftest.py").write_text("# spec root conftest\n", encoding="utf-8")
    (repo / "spec" / "unit" / "conftest.py").write_text("# unit conftest\n", encoding="utf-8")

    # source_root=None mirrors nothing
    area_none = CandidateStagingArea(tmp_path / "s_none", test_paths=(Path("spec"),))
    assert area_none.mirror_ancestor_conftest(Path("spec/unit/test_x.py")) == []

    # source_root provided mirrors chain inside spec/ only (never repo root)
    area = CandidateStagingArea(
        tmp_path / "s_ok",
        source_root=repo,
        test_paths=(Path("spec"),),
    )
    copied = area.mirror_ancestor_conftest(Path("spec/unit/test_x.py"))
    assert len(copied) == 2
    assert copied[0] == area.tests_dir / "conftest.py"
    assert copied[1] == area.tests_dir / "unit" / "conftest.py"
    assert copied[0].read_text(encoding="utf-8") == "# spec root conftest\n"
    assert copied[1].read_text(encoding="utf-8") == "# unit conftest\n"

    # Missing source_root fails closed
    with pytest.raises(StagingError, match="source_root does not exist"):
        CandidateStagingArea(tmp_path / "s_bad", source_root=tmp_path / "missing_repo")


def test_conftest_mirroring_skips_symlink(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    outside = tmp_path / "outside_conftest.py"
    outside.write_text("# secret\n", encoding="utf-8")
    link = repo / "tests" / "conftest.py"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not permitted in this environment")

    area = CandidateStagingArea(tmp_path / "s_sym", source_root=repo)
    assert area.mirror_ancestor_conftest(Path("tests/test_x.py")) == []


def test_ex09_collision_disambiguated_symlink_rejected(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    area = CandidateStagingArea(staging_root)

    # First candidate claims tests/test_a.py.
    area.stage_candidate(_cand(cid="first", path=Path("tests/test_a.py")))

    outside = tmp_path / "outside.py"
    outside.write_text("orig = 1\n", encoding="utf-8")
    disamb_link = area.tests_dir / "test_a_second.py"
    try:
        disamb_link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not permitted in this environment")

    with pytest.raises(StagingPathError, match="symlink"):
        area.stage_candidate(_cand(cid="second", path=Path("tests/test_a.py")))
    assert outside.read_text(encoding="utf-8") == "orig = 1\n"


def test_source_root_regular_file_fails_closed(tmp_path: Path) -> None:
    file_root = tmp_path / "not_a_dir.py"
    file_root.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(StagingError, match="does not exist or is not a directory"):
        CandidateStagingArea(tmp_path / "staging", source_root=file_root)
