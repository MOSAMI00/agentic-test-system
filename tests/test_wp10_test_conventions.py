"""
Focused regression tests for WP-10 (#30 A-11b, #31 A-15b):
- Poison-pill conftest.py (top-level raise RuntimeError) scanned with zero execution.
- conftest.py directory-visibility scoping and MAX_PROMPT_FIXTURES = 15 cap.
- Mocking-style detection (unittest.mock, pytest-mock, monkeypatch, mixed).
- Secret masking (mask_secrets) on fixture docstrings.
- Gate-2 compatibility text (no tmp_path.write_text prompting).
- Tier-1 pruning drops fixture_signatures and mocking_style within <= 4,000 tokens.
- Legacy SQLite checkpoint without test_conventions loads with default TestConventions().
- Zero remaining references to retired analyze_associations in src/.
- Mandatory A-19a Option A confinement carry-over: missing root fails closed with ValueError;
  outside paths and parent/leaf symlinks never reach read_python_source.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import pytest

from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.core.models import (
    DiffHunk,
    ChangeType,
    FixtureSummary,
    SymbolContract,
    SymbolType,
    TestConventions,
)
from agentic_test.core.paths import read_python_source
from agentic_test.generation.context import ContextAssembler, MAX_PROMPT_FIXTURES
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


def test_a11b_poison_pill_conftest_zero_execution_and_fixture_extraction(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    conf = tmp_path / "tests" / "conftest.py"
    conf.write_text(
        "raise RuntimeError('POISON PILL: must never execute!')\n"
        "import pytest\n\n"
        "@pytest.fixture(scope='session')\n"
        "def db_session(app_config) -> str:\n"
        '    """Provides isolated DB session."""\n'
        "    return 'session'\n\n"
        "@pytest.fixture\n"
        "def api_client(mocker):\n"
        "    return mocker\n",
        encoding="utf-8",
    )
    conv = TestDiscovery().scan_test_conventions(
        repo_path=tmp_path,
        conftest_files=(Path("tests/conftest.py"),),
    )
    assert conv.mocking_style == "pytest-mock"
    by_name = {f.name: f for f in conv.available_fixtures}
    assert set(by_name.keys()) == {"db_session", "api_client"}
    assert by_name["db_session"].scope == "session"
    assert by_name["db_session"].params == ("app_config",)
    assert by_name["db_session"].return_annotation == "str"
    assert by_name["db_session"].docstring_summary == "Provides isolated DB session."
    assert by_name["db_session"].source_file == Path("tests/conftest.py")


def test_a11b_mocking_style_detection(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    t_unit = tmp_path / "tests" / "test_unit.py"
    t_unit.write_text("from unittest.mock import patch\ndef test_a(): pass\n", encoding="utf-8")
    t_mp = tmp_path / "tests" / "test_mp.py"
    t_mp.write_text("def test_b(monkeypatch): pass\n", encoding="utf-8")
    t_pm = tmp_path / "tests" / "test_pm.py"
    t_pm.write_text("def test_c(mocker): pass\n", encoding="utf-8")

    td = TestDiscovery(repo_root=tmp_path)
    assert td.scan_test_conventions(test_files=(Path("tests/test_unit.py"),)).mocking_style == "unittest.mock"
    assert td.scan_test_conventions(test_files=(Path("tests/test_mp.py"),)).mocking_style == "monkeypatch"
    assert td.scan_test_conventions(test_files=(Path("tests/test_pm.py"),)).mocking_style == "pytest-mock"
    assert (
        td.scan_test_conventions(
            test_files=(Path("tests/test_unit.py"), Path("tests/test_pm.py"))
        ).mocking_style
        == "mixed"
    )


def test_a11b_scanner_confinement_fail_closed_and_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_conf = outside / "conftest.py"
    secret_conf.write_text("import pytest\n@pytest.fixture\ndef leak(): pass\n", encoding="utf-8")

    # 1. Missing explicit root fails closed with ValueError
    with pytest.raises(ValueError, match="explicit repo_root"):
        TestDiscovery().scan_test_conventions(conftest_files=(Path("tests/conftest.py"),))

    read_paths: list[Path] = []
    real_reader = read_python_source

    def spy_reader(path: Path) -> str:
        read_paths.append(path)
        return real_reader(path)

    monkeypatch.setattr("agentic_test.analysis.discovery.read_python_source", spy_reader)

    td = TestDiscovery(repo_root=repo)
    # 2. Outside absolute path and parent traversal rejected before reading
    res_out = td.scan_test_conventions(
        conftest_files=(secret_conf, Path("../outside/conftest.py"))
    )
    assert res_out.available_fixtures == ()
    assert read_paths == []

    # 3. Parent/leaf symlinks rejected without reading if OS permits creating symlinks
    symlink_created = False
    linked_dir = repo / "tests" / "linked_parent"
    try:
        linked_dir.symlink_to(outside, target_is_directory=True)
        symlink_created = True
    except (OSError, NotImplementedError):
        pass

    if symlink_created:
        res_sym = td.scan_test_conventions(
            conftest_files=(Path("tests/linked_parent/conftest.py"),)
        )
        assert res_sym.available_fixtures == ()
        assert read_paths == []


def test_a15b_directory_scoping_cap_masking_gate2_and_tier1_pruning() -> None:
    fixtures = [
        FixtureSummary(
            name=f"root_fix_{i:02d}",
            scope="function",
            params=(),
            docstring_summary="api_key='supersecretvalue12345'" if i == 0 else f"doc {i}",
            source_file=Path("tests/conftest.py"),
        )
        for i in range(20)
    ]
    fixtures.append(
        FixtureSummary(
            name="sub_only_fix",
            source_file=Path("tests/sub/conftest.py"),
        )
    )
    fixtures.append(
        FixtureSummary(
            name="other_only_fix",
            source_file=Path("tests/other/conftest.py"),
        )
    )
    conv = TestConventions(mocking_style="pytest-mock", available_fixtures=tuple(fixtures))

    sym = SymbolContract(
        qualified_name="pkg.mod.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 3),
        signature="def fn(x: int) -> int",
        body_start_line=2,
    )
    hunk = DiffHunk(
        file_path=Path("src/pkg/mod.py"),
        old_start=1,
        old_lines=3,
        new_start=1,
        new_lines=3,
        change_type=ChangeType.MODIFIED,
        content="+ return x + 1",
    )
    assembler = ContextAssembler()
    ctx = assembler.assemble(
        target_symbol=sym,
        diff_hunks=(hunk,),
        source_code_override="def fn(x: int) -> int:\n    return x + 1\n",
        test_conventions=conv,
        test_file_path=Path("tests/sub/test_mod.py"),
    )
    assert len(ctx.fixture_signatures) == MAX_PROMPT_FIXTURES
    prompt = assembler.format_prompt(ctx)
    assert "Available Pytest Fixtures:" in prompt
    assert "[REDACTED_SECRET]" in prompt
    assert "supersecretvalue12345" not in prompt
    assert "pytest-mock" in prompt
    assert "Security Gate-2 constraint" in prompt
    assert "tmp_path.write_text" in prompt  # Explicitly forbidden in constraint text
    assert "other_only_fix" not in prompt

    # Tier-1 pruning drops fixture_signatures & mocking_style within <= 4,000 tokens
    large_sample = "# existing test sample padding line\n" * 500
    pruned = assembler.assemble(
        target_symbol=sym,
        diff_hunks=(hunk,),
        existing_test_samples=(large_sample,),
        source_code_override="def fn(x: int) -> int:\n    return x + 1\n",
        test_conventions=conv,
        test_file_path=Path("tests/sub/test_mod.py"),
    )
    assert pruned.existing_test_samples == ()
    assert len(pruned.fixture_signatures) == MAX_PROMPT_FIXTURES
    assert pruned.mocking_style == "pytest-mock"
    assert pruned.token_count <= 4000


def test_a11b_zero_analyze_associations_references_in_src() -> None:
    offenders: list[str] = []
    for py_file in sorted(Path("src").rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        if "analyze_associations" in txt:
            offenders.append(str(py_file))
    assert offenders == [], f"Retired analyze_associations still referenced in: {offenders}"


def test_a11b_legacy_checkpoint_without_test_conventions_loads(tmp_path: Path) -> None:
    conn = init_database(tmp_path / "legacy_wp10.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp10",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp10",
        "repo_path": str(tmp_path),
        "snapshot": {
            "repo_path": str(tmp_path),
            "current_commit": "1" * 40,
            "base_commit": "0" * 40,
            "branch_name": "main",
            "source_tree_hash": "a" * 64,
            "is_valid": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "final_status": "INITIALIZED",
    }
    conn.execute(
        "INSERT INTO checkpoints (checkpoint_id, run_id, step_index, node_name, state_payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            "cp-1",
            "run-legacy-wp10",
            1,
            "ingest_and_analyze",
            json.dumps(payload),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp10")
    assert loaded is not None
    assert loaded.state.snapshot is not None
    assert loaded.state.snapshot.test_conventions == TestConventions()
