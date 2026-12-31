"""DFR-WP-10 P1 tests: CLI reuses engine's single SQLite connection."""

from pathlib import Path
import subprocess
from unittest.mock import patch
from typer.testing import CliRunner

from agentic_test.cli.app import app


def _make_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True, capture_output=True)
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def test_dfr_wp10_cli_run_opens_single_database_connection(tmp_path: Path) -> None:
    from agentic_test.storage import database as db_mod
    from agentic_test.cli import service_factory as sf_mod

    repo = _make_git_repo(tmp_path)
    db = tmp_path / "single.db"
    open_calls = 0
    real_init = db_mod.init_database

    def _counting_init(*args: object, **kwargs: object) -> object:
        nonlocal open_calls
        open_calls += 1
        return real_init(*args, **kwargs)  # type: ignore[arg-type]

    runner = CliRunner()
    with patch("agentic_test.cli.app.init_database", side_effect=_counting_init), patch.object(
        sf_mod, "init_database", side_effect=_counting_init
    ):
        res = runner.invoke(app, ["run", "--repo", str(repo), "--db", str(db), "--offline"])

    assert res.exit_code == 0, res.output
    assert open_calls == 1, f"Expected 1 init_database call, got {open_calls}"
