"""
Planning WP-08g integration tests: annotation-only members (ast.AnnAssign with
value is None) inside Protocol classes are declarative (PL-04, OD-04 = A).

Drives real AnalysisService.analyze() -> ExecutionPlanner.plan() over temporary
Git repositories under pytest tmp_path (Diff and Bootstrap modes; no Docker,
LLM, or network).
"""

from pathlib import Path
import subprocess
from typing import Tuple

import pytest

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import ProjectLayout, RepositorySnapshot, WorkflowRoute
from agentic_test.planning.planner import ExecutionPlanner


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_and_edit(
    tmp_path: Path,
    name: str,
    before: str,
    after: str,
) -> RepositorySnapshot:
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "m.py").write_text(before, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "m.py").write_text(after, encoding="utf-8", newline="\n")
    snap = AnalysisService().analyze(repo, base_commit=base)
    return snap.model_copy(
        update={"project_layout": ProjectLayout(source_roots=(Path("src"),))}
    )


@pytest.mark.parametrize(
    ("case_id", "before", "after", "target_cls", "exp_flag", "exp_diff_route", "exp_diff_targets", "exp_boot_route", "exp_boot_targets"),
    [
        (
            "P1_fields_only",
            "from typing import Protocol\nclass P(Protocol):\n    name: str\n",
            "from typing import Protocol\nclass P(Protocol):\n    name: str\n    age: int\n",
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P2_fields_plus_stubs",
            "from typing import Protocol\nclass P(Protocol):\n    name: str\n    def run(self) -> None: ...\n",
            "from typing import Protocol, runtime_checkable\n@runtime_checkable\nclass P(Protocol):\n    name: str\n    def run(self) -> None: ...\n",
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P3_fields_plus_concrete",
            "from typing import Protocol\nclass P(Protocol):\n    name: str\n    def run(self) -> int:\n        return 1\n",
            "from typing import Protocol\nclass P(Protocol):\n    name: str\n    def run(self) -> int:\n        return 2\n",
            "m.P", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P.run"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P.run"],
        ),
        (
            "P4_field_with_value",
            "from typing import Protocol\nclass P(Protocol):\n    x: int = 0\n",
            "from typing import Protocol\nclass P(Protocol):\n    x: int = 1\n",
            "m.P", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"],
        ),
        (
            "P5_classvar_final_annotated",
            "from typing import Annotated, ClassVar, Final, Protocol\nclass P(Protocol):\n    a: ClassVar[int]\n    b: Final[str]\n    c: Annotated[int, 'meta']\n    d: 'P'\n",
            "from typing import Annotated, ClassVar, Final, Protocol\nclass P(Protocol):\n    a: ClassVar[int]\n    b: Final[str]\n    c: Annotated[int, 'meta']\n    d: 'P'\n    e: str\n",
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P6a_generic_protocol",
            "from typing import Protocol, TypeVar\nT = TypeVar('T')\nclass P(Protocol[T]):\n    item: T\n",
            "from typing import Protocol, TypeVar\nT = TypeVar('T')\nclass P(Protocol[T]):\n    item: T\n    count: int\n",
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P6b_base_protocol_fields",
            "from typing import Protocol\nclass Base(Protocol):\n    x: int\n",
            "from typing import Protocol\nclass Base(Protocol):\n    x: int\n    y: int\n",
            "m.Base", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P6b_sub_without_protocol_base",
            "from typing import Protocol\nclass Base(Protocol):\n    x: int\nclass Sub(Base):\n    y: str\n",
            "from typing import Protocol\nclass Base(Protocol):\n    x: int\nclass Sub(Base):\n    y: str\n    z: float\n",
            "m.Sub", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.Sub"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.Sub"],
        ),
        (
            "P7_runtime_checkable",
            "from typing import Protocol, runtime_checkable\n@runtime_checkable\nclass P(Protocol):\n    name: str\n",
            "from typing import Protocol, runtime_checkable\n@runtime_checkable\nclass P(Protocol):\n    name: str\n    tag: str\n",
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P8_dataclass_protocol",
            "from dataclasses import dataclass\nfrom typing import Protocol\n@dataclass\nclass P(Protocol):\n    name: str\n",
            "from dataclasses import dataclass\nfrom typing import Protocol\n@dataclass\nclass P(Protocol):\n    name: str\n    tag: str\n",
            "m.P", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"],
        ),
        (
            "P9_non_protocol_fields",
            "class P:\n    name: str\n",
            "class P:\n    name: str\n    tag: str\n",
            "m.P", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"],
        ),
        (
            "P10a_typeddict",
            "from typing import TypedDict\nclass P(TypedDict):\n    name: str\n",
            "from typing import TypedDict\nclass P(TypedDict):\n    name: str\n    tag: str\n",
            # WP-08h: annotation-only TypedDict is now treated as a declarative stub.
            "m.P", True, WorkflowRoute.ROUTE_NO_OP, [], WorkflowRoute.ROUTE_NO_OP, [],
        ),
        (
            "P10b_namedtuple",
            "from typing import NamedTuple\nclass P(NamedTuple):\n    name: str\n",
            "from typing import NamedTuple\nclass P(NamedTuple):\n    name: str\n    tag: str\n",
            "m.P", False, WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"], WorkflowRoute.ROUTE_TO_TEST_GENERATION, ["m.P"],
        ),
    ],
)
def test_wp08g_protocol_field_shapes(
    tmp_path: Path,
    case_id: str,
    before: str,
    after: str,
    target_cls: str,
    exp_flag: bool,
    exp_diff_route: WorkflowRoute,
    exp_diff_targets: list[str],
    exp_boot_route: WorkflowRoute,
    exp_boot_targets: list[str],
) -> None:
    snap = _init_and_edit(tmp_path, case_id, before, after)
    planner = ExecutionPlanner()
    by_name = {s.qualified_name: s for s in snap.all_symbols}
    assert by_name[target_cls].is_declarative_stub is exp_flag

    diff_plan = planner.plan(snap, bootstrap=False)
    assert diff_plan.route == exp_diff_route
    assert [s.qualified_name for s in diff_plan.target_symbols] == exp_diff_targets
    assert diff_plan.existing_tests_to_run == ()

    boot_plan = planner.plan(snap, bootstrap=True)
    assert boot_plan.route == exp_boot_route
    assert [s.qualified_name for s in boot_plan.target_symbols] == exp_boot_targets
    assert boot_plan.existing_tests_to_run == ()


def test_wp08g_fields_only_protocol_with_real_function_still_targets_function(
    tmp_path: Path,
) -> None:
    before = (
        "from typing import Protocol\n"
        "class P(Protocol):\n"
        "    name: str\n\n"
        "def work(x: int) -> int:\n"
        "    return x + 1\n"
    )
    after = (
        "from typing import Protocol\n"
        "class P(Protocol):\n"
        "    name: str\n"
        "    tag: str\n\n"
        "def work(x: int) -> int:\n"
        "    return x + 2\n"
    )
    snap = _init_and_edit(tmp_path, "mixed_fn", before, after)
    plan = ExecutionPlanner().plan(snap, bootstrap=False)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["m.work"]
    assert plan.existing_tests_to_run == ()
