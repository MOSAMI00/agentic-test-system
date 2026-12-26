"""
Planning WP-08h integration tests: class-syntax TypedDict classes whose bodies
contain only pass, docstrings, Ellipsis, or annotation-only members
(ast.AnnAssign with value is None) are treated as declarative stubs.

Drives real AnalysisService.analyze() -> ExecutionPlanner.plan() over temporary
Git repositories under pytest tmp_path (Diff and Bootstrap modes; no Docker,
LLM, or network).
"""

from pathlib import Path
import subprocess
from typing import List, Optional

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
    (
        "case_id",
        "before",
        "after",
        "target_cls",
        "exp_flag",
        "exp_diff_route",
        "exp_diff_targets",
        "exp_boot_route",
        "exp_boot_targets",
    ),
    [
        (
            "T1_fields_only",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\n",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\n    b: str\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            "T2_total_false",
            "from typing import TypedDict\nclass P(TypedDict, total=False):\n    a: int\n",
            "from typing import TypedDict\nclass P(TypedDict, total=False):\n    a: int\n    b: str\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            "T3_notrequired_required_readonly",
            "from typing_extensions import NotRequired, Required, ReadOnly, TypedDict\n"
            "class P(TypedDict):\n    a: Required[int]\n    b: NotRequired[str]\n    c: ReadOnly[int]\n",
            "from typing_extensions import NotRequired, Required, ReadOnly, TypedDict\n"
            "class P(TypedDict):\n    a: Required[int]\n    b: NotRequired[str]\n    c: ReadOnly[int]\n    d: str\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            "T4_doc_or_pass",
            'from typing import TypedDict\nclass P(TypedDict):\n    """doc"""\n',
            'from typing import TypedDict\nclass P(TypedDict):\n    """doc2"""\n    pass\n',
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            # Single-level syntactic check: Sub stays targeted; Base leaves Bootstrap targets.
            "T5_inherits_local_typeddict",
            "from typing import TypedDict\nclass Base(TypedDict):\n    x: int\nclass Sub(Base):\n    y: str\n",
            "from typing import TypedDict\nclass Base(TypedDict):\n    x: int\nclass Sub(Base):\n    y: str\n    z: float\n",
            "m.Sub",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.Sub"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.Sub"],
        ),
        (
            "T6_generic_typeddict",
            "from typing import Generic, TypedDict, TypeVar\nT = TypeVar('T')\nclass P(TypedDict, Generic[T]):\n    item: T\n",
            "from typing import Generic, TypedDict, TypeVar\nT = TypeVar('T')\nclass P(TypedDict, Generic[T]):\n    item: T\n    count: int\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            # Functional syntax is not extracted as a ClassDef symbol.
            "T7_functional_syntax",
            "from typing import TypedDict\nP = TypedDict('P', {'a': int})\n",
            "from typing import TypedDict\nP = TypedDict('P', {'a': int, 'b': str})\n",
            "m.P",
            None,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            "T8a_typeddict_with_method",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\n    def f(self) -> int:\n        return 1\n",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\n    def f(self) -> int:\n        return 2\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P.f"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P.f"],
        ),
        (
            "T8b_typeddict_with_assign_value",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int = 0\n",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int = 1\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            # Documented limit: aliased import `TypedDict as TD` stays non-stub.
            "T9_aliased_import",
            "from typing import TypedDict as TD\nclass P(TD):\n    a: int\n",
            "from typing import TypedDict as TD\nclass P(TD):\n    a: int\n    b: str\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            # Known syntactic trade-off: local class named TypedDict matches base name.
            "T10_local_class_named_typeddict",
            "class TypedDict:\n    pass\nclass P(TypedDict):\n    a: int\n",
            "class TypedDict:\n    pass\nclass P(TypedDict):\n    a: int\n    b: str\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_NO_OP,
            [],
            WorkflowRoute.ROUTE_NO_OP,
            [],
        ),
        (
            "T11a_namedtuple",
            "from typing import NamedTuple\nclass P(NamedTuple):\n    a: int\n",
            "from typing import NamedTuple\nclass P(NamedTuple):\n    a: int\n    b: str\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            "T11b_enum",
            "from enum import Enum\nclass P(Enum):\n    A = 1\n",
            "from enum import Enum\nclass P(Enum):\n    A = 1\n    B = 2\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            "T11c_dataclass",
            "from dataclasses import dataclass\n@dataclass\nclass P:\n    a: int\n",
            "from dataclasses import dataclass\n@dataclass\nclass P:\n    a: int\n    b: str\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            "T11d_pydantic",
            "class BaseModel:\n    pass\nclass P(BaseModel):\n    a: int\n",
            "class BaseModel:\n    pass\nclass P(BaseModel):\n    a: int\n    b: str\n",
            "m.P",
            False,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.P"],
        ),
        (
            "T12_typeddict_plus_real_fn",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\ndef work() -> int:\n    return 1\n",
            "from typing import TypedDict\nclass P(TypedDict):\n    a: int\n    b: str\ndef work() -> int:\n    return 2\n",
            "m.P",
            True,
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.work"],
            WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            ["m.work"],
        ),
    ],
)
def test_wp08h_typeddict_cases(
    tmp_path: Path,
    case_id: str,
    before: str,
    after: str,
    target_cls: str,
    exp_flag: Optional[bool],
    exp_diff_route: WorkflowRoute,
    exp_diff_targets: List[str],
    exp_boot_route: WorkflowRoute,
    exp_boot_targets: List[str],
) -> None:
    snap = _init_and_edit(tmp_path, case_id, before, after)
    planner = ExecutionPlanner()
    by_name = {s.qualified_name: s for s in snap.all_symbols}

    if exp_flag is None:
        assert target_cls not in by_name
    else:
        assert by_name[target_cls].is_declarative_stub is exp_flag

    diff_plan = planner.plan(snap, bootstrap=False)
    assert diff_plan.route == exp_diff_route
    assert [s.qualified_name for s in diff_plan.target_symbols] == exp_diff_targets
    assert diff_plan.existing_tests_to_run == ()

    boot_plan = planner.plan(snap, bootstrap=True)
    assert boot_plan.route == exp_boot_route
    assert [s.qualified_name for s in boot_plan.target_symbols] == exp_boot_targets
    assert boot_plan.existing_tests_to_run == ()
