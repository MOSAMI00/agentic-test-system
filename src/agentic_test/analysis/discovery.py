"""
TestDiscovery: Static pytest test-suite discovery and test-convention scanner (WP-10: A-11b).

Strictly static AST analysis (INV-01 / SEC-01 / NFR-01):
- Zero execution or import of target or test code (even conftest.py).
- Enforces A-19a Option A confinement (is_safe_repo_file with explicit repo root,
  no symlinks in any component below root, fail closed without an explicit root).
- Legacy static association engine (retired under WP-10 / HD-12 after WP-09 removed
  ExecutionPlanner's coupling).
"""

import ast
from pathlib import Path
import posixpath
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

import git
from git.exc import InvalidGitRepositoryError, NoSuchPathError

from agentic_test.analysis.git_service import GitService
from agentic_test.core.models import FixtureSummary, TestConventions, TestFileImports
from agentic_test.core.paths import is_excluded_path, is_safe_repo_file, read_python_source

MockingStyle = Literal["unittest.mock", "pytest-mock", "monkeypatch", "mixed"]


def _is_pytest_fixture_decorator(dec: ast.expr) -> Optional[str]:
    """
    If `dec` represents `@pytest.fixture` or `@fixture` (optionally called with kwargs),
    returns its scope string (default 'function'); otherwise returns None.
    """
    target: ast.expr = dec.func if isinstance(dec, ast.Call) else dec
    is_fixture = (
        (isinstance(target, ast.Name) and target.id == "fixture")
        or (isinstance(target, ast.Attribute) and target.attr == "fixture")
    )
    if not is_fixture:
        return None
    scope = "function"
    if isinstance(dec, ast.Call):
        for kw in dec.keywords:
            if (
                kw.arg == "scope"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                scope = kw.value.value
                break
    return scope


def _first_docstring_line(node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> Optional[str]:
    doc = ast.get_docstring(node)
    if not doc:
        return None
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _normalize_rel_path(path: Path, repo_root: Path) -> Path:
    if path.is_absolute():
        try:
            return Path(posixpath.normpath(path.resolve().relative_to(repo_root.resolve()).as_posix()))
        except ValueError:
            return Path(posixpath.normpath(path.as_posix()))
    return Path(posixpath.normpath(path.as_posix()))


class TestDiscovery:
    """
    Discovers pytest test suites and statically scans conftest.py fixtures and
    repository mocking conventions using Python's stdlib ``ast`` module.
    """

    __test__ = False

    def __init__(self, repo_root: Optional[Path] = None) -> None:
        """
        Initializes TestDiscovery with an optional default explicit repository root.

        :param repo_root: Explicit repository root required for confined file reads (A-19a).
        """
        self._repo_root: Optional[Path] = repo_root

    def _resolve_explicit_repo_root(self, repo_root: Optional[Path]) -> Path:
        effective = repo_root if repo_root is not None else self._repo_root
        if effective is None:
            raise ValueError(
                "TestDiscovery requires an explicit repo_root for repository-confined reads (A-19a)."
            )
        return effective

    def discover_test_suites(self, repo_path: Path) -> List[Path]:
        """
        Discovers existing test files matching test_*.py or *_test.py and returns
        canonical repository-relative POSIX-normalized ``Path`` objects (A-11a).

        - For Git repositories, delegates to ``GitService.list_existing_test_files``
          (preserving A-19b semantics; Git failures are NOT swallowed as non-Git).
        - For plain non-Git directories, falls back to disk traversal with A-02c
          exclusions and A-19a ``is_safe_repo_file`` confinement.
        """
        if not repo_path.exists() or not repo_path.is_dir():
            return []

        is_git_repo = False
        try:
            git.Repo(str(repo_path), search_parent_directories=False)
            is_git_repo = True
        except (InvalidGitRepositoryError, NoSuchPathError):
            is_git_repo = False

        if is_git_repo:
            return GitService(repo_path).list_existing_test_files()

        test_files: Set[Path] = set()
        for file_path in repo_path.rglob("*.py"):
            try:
                rel_path = file_path.relative_to(repo_path)
            except ValueError:
                continue
            if is_excluded_path(rel_path, repo_root=repo_path):
                continue
            name = rel_path.name
            if not (name.startswith("test_") or name.endswith("_test.py")):
                continue
            if not is_safe_repo_file(repo_path, rel_path):
                continue
            test_files.add(Path(posixpath.normpath(rel_path.as_posix())))

        return sorted(test_files, key=lambda p: p.as_posix())

    def scan_test_conventions(
        self,
        repo_path: Optional[Path] = None,
        test_files: Sequence[Path] = (),
        conftest_files: Sequence[Path] = (),
        pre_parsed_asts: Optional[Mapping[str, ast.Module]] = None,
    ) -> TestConventions:
        """
        Statically scans repository ``conftest.py`` fixtures and mocking conventions (A-11b).

        - Reuses ``pre_parsed_asts`` (keyed by normalized repo-relative POSIX path) where available.
        - Any disk read enforces A-19a Option A confinement via ``is_safe_repo_file`` with an
          explicit repository root; fails closed with ``ValueError`` if no root is provided.
        - Never imports or executes target or test code (INV-01 / SEC-01).
        """
        effective_root = self._resolve_explicit_repo_root(repo_path)
        ast_cache: Mapping[str, ast.Module] = pre_parsed_asts or {}

        def _load_ast(file_path: Path) -> Optional[ast.Module]:
            rel_path = _normalize_rel_path(file_path, effective_root)
            rel_key = rel_path.as_posix()
            if rel_key in ast_cache:
                return ast_cache[rel_key]
            candidate = file_path if file_path.is_absolute() else (effective_root / rel_path)
            if not is_safe_repo_file(effective_root, candidate):
                return None
            try:
                content = read_python_source(candidate)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError):
                return None
            try:
                return ast.parse(content, filename=rel_key)
            except SyntaxError:
                return None

        fixtures: List[FixtureSummary] = []
        detected_styles: Set[str] = set()

        # 1. Extract @pytest.fixture summaries from conftest.py files
        for cf in sorted(conftest_files, key=lambda p: p.as_posix()):
            tree = _load_ast(cf)
            if tree is None:
                continue
            rel_cf = _normalize_rel_path(cf, effective_root)
            self._detect_mocking_style(tree, detected_styles)
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                scope: Optional[str] = None
                for dec in node.decorator_list:
                    found_scope = _is_pytest_fixture_decorator(dec)
                    if found_scope is not None:
                        scope = found_scope
                        break
                if scope is None:
                    continue
                params = tuple(
                    arg.arg
                    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                )
                ret_ann: Optional[str] = None
                if node.returns is not None:
                    try:
                        ret_ann = ast.unparse(node.returns)
                    except Exception:
                        ret_ann = None
                fixtures.append(
                    FixtureSummary(
                        name=node.name,
                        scope=scope,
                        params=params,
                        return_annotation=ret_ann,
                        docstring_summary=_first_docstring_line(node),
                        source_file=rel_cf,
                    )
                )

        # 2. Detect mocking conventions across existing test files
        for tf in sorted(test_files, key=lambda p: p.as_posix()):
            tree = _load_ast(tf)
            if tree is None:
                continue
            self._detect_mocking_style(tree, detected_styles)

        mocking_style: MockingStyle
        if len(detected_styles) > 1:
            mocking_style = "mixed"
        elif "pytest-mock" in detected_styles:
            mocking_style = "pytest-mock"
        elif "monkeypatch" in detected_styles:
            mocking_style = "monkeypatch"
        else:
            mocking_style = "unittest.mock"

        fixtures.sort(key=lambda f: (f.source_file.as_posix(), f.name))
        return TestConventions(
            mocking_style=mocking_style,
            available_fixtures=tuple(fixtures),
        )

    @staticmethod
    def _detect_mocking_style(tree: ast.Module, detected: Set[str]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "unittest.mock" or alias.name.startswith("unittest.mock."):
                        detected.add("unittest.mock")
                    elif alias.name == "pytest_mock":
                        detected.add("pytest-mock")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "unittest.mock" or node.module.startswith("unittest.mock."):
                    detected.add("unittest.mock")
                elif node.module == "unittest" and any(a.name == "mock" for a in node.names):
                    detected.add("unittest.mock")
                elif node.module == "pytest_mock":
                    detected.add("pytest-mock")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = {
                    a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                }
                if "mocker" in arg_names:
                    detected.add("pytest-mock")
                if "monkeypatch" in arg_names:
                    detected.add("monkeypatch")

    def extract_test_imports(
        self,
        repo_path: Optional[Path] = None,
        test_files: Sequence[Path] = (),
        pre_parsed_asts: Optional[Mapping[str, ast.Module]] = None,
    ) -> Tuple[TestFileImports, ...]:
        """
        Statically extracts module and symbol import targets from existing test files (WP-11.9b).

        - Reuses ``pre_parsed_asts`` (keyed by normalized repo-relative POSIX path) where available
          to guarantee zero extra disk reads for cached inputs.
        - Any uncached disk read enforces A-19a Option A confinement via ``is_safe_repo_file``
          with an explicit repository root.
        - Extracts top-level and function-local ``Import`` / ``ImportFrom`` statements plus
          dotted attribute accesses on imported module aliases (e.g. ``mod.attr``).
        - Purely static metadata; never treats imports as coverage or executes code.
        """
        effective_root = self._resolve_explicit_repo_root(repo_path)
        ast_cache: Mapping[str, ast.Module] = pre_parsed_asts or {}

        def _load_ast(file_path: Path) -> Optional[ast.Module]:
            rel_path = _normalize_rel_path(file_path, effective_root)
            rel_key = rel_path.as_posix()
            if rel_key in ast_cache:
                return ast_cache[rel_key]
            candidate = file_path if file_path.is_absolute() else (effective_root / rel_path)
            if not is_safe_repo_file(effective_root, candidate):
                return None
            try:
                content = read_python_source(candidate)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError):
                return None
            try:
                return ast.parse(content, filename=rel_key)
            except SyntaxError:
                return None

        results: List[TestFileImports] = []
        for tf in sorted(test_files, key=lambda p: p.as_posix()):
            tree = _load_ast(tf)
            if tree is None:
                continue
            rel_tf = _normalize_rel_path(tf, effective_root)
            targets: Set[str] = set()
            module_aliases: Dict[str, str] = {}

            # 1. Collect top-level and function-local Import / ImportFrom nodes
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name:
                            targets.add(alias.name)
                            bound = alias.asname or alias.name.split(".")[0]
                            if alias.asname:
                                module_aliases[alias.asname] = alias.name
                            else:
                                module_aliases[alias.name.split(".")[0]] = alias.name.split(".")[0]
                                module_aliases[alias.name] = alias.name
                            _ = bound
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        targets.add(node.module)
                        for alias in node.names:
                            if alias.name != "*":
                                targets.add(f"{node.module}.{alias.name}")
                                if alias.asname:
                                    module_aliases[alias.asname] = f"{node.module}.{alias.name}"
                    else:
                        for alias in node.names:
                            if alias.name != "*":
                                targets.add(alias.name)

            # 2. Extract dotted attribute accesses rooted at imported module aliases (mod.attr)
            if module_aliases:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute):
                        parts: List[str] = []
                        cur: ast.AST = node
                        while isinstance(cur, ast.Attribute):
                            parts.append(cur.attr)
                            cur = cur.value
                        if isinstance(cur, ast.Name) and cur.id in module_aliases:
                            parts.reverse()
                            base = module_aliases[cur.id]
                            if parts:
                                targets.add(f"{base}.{'.'.join(parts)}")

            results.append(
                TestFileImports(
                    test_file=rel_tf,
                    imported_targets=tuple(sorted(targets)),
                )
            )

        return tuple(results)
