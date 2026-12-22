"""
TestDiscovery: Service for discovering pytest test suites and evaluating static symbol associations.
Stage 3 Section 4.4.4.1.
Enforces INV-01, INV-02, and conservative static evidence gating.
"""

import ast
from enum import Enum
from pathlib import Path
import posixpath
from typing import Dict, List, Optional, Sequence, Set, Tuple, TypedDict

import git
from git.exc import InvalidGitRepositoryError, NoSuchPathError
from pydantic import BaseModel, ConfigDict

from agentic_test.analysis.git_service import GitService
from agentic_test.core.models import SymbolContract, SymbolType
from agentic_test.core.paths import is_excluded_path, is_safe_repo_file, read_python_source


class AssociationClassification(str, Enum):
    """
    Deterministic static classification of target symbol association.
    Does NOT assert runtime test coverage, branch execution, or behavioral correctness.
    """
    STATICALLY_ASSOCIATED = "STATICALLY_ASSOCIATED"
    UNKNOWN = "UNKNOWN"
    UNSUPPORTED = "UNSUPPORTED"


class EvidenceKind(str, Enum):
    """Specific nature of deterministic static evidence identified in test AST."""
    # Positive Static Evidence (Candidate for STATICALLY_ASSOCIATED)
    DIRECT_CALL = "DIRECT_CALL"
    MODULE_QUALIFIED_CALL = "MODULE_QUALIFIED_CALL"
    ALIASED_CALL = "ALIASED_CALL"
    METHOD_CALL = "METHOD_CALL"
    AWAITED_CALL = "AWAITED_CALL"

    # Disqualification Evidence (Triggers UNSUPPORTED)
    EXPLICIT_MOCK_DISQUALIFIED = "EXPLICIT_MOCK_DISQUALIFIED"

    # Ambiguity / Absence Evidence (Triggers UNKNOWN)
    EXTERNAL_FIXTURE = "EXTERNAL_FIXTURE"
    DYNAMIC_DISPATCH = "DYNAMIC_DISPATCH"
    UNRESOLVED_ALIAS = "UNRESOLVED_ALIAS"
    EXTERNAL_HELPER = "EXTERNAL_HELPER"
    COMPLEX_RECEIVER = "COMPLEX_RECEIVER"
    NO_STATIC_REFERENCE = "NO_STATIC_REFERENCE"


class _MockInfo(TypedDict):
    type: str
    lineno: Optional[int]
    test_case: Optional[str]


class _FindingInfo(TypedDict):
    classification: AssociationClassification
    evidence_kind: EvidenceKind
    reason: str
    test_case: Optional[str]
    lineno: Optional[int]


class StaticAssociation(BaseModel):
    """
    Immutable audit record of a static association evaluation for a target symbol.
    Layer 3 Analysis domain value object only.
    """
    model_config = ConfigDict(frozen=True)

    target_symbol: str
    test_file_path: Path
    classification: AssociationClassification
    evidence_kind: EvidenceKind
    reason: str
    test_case_name: Optional[str] = None
    call_line_number: Optional[int] = None
    is_path_mirrored: bool = False
    is_name_correlated: bool = False


class _ImportMap:
    """Tracks local identifier bindings to canonical modules and exported symbols."""

    def __init__(self) -> None:
        # local_alias -> full_module_path (e.g., 'm' -> 'math_ops')
        self.modules: Dict[str, str] = {}
        # local_alias -> (module_path, original_symbol_name) (e.g., 'add_fn' -> ('math_ops', 'add'))
        self.symbols: Dict[str, Tuple[str, str]] = {}

    def add_module_import(self, module_path: str, alias: Optional[str] = None) -> None:
        local_name = alias if alias else module_path.split(".")[-1]
        self.modules[local_name] = module_path
        if not alias:
            self.modules[module_path] = module_path

    def add_symbol_import(self, module_path: str, symbol_name: str, alias: Optional[str] = None) -> None:
        local_name = alias if alias else symbol_name
        self.symbols[local_name] = (module_path, symbol_name)


class TestDiscovery:
    """
    Discovers pytest test suites and evaluates static associations against target symbols.
    Pure static analysis using Python ast; never imports or executes target application code.
    """

    __test__ = False

    def __init__(
        self,
        target_symbols: Optional[Sequence[SymbolContract]] = None,
        repo_root: Optional[Path] = None,
    ) -> None:
        """
        Initializes TestDiscovery with an optional target-symbol index and explicit repository root.

        :param target_symbols: Optional sequence of SymbolContract entities used by extract_tested_symbols.
        :param repo_root: Explicit repository root required for confined test-file content reads (A-19a).
        """
        self._target_symbols: Tuple[SymbolContract, ...] = tuple(target_symbols) if target_symbols else ()
        self._repo_root: Optional[Path] = repo_root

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

    def extract_tested_symbols(
        self,
        test_file: Path,
        repo_root: Optional[Path] = None,
    ) -> List[str]:
        """
        Extracts qualified names of symbols statically associated with tests in this file.
        Stage 3 Section 4.4.4.1 interface.

        Returns only SymbolContract.qualified_name values classified as STATICALLY_ASSOCIATED.
        If no target symbols have been configured on TestDiscovery, returns an empty list.
        Requires an explicit ``repo_root`` (passed here or to ``__init__``) before reading content.

        :param test_file: Discovered test file path.
        :param repo_root: Optional explicit repository root overriding the instance root.
        :return: Sorted deduplicated list of statically associated target symbol qualified names.
        """
        if not self._target_symbols:
            return []

        associations = self.analyze_associations(
            test_file,
            self._target_symbols,
            repo_root=repo_root,
        )
        statically_associated = {
            assoc.target_symbol
            for assoc in associations
            if assoc.classification == AssociationClassification.STATICALLY_ASSOCIATED
        }
        return sorted(statically_associated)

    def analyze_associations(
        self,
        test_file: Path,
        target_symbols: Sequence[SymbolContract],
        repo_root: Optional[Path] = None,
    ) -> Tuple[StaticAssociation, ...]:
        """
        Performs conservative static association analysis between target symbols and a test file.
        Emits records only when the test file contains static evidence relating to a specific symbol.

        Enforces A-19a Option A repository-root confinement before reading content. Fails closed
        with ``ValueError`` if no explicit ``repo_root`` is configured (passed here or to ``__init__``).

        :param test_file: Discovered test file to analyze.
        :param target_symbols: Target SymbolContract sequence to evaluate.
        :param repo_root: Optional explicit repository root overriding the instance root.
        :return: Deterministically sorted tuple of StaticAssociation audit records.
        """
        if not target_symbols:
            return ()

        effective_root = repo_root if repo_root is not None else self._repo_root
        if effective_root is None:
            raise ValueError(
                "TestDiscovery requires an explicit repo_root to read test files safely (A-19a)."
            )

        if not is_safe_repo_file(effective_root, test_file):
            return ()

        full_path = test_file if test_file.is_absolute() else (effective_root / test_file)
        try:
            content = read_python_source(full_path)
            tree = ast.parse(content, filename=str(test_file))
        except (SyntaxError, OSError, UnicodeDecodeError, LookupError):
            return ()

        # Build imports map
        import_map = self._build_import_map(tree)

        # Build local symbol lookup
        symbol_index = self._index_target_symbols(target_symbols)

        # Detect module-level and function-level mocks
        disqualified_mocks = self._detect_mocks(tree, import_map, symbol_index, test_file)

        # Detect direct calls and ambiguous references
        findings = self._inspect_calls_and_references(tree, import_map, symbol_index, test_file)

        # Synthesize associations according to evidence-triggered emission rule
        associations: List[StaticAssociation] = []

        for symbol in target_symbols:
            qualname = symbol.qualified_name
            simple_name = qualname.split(".")[-1]

            # Priority 1: Was symbol explicitly mocked in this file?
            if qualname in disqualified_mocks:
                mock_info = disqualified_mocks[qualname]
                associations.append(
                    StaticAssociation(
                        target_symbol=qualname,
                        test_file_path=test_file,
                        classification=AssociationClassification.UNSUPPORTED,
                        evidence_kind=EvidenceKind.EXPLICIT_MOCK_DISQUALIFIED,
                        reason=f"Explicit mock/patch detected for target symbol ({mock_info['type']})",
                        test_case_name=mock_info.get("test_case"),
                        call_line_number=mock_info.get("lineno"),
                        is_path_mirrored=self._is_path_mirrored(test_file, symbol.file_path),
                        is_name_correlated=self._is_name_correlated(mock_info.get("test_case"), simple_name),
                    )
                )
                continue

            # Priority 2: Direct call evidence found
            if qualname in findings:
                symbol_findings = findings[qualname]
                for finding in symbol_findings:
                    associations.append(
                        StaticAssociation(
                            target_symbol=qualname,
                            test_file_path=test_file,
                            classification=finding["classification"],
                            evidence_kind=finding["evidence_kind"],
                            reason=finding["reason"],
                            test_case_name=finding.get("test_case"),
                            call_line_number=finding.get("lineno"),
                            is_path_mirrored=self._is_path_mirrored(test_file, symbol.file_path),
                            is_name_correlated=self._is_name_correlated(finding.get("test_case"), simple_name),
                        )
                    )
                continue

            # Priority 3: No evidence in this test file -> emit zero records for this symbol

        # Deterministic sort
        return tuple(
            sorted(
                associations,
                key=lambda a: (a.target_symbol, a.call_line_number or 0, a.test_case_name or ""),
            )
        )

    def _build_import_map(self, tree: ast.AST) -> _ImportMap:
        """Extracts import mappings from AST."""
        imp_map = _ImportMap()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imp_map.add_module_import(alias.name, alias.asname)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    for alias in node.names:
                        imp_map.add_symbol_import(node.module, alias.name, alias.asname)
        return imp_map

    def _index_target_symbols(self, target_symbols: Sequence[SymbolContract]) -> Dict[str, SymbolContract]:
        """Indexes target symbols by their qualified names."""
        return {s.qualified_name: s for s in target_symbols}

    def _detect_mocks(
        self,
        tree: ast.AST,
        import_map: _ImportMap,
        symbol_index: Dict[str, SymbolContract],
        test_file: Path,
    ) -> Dict[str, _MockInfo]:
        """
        Detects explicit, recognized mock/patch forms targeting any indexed symbol.
        Returns mapping from target qualified_name to mock metadata.
        """
        disqualified: Dict[str, _MockInfo] = {}

        for node in ast.walk(tree):
            test_case_name: Optional[str] = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                test_case_name = node.name
                # Check decorators
                for dec in node.decorator_list:
                    matched_qualname = self._match_patch_decorator(dec, symbol_index, import_map)
                    if matched_qualname:
                        disqualified[matched_qualname] = {
                            "type": "decorator",
                            "lineno": getattr(dec, "lineno", node.lineno),
                            "test_case": test_case_name,
                        }

            # Check with-block patches
            if isinstance(node, ast.With):
                for item in node.items:
                    matched_qualname = self._match_patch_expr(item.context_expr, symbol_index, import_map)
                    if matched_qualname:
                        disqualified[matched_qualname] = {
                            "type": "with_block",
                            "lineno": getattr(node, "lineno", None),
                            "test_case": test_case_name,
                        }

            # Check monkeypatch.setattr and mocker.patch calls
            if isinstance(node, ast.Call):
                matched_qualname = self._match_patch_call(node, symbol_index, import_map)
                if matched_qualname:
                    disqualified[matched_qualname] = {
                        "type": "patch_call",
                        "lineno": getattr(node, "lineno", None),
                        "test_case": test_case_name,
                    }

        return disqualified

    def _match_patch_decorator(
        self,
        dec: ast.AST,
        symbol_index: Dict[str, SymbolContract],
        import_map: _ImportMap,
    ) -> Optional[str]:
        """Matches @patch(...) or @patch.object(...) decorator."""
        if not isinstance(dec, ast.Call):
            return None
        return self._match_patch_expr(dec, symbol_index, import_map)

    def _match_patch_expr(
        self,
        call: ast.AST,
        symbol_index: Dict[str, SymbolContract],
        import_map: _ImportMap,
    ) -> Optional[str]:
        """Matches patch(...) or patch.object(...) expressions."""
        if not isinstance(call, ast.Call):
            return None

        func_name = self._get_call_func_name(call.func)
        # If func_name is an imported alias (e.g. from unittest.mock import patch as my_patch)
        if func_name in import_map.symbols:
            mod_path, orig = import_map.symbols[func_name]
            if orig in ("patch", "mock.patch", "patch.object") or "mock" in mod_path:
                func_name = orig
        elif "." in func_name:
            base, sub = func_name.split(".", 1)
            if base in import_map.symbols:
                mod_path, orig = import_map.symbols[base]
                if orig in ("patch", "mock.patch") or "mock" in mod_path:
                    func_name = f"{orig}.{sub}"

        # Check standard string patch: patch("pkg.mod.symbol")
        if func_name in ("patch", "mock.patch", "unittest.mock.patch", "mocker.patch"):
            if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                target_str = call.args[0].value
                for qualname in symbol_index:
                    if target_str == qualname:
                        return qualname
                    if "." in target_str and qualname.endswith("." + target_str):
                        return qualname

        # Check patch.object: patch.object(TargetClass, "method")
        if func_name in ("patch.object", "mock.patch.object", "unittest.mock.patch.object", "mocker.patch.object"):
            if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):
                target_cls = ast.unparse(call.args[0]) if hasattr(ast, "unparse") else ""
                # If target_cls is an aliased import, resolve to canonical class name
                if target_cls in import_map.symbols:
                    target_cls = import_map.symbols[target_cls][1]
                target_method = call.args[1].value
                for qualname, sym in symbol_index.items():
                    if sym.symbol_type == SymbolType.METHOD and qualname.endswith(f"{target_cls}.{target_method}"):
                        return qualname

        return None

    def _match_patch_call(
        self,
        call: ast.Call,
        symbol_index: Dict[str, SymbolContract],
        import_map: _ImportMap,
    ) -> Optional[str]:
        """Matches monkeypatch.setattr or mocker.patch calls."""
        func_name = self._get_call_func_name(call.func)

        # monkeypatch.setattr
        if func_name == "monkeypatch.setattr":
            if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                target_str = call.args[0].value
                for qualname in symbol_index:
                    if target_str == qualname:
                        return qualname
                    if "." in target_str and qualname.endswith("." + target_str):
                        return qualname
            elif len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):
                target_attr = call.args[1].value
                target_obj_name = self._get_call_func_name(call.args[0])
                if target_obj_name in import_map.symbols:
                    target_obj_name = import_map.symbols[target_obj_name][1]
                elif target_obj_name in import_map.modules:
                    target_obj_name = import_map.modules[target_obj_name]
                for qualname in symbol_index:
                    sym_mod = qualname.rsplit(".", 1)[0] if "." in qualname else ""
                    sym_name = qualname.split(".")[-1]
                    if sym_name == target_attr and target_obj_name:
                        if self._modules_match(sym_mod, target_obj_name):
                            return qualname

        # mocker.patch / mocker.patch.object
        if func_name in ("mocker.patch", "mocker.patch.object"):
            return self._match_patch_expr(call, symbol_index, import_map)

        return None

    def _inspect_calls_and_references(
        self,
        tree: ast.AST,
        import_map: _ImportMap,
        symbol_index: Dict[str, SymbolContract],
        test_file: Path,
    ) -> Dict[str, List[_FindingInfo]]:
        """
        Inspects test functions/methods for direct calls and ambiguous references.
        """
        findings: Dict[str, List[_FindingInfo]] = {}

        # Collect local helper functions and the symbols they reference
        local_helpers = self._find_helper_references(tree, import_map, symbol_index)

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            test_case_name = node.name
            if not test_case_name.startswith("test"):
                continue

            # Check for ambiguous fixture parameter matching target symbol name
            for arg in node.args.args:
                for qualname, sym in symbol_index.items():
                    simple_name = qualname.split(".")[-1]
                    if arg.arg == f"{simple_name}_fixture" or arg.arg == simple_name:
                        # Check if test body actually calls the symbol directly
                        if not self._body_calls_symbol(node, qualname, import_map):
                            findings.setdefault(qualname, []).append({
                                "classification": AssociationClassification.UNKNOWN,
                                "evidence_kind": EvidenceKind.EXTERNAL_FIXTURE,
                                "reason": f"Target symbol referenced via test parameter ({arg.arg}); external fixture unverified",
                                "test_case": test_case_name,
                                "lineno": node.lineno,
                            })

            # Track locally instantiated class objects within this test function
            local_instances = self._find_local_instances(node, import_map, symbol_index)

            # Traverse calls inside test body
            for item in ast.walk(node):
                if not isinstance(item, ast.Call):
                    continue

                call_lineno = getattr(item, "lineno", node.lineno)

                # 1. Direct imported function call: func(...)
                if isinstance(item.func, ast.Name):
                    call_name = item.func.id

                    # Check external helper call
                    if call_name in local_helpers:
                        for qualname in local_helpers[call_name]:
                            findings.setdefault(qualname, []).append({
                                "classification": AssociationClassification.UNKNOWN,
                                "evidence_kind": EvidenceKind.EXTERNAL_HELPER,
                                "reason": f"Target symbol referenced through local helper function '{call_name}()'",
                                "test_case": test_case_name,
                                "lineno": call_lineno,
                            })

                    # Check dynamic dispatch or dynamic alias
                    if call_name == "getattr" and len(item.args) >= 2:
                        second_arg = item.args[1]
                        if isinstance(second_arg, ast.Constant) and isinstance(second_arg.value, str):
                            for qualname in symbol_index:
                                if qualname.split(".")[-1] == second_arg.value:
                                    findings.setdefault(qualname, []).append({
                                        "classification": AssociationClassification.UNKNOWN,
                                        "evidence_kind": EvidenceKind.DYNAMIC_DISPATCH,
                                        "reason": f"Dynamic dispatch via getattr() on '{second_arg.value}'",
                                        "test_case": test_case_name,
                                        "lineno": call_lineno,
                                    })

                    # Match through imports
                    if call_name in import_map.symbols:
                        mod_path, orig_name = import_map.symbols[call_name]
                        for qualname, sym in symbol_index.items():
                            sym_mod = qualname.rsplit(".", 1)[0] if "." in qualname else ""
                            sym_name = qualname.split(".")[-1]
                            if sym_name == orig_name and self._modules_match(sym_mod, mod_path):
                                evidence = EvidenceKind.ALIASED_CALL if call_name != orig_name else EvidenceKind.DIRECT_CALL
                                is_awaited = self._is_awaited_call(item, node)
                                if is_awaited:
                                    evidence = EvidenceKind.AWAITED_CALL

                                findings.setdefault(qualname, []).append({
                                    "classification": AssociationClassification.STATICALLY_ASSOCIATED,
                                    "evidence_kind": evidence,
                                    "reason": f"Direct static call to imported symbol '{orig_name}'",
                                    "test_case": test_case_name,
                                    "lineno": call_lineno,
                                })
                    else:
                        # Check unresolved local assignment / alias
                        for qualname, sym in symbol_index.items():
                            if sym.qualified_name.split(".")[-1] == call_name:
                                if self._is_locally_assigned(node, call_name):
                                    findings.setdefault(qualname, []).append({
                                        "classification": AssociationClassification.UNKNOWN,
                                        "evidence_kind": EvidenceKind.UNRESOLVED_ALIAS,
                                        "reason": f"Call to locally assigned, unresolvable callable alias '{call_name}'",
                                        "test_case": test_case_name,
                                        "lineno": call_lineno,
                                    })

                # 2. Module-qualified or receiver method call: mod.func(...) or obj.method(...)
                elif isinstance(item.func, ast.Attribute):
                    attr_name = item.func.attr
                    receiver_expr = self._get_attribute_chain(item.func.value)

                    if receiver_expr:
                        # Check module qualified: mod.func(...) or pkg.mod.func(...)
                        mod_path = None
                        if receiver_expr in import_map.modules:
                            mod_path = import_map.modules[receiver_expr]
                        elif "." in receiver_expr:
                            base, sub = receiver_expr.split(".", 1)
                            if base in import_map.modules:
                                mod_path = f"{import_map.modules[base]}.{sub}"

                        if mod_path:
                            for qualname, sym in symbol_index.items():
                                sym_mod = qualname.rsplit(".", 1)[0] if "." in qualname else ""
                                sym_name = qualname.split(".")[-1]
                                if sym_name == attr_name and self._modules_match(sym_mod, mod_path):
                                    is_awaited = self._is_awaited_call(item, node)
                                    evidence = EvidenceKind.AWAITED_CALL if is_awaited else EvidenceKind.MODULE_QUALIFIED_CALL
                                    findings.setdefault(qualname, []).append({
                                        "classification": AssociationClassification.STATICALLY_ASSOCIATED,
                                        "evidence_kind": evidence,
                                        "reason": f"Direct module-qualified call '{receiver_expr}.{attr_name}'",
                                        "test_case": test_case_name,
                                        "lineno": call_lineno,
                                    })

                        # Check locally instantiated receiver: obj.method(...)
                        elif receiver_expr in local_instances:
                            target_cls_qualname = local_instances[receiver_expr]
                            target_method_qualname = f"{target_cls_qualname}.{attr_name}"
                            if target_method_qualname in symbol_index:
                                is_awaited = self._is_awaited_call(item, node)
                                evidence = EvidenceKind.AWAITED_CALL if is_awaited else EvidenceKind.METHOD_CALL
                                findings.setdefault(target_method_qualname, []).append({
                                    "classification": AssociationClassification.STATICALLY_ASSOCIATED,
                                    "evidence_kind": evidence,
                                    "reason": f"Direct method call on locally instantiated receiver '{receiver_expr}.{attr_name}'",
                                    "test_case": test_case_name,
                                    "lineno": call_lineno,
                                })

                    # Complex receiver (e.g. get_factory().create().method())
                    elif isinstance(item.func.value, ast.Call):
                        for qualname, sym in symbol_index.items():
                            if sym.symbol_type == SymbolType.METHOD and qualname.split(".")[-1] == attr_name:
                                findings.setdefault(qualname, []).append({
                                    "classification": AssociationClassification.UNKNOWN,
                                    "evidence_kind": EvidenceKind.COMPLEX_RECEIVER,
                                    "reason": f"Method call '{attr_name}' on chained/complex receiver expression",
                                    "test_case": test_case_name,
                                    "lineno": call_lineno,
                                })

        return findings

    def _find_local_instances(
        self,
        func_node: ast.AST,
        import_map: _ImportMap,
        symbol_index: Dict[str, SymbolContract],
    ) -> Dict[str, str]:
        """Tracks local variable assignments to simple class instantiations (e.g., c = Calculator())."""
        instances: Dict[str, str] = {}
        for stmt in ast.walk(func_node):
            if isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
                    cls_alias = stmt.value.func.id
                    target_cls_qualname: Optional[str] = None
                    if cls_alias in import_map.symbols:
                        mod_path, orig_name = import_map.symbols[cls_alias]
                        for qualname, sym in symbol_index.items():
                            if sym.symbol_type == SymbolType.CLASS and qualname.split(".")[-1] == orig_name:
                                target_cls_qualname = qualname
                                break
                            elif sym.symbol_type == SymbolType.METHOD and "." in qualname:
                                parent_cls = qualname.rsplit(".", 1)[0]
                                if parent_cls.split(".")[-1] == orig_name:
                                    target_cls_qualname = parent_cls
                                    break
                    if target_cls_qualname:
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                instances[target.id] = target_cls_qualname
        return instances

    def _is_awaited_call(self, call_node: ast.Call, func_node: ast.AST) -> bool:
        """Determines if a call node is directly wrapped in an await expression."""
        for node in ast.walk(func_node):
            if isinstance(node, ast.Await) and node.value is call_node:
                return True
        return False

    def _body_calls_symbol(self, func_node: ast.AST, qualname: str, import_map: _ImportMap) -> bool:
        """Helper checking if any direct call in the function matches the target symbol."""
        simple_name = qualname.split(".")[-1]
        for node in ast.walk(func_node):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in import_map.symbols:
                    if import_map.symbols[node.func.id][1] == simple_name:
                        return True
        return False

    def _get_call_func_name(self, func_node: ast.AST) -> str:
        """Extracts dotted name from call func node."""
        if isinstance(func_node, ast.Name):
            return func_node.id
        if isinstance(func_node, ast.Attribute):
            val_name = self._get_call_func_name(func_node.value)
            return f"{val_name}.{func_node.attr}" if val_name else func_node.attr
        return ""

    @staticmethod
    def _is_path_mirrored(test_file: Path, source_file: Path) -> bool:
        """Diagnostic only: returns True if test filename mirrors source filename."""
        test_stem = test_file.stem
        src_stem = source_file.stem
        return test_stem == f"test_{src_stem}" or test_stem == f"{src_stem}_test"

    @staticmethod
    def _is_name_correlated(test_case_name: Optional[str], simple_name: str) -> bool:
        """Diagnostic only: returns True if test case name contains the target symbol name."""
        if not test_case_name:
            return False
        return simple_name.lower() in test_case_name.lower()

    @staticmethod
    def _modules_match(sym_mod: str, mod_path: str) -> bool:
        """
        Checks if sym_mod strictly matches mod_path on dotted module boundaries.
        Allows mod_path to match an exact module or a valid suffix of sym_mod (e.g. 'pkg.mod' matching 'src.pkg.mod'),
        while preventing deeper imported modules from falsely matching shallower symbols.
        """
        if not sym_mod or not mod_path:
            return sym_mod == mod_path
        if sym_mod == mod_path:
            return True
        return sym_mod.endswith("." + mod_path)

    @staticmethod
    def _get_attribute_chain(node: ast.AST) -> Optional[str]:
        """Reconstructs dotted identifier chain from ast.Name / ast.Attribute nodes."""
        parts: List[str] = []
        curr: ast.AST = node
        while isinstance(curr, ast.Attribute):
            parts.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            parts.append(curr.id)
            parts.reverse()
            return ".".join(parts)
        return None

    def _find_helper_references(
        self,
        tree: ast.AST,
        import_map: _ImportMap,
        symbol_index: Dict[str, SymbolContract],
    ) -> Dict[str, Set[str]]:
        """Maps local non-test functions to any target symbols they reference."""
        helpers: Dict[str, Set[str]] = {}
        for top_node in getattr(tree, "body", []):
            if isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not top_node.name.startswith("test_"):
                    refs = self._find_called_symbols_in_node(top_node, import_map, symbol_index)
                    if refs:
                        helpers[top_node.name] = refs
        return helpers

    def _find_called_symbols_in_node(
        self,
        func_node: ast.AST,
        import_map: _ImportMap,
        symbol_index: Dict[str, SymbolContract],
    ) -> Set[str]:
        """Collects target symbol qualified names referenced within an AST node."""
        refs: Set[str] = set()
        for item in ast.walk(func_node):
            if isinstance(item, ast.Call):
                if isinstance(item.func, ast.Name):
                    call_id = item.func.id
                    if call_id in import_map.symbols:
                        orig_name = import_map.symbols[call_id][1]
                        for qualname in symbol_index:
                            if qualname.split(".")[-1] == orig_name:
                                refs.add(qualname)
                elif isinstance(item.func, ast.Attribute):
                    attr = item.func.attr
                    for qualname in symbol_index:
                        if qualname.split(".")[-1] == attr:
                            refs.add(qualname)
        return refs

    def _is_locally_assigned(self, func_node: ast.AST, var_name: str) -> bool:
        """Checks if var_name was locally assigned within func_node."""
        for stmt in ast.walk(func_node):
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == var_name:
                        return True
        return False
