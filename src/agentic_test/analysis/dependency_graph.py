"""
Static internal dependency graph and bounded upstream impact propagation (WP-08: A-12a, A-12b).

Strictly static AST analysis (SEC-01 / NFR-01):
- Zero importlib, zero dynamic importing, zero target code execution.
- Uses WP-04 layout-aware module naming (_derive_module_name).
- Uses cycle-safe visited sets on all graph traversals.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from agentic_test.analysis.ast_analyzer import (
    _derive_module_name,
    _is_type_checking_guard,
    _iter_scoped_statements,
    normalize_repo_rel_posix,
)
from agentic_test.core.models import SymbolContract

DEFAULT_MAX_PRIVATE_HOPS = 2
DEFAULT_MAX_UPSTREAM_DEPENDENTS = 15


def _iter_import_statements(stmts: Sequence[ast.stmt]) -> List[Union[ast.Import, ast.ImportFrom]]:
    """Collects top-level and conditionally-guarded Import/ImportFrom nodes without entering functions."""
    found: List[Union[ast.Import, ast.ImportFrom]] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            found.append(stmt)
        elif isinstance(stmt, ast.If):
            if not _is_type_checking_guard(stmt.test):
                found.extend(_iter_import_statements(stmt.body))
            found.extend(_iter_import_statements(stmt.orelse))
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            found.extend(_iter_import_statements(stmt.body))
            for handler in stmt.handlers:
                found.extend(_iter_import_statements(handler.body))
            found.extend(_iter_import_statements(stmt.orelse))
            found.extend(_iter_import_statements(stmt.finalbody))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            found.extend(_iter_import_statements(stmt.body))
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                found.extend(_iter_import_statements(case.body))
    return found


def _first_signature_line(signature: str) -> str:
    """Returns the concise non-decorator header line of a SymbolContract signature."""
    for line in signature.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("@"):
            return stripped
    return signature.strip().splitlines()[0] if signature.strip() else ""


def _is_private_name(qualified_name: str) -> bool:
    """True when the leaf identifier starts with a single underscore (non-dunder)."""
    leaf = qualified_name.rsplit(".", 1)[-1]
    return leaf.startswith("_") and not (leaf.startswith("__") and leaf.endswith("__"))


def _format_dependency_entry(contract: SymbolContract) -> str:
    """Formats a concise 1-line collaborator summary for SymbolContract.dependencies."""
    sig_line = _first_signature_line(contract.signature)
    if sig_line:
        return f"{contract.qualified_name}: {sig_line}"
    return contract.qualified_name


def _extract_attr_chain(node: ast.AST) -> Optional[List[str]]:
    """Extracts a dotted identifier chain from ast.Name / ast.Attribute, or None."""
    parts: List[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _is_dynamic_call(node: ast.Call) -> bool:
    """Identifies dynamic reflection calls that cannot be resolved statically."""
    return (
        isinstance(node.func, ast.Name)
        and node.func.id in {"getattr", "setattr", "delattr", "eval", "exec", "__import__"}
    )


class StaticDependencyGraph:
    """
    Ephemeral, purely static internal dependency graph over parsed repository symbols.

    Supports:
    - A-12a: Forward collaborator extraction populating SymbolContract.dependencies.
    - A-12b: Bounded reverse-dependency propagation (resolve_upstream_impact).
    """

    def __init__(
        self,
        all_symbols: Sequence[SymbolContract],
        file_contents: Mapping[str, str],
        repo_path: Path,
        source_roots: Tuple[Path, ...] = (),
    ) -> None:
        self._repo_path = repo_path
        self._source_roots = source_roots
        self._symbols_by_qualname: Dict[str, SymbolContract] = {}
        self._symbols_by_module: Dict[str, Dict[str, SymbolContract]] = defaultdict(dict)
        self._top_level_by_module: Dict[str, Dict[str, SymbolContract]] = defaultdict(dict)
        self._module_by_file: Dict[str, str] = {}
        self._file_by_module: Dict[str, str] = {}
        self._trees_by_module: Dict[str, ast.Module] = {}
        self._is_package_module: Set[str] = set()
        self._module_reexports: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._module_imports: Dict[str, Set[str]] = defaultdict(set)
        self._module_importers: Dict[str, Set[str]] = defaultdict(set)
        self._forward_edges: Dict[str, Set[str]] = defaultdict(set)
        self._reverse_edges: Dict[str, Set[str]] = defaultdict(set)
        self._symbol_nodes: Dict[str, ast.AST] = {}
        self._enclosing_class_by_method: Dict[str, str] = {}

        self._index_modules_and_symbols(all_symbols, file_contents)
        self._index_reexports()
        self._build_edges()

    def _index_modules_and_symbols(
        self,
        all_symbols: Sequence[SymbolContract],
        file_contents: Mapping[str, str],
    ) -> None:
        for rel_norm, content in sorted(file_contents.items()):
            rel_path = Path(rel_norm)
            if rel_path.suffix != ".py":
                continue
            module_name = _derive_module_name(
                rel_path,
                self._repo_path,
                source_roots=self._source_roots,
            )
            self._module_by_file[rel_norm] = module_name
            self._file_by_module[module_name] = rel_norm
            if rel_path.name == "__init__.py":
                self._is_package_module.add(module_name)
            try:
                tree = ast.parse(content, filename=rel_norm)
            except SyntaxError:
                continue
            self._trees_by_module[module_name] = tree

        for sym in all_symbols:
            self._symbols_by_qualname[sym.qualified_name] = sym
            rel_norm = normalize_repo_rel_posix(sym.file_path, self._repo_path)
            sym_module_name = self._module_by_file.get(rel_norm)
            if sym_module_name is None:
                sym_module_name = _derive_module_name(
                    sym.file_path,
                    self._repo_path,
                    source_roots=self._source_roots,
                )
            self._symbols_by_module[sym_module_name][sym.qualified_name] = sym
            prefix = f"{sym_module_name}."
            if sym.qualified_name.startswith(prefix):
                local_path = sym.qualified_name[len(prefix):]
                if "." not in local_path:
                    self._top_level_by_module[sym_module_name][local_path] = sym

        for module_name, tree in self._trees_by_module.items():
            self._index_ast_nodes(tree.body, module_name, enclosing_class=None)

    def _index_ast_nodes(
        self,
        stmts: Sequence[ast.stmt],
        scope_qualname: str,
        enclosing_class: Optional[str],
    ) -> None:
        for stmt in _iter_scoped_statements(stmts):
            if isinstance(stmt, ast.ClassDef):
                qn = f"{scope_qualname}.{stmt.name}"
                self._symbol_nodes[qn] = stmt
                self._index_ast_nodes(stmt.body, qn, enclosing_class=qn)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{scope_qualname}.{stmt.name}"
                # Keep concrete definition if an @overload stub appeared earlier
                is_overload = any(
                    isinstance(d, (ast.Name, ast.Attribute))
                    and (
                        (isinstance(d, ast.Name) and d.id == "overload")
                        or (isinstance(d, ast.Attribute) and d.attr == "overload")
                    )
                    for d in stmt.decorator_list
                )
                if not is_overload or qn not in self._symbol_nodes:
                    self._symbol_nodes[qn] = stmt
                if enclosing_class is not None and qn in self._symbols_by_qualname:
                    self._enclosing_class_by_method[qn] = enclosing_class

    def _resolve_import_from_module(
        self,
        current_module: str,
        level: int,
        module: Optional[str],
    ) -> str:
        """Resolves absolute or relative ImportFrom target module name statically."""
        if level == 0:
            return module or ""
        if current_module in self._is_package_module:
            base_parts = current_module.split(".") if current_module else []
        else:
            base_parts = current_module.split(".")[:-1] if current_module else []
        up = level - 1
        if up > len(base_parts):
            return ""
        if up > 0:
            base_parts = base_parts[: len(base_parts) - up]
        if module:
            base_parts.extend(module.split("."))
        return ".".join(p for p in base_parts if p)

    def _index_reexports(self) -> None:
        """Collects static re-export mappings from package __init__.py files."""
        for module_name in sorted(self._is_package_module):
            tree = self._trees_by_module.get(module_name)
            if tree is None:
                continue
            for stmt in _iter_import_statements(tree.body):
                if isinstance(stmt, ast.ImportFrom):
                    target_mod = self._resolve_import_from_module(
                        module_name, stmt.level, stmt.module
                    )
                    if not target_mod:
                        continue
                    for alias in stmt.names:
                        if alias.name == "*":
                            continue
                        bound = alias.asname or alias.name
                        candidate_qn = f"{target_mod}.{alias.name}"
                        if candidate_qn in self._symbols_by_qualname:
                            self._module_reexports[module_name][bound] = candidate_qn
                        else:
                            sub_mod = f"{target_mod}.{alias.name}"
                            if sub_mod in self._trees_by_module or sub_mod in self._file_by_module:
                                self._module_reexports[module_name][bound] = sub_mod

    def _resolve_symbol_in_module(
        self,
        module_name: str,
        name: str,
        visited: Optional[Set[Tuple[str, str]]] = None,
    ) -> Optional[str]:
        """Resolves a symbol or submodule exported from module_name, cycle-safe."""
        if visited is None:
            visited = set()
        key = (module_name, name)
        if key in visited:
            return None
        visited.add(key)

        direct_qn = f"{module_name}.{name}"
        if direct_qn in self._symbols_by_qualname:
            return direct_qn
        if direct_qn in self._trees_by_module or direct_qn in self._file_by_module:
            return direct_qn

        reexport = self._module_reexports.get(module_name, {}).get(name)
        if reexport is not None:
            if reexport in self._symbols_by_qualname:
                return reexport
            if reexport in self._trees_by_module or reexport in self._file_by_module:
                return reexport
            if "." in reexport:
                r_mod, r_name = reexport.rsplit(".", 1)
                return self._resolve_symbol_in_module(r_mod, r_name, visited)
        return None

    def _collect_module_bindings(
        self,
        module_name: str,
        tree: ast.Module,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """
        Returns:
          - symbol_bindings: local name -> internal symbol qualified_name
          - module_bindings: local alias -> internal module name
        Also records raw imported module names in self._module_imports (including
        historical/renamed module names not present in current_module index).
        """
        symbol_bindings: Dict[str, str] = {}
        module_bindings: Dict[str, str] = {}

        # Include module's own top-level symbols
        for local_name, sym in self._top_level_by_module.get(module_name, {}).items():
            symbol_bindings[local_name] = sym.qualified_name

        for stmt in _iter_import_statements(tree.body):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self._module_imports[module_name].add(alias.name)
                    if alias.name in self._file_by_module or alias.name in self._trees_by_module:
                        if alias.asname:
                            module_bindings[alias.asname] = alias.name
                        else:
                            root = alias.name.split(".")[0]
                            module_bindings[alias.name] = alias.name
                            if root in self._file_by_module or root in self._trees_by_module:
                                module_bindings[root] = root
            elif isinstance(stmt, ast.ImportFrom):
                target_mod = self._resolve_import_from_module(
                    module_name, stmt.level, stmt.module
                )
                if not target_mod:
                    continue
                self._module_imports[module_name].add(target_mod)
                for alias in stmt.names:
                    if alias.name == "*":
                        for local_name, sym in self._top_level_by_module.get(target_mod, {}).items():
                            symbol_bindings[local_name] = sym.qualified_name
                        continue
                    bound = alias.asname or alias.name
                    self._module_imports[module_name].add(f"{target_mod}.{alias.name}")
                    resolved = self._resolve_symbol_in_module(target_mod, alias.name)
                    if resolved is None:
                        continue
                    if resolved in self._symbols_by_qualname:
                        symbol_bindings[bound] = resolved
                    else:
                        module_bindings[bound] = resolved

        return symbol_bindings, module_bindings

    def _build_edges(self) -> None:
        # First collect module imports & symbol bindings for every indexed module
        module_bindings_map: Dict[str, Tuple[Dict[str, str], Dict[str, str]]] = {}
        for module_name, tree in sorted(self._trees_by_module.items()):
            module_bindings_map[module_name] = self._collect_module_bindings(module_name, tree)

        # Populate module_importers: imported_mod -> all symbols defined in importing module
        for importer_mod, imported_mods in self._module_imports.items():
            importer_syms = list(self._symbols_by_module.get(importer_mod, {}).keys())
            for imported_mod in imported_mods:
                self._module_importers[imported_mod].update(importer_syms)

        # Extract per-symbol forward edges
        for qn, sym in sorted(self._symbols_by_qualname.items()):
            node = self._symbol_nodes.get(qn)
            if node is None:
                continue
            rel_norm = normalize_repo_rel_posix(sym.file_path, self._repo_path)
            sym_module_name = self._module_by_file.get(rel_norm)
            if sym_module_name is None:
                sym_module_name = _derive_module_name(
                    sym.file_path,
                    self._repo_path,
                    source_roots=self._source_roots,
                )
            sym_bindings, mod_bindings = module_bindings_map.get(sym_module_name, ({}, {}))
            enclosing_class = self._enclosing_class_by_method.get(qn)

            targets = self._extract_symbol_targets(
                node=node,
                self_qualname=qn,
                enclosing_class=enclosing_class,
                sym_bindings=sym_bindings,
                mod_bindings=mod_bindings,
            )
            for target_qn in targets:
                if target_qn == qn:
                    continue
                if target_qn not in self._symbols_by_qualname:
                    continue
                self._forward_edges[qn].add(target_qn)
                self._reverse_edges[target_qn].add(qn)

    def _extract_symbol_targets(
        self,
        node: ast.AST,
        self_qualname: str,
        enclosing_class: Optional[str],
        sym_bindings: Mapping[str, str],
        mod_bindings: Mapping[str, str],
    ) -> Set[str]:
        targets: Set[str] = set()

        def _resolve_chain(parts: List[str]) -> Optional[str]:
            if not parts:
                return None
            # Intra-class self.<attr> resolution
            if parts[0] == "self" and len(parts) >= 2 and enclosing_class is not None:
                cand = f"{enclosing_class}.{parts[1]}"
                if cand in self._symbols_by_qualname:
                    return cand
                return None
            # Bound internal symbol (possibly followed by attribute e.g. Cls.method)
            if parts[0] in sym_bindings:
                base_qn = sym_bindings[parts[0]]
                if len(parts) >= 2:
                    sub_qn = f"{base_qn}.{parts[1]}"
                    if sub_qn in self._symbols_by_qualname:
                        return sub_qn
                return base_qn
            # Bound internal module (possibly dotted alias like pkg.mod.sym)
            for prefix_len in range(len(parts) - 1, 0, -1):
                mod_key = ".".join(parts[:prefix_len])
                if mod_key in mod_bindings:
                    resolved_mod = mod_bindings[mod_key]
                    rest = parts[prefix_len:]
                    if rest:
                        first = self._resolve_symbol_in_module(resolved_mod, rest[0])
                        if first is not None and first in self._symbols_by_qualname:
                            if len(rest) >= 2:
                                nested = f"{first}.{rest[1]}"
                                if nested in self._symbols_by_qualname:
                                    return nested
                            return first
            return None

        # Intra-class constructor visibility: methods see enclosing class __init__ (WP-06 A-05a)
        if enclosing_class is not None:
            init_qn = f"{enclosing_class}.__init__"
            if init_qn != self_qualname and init_qn in self._symbols_by_qualname:
                targets.add(init_qn)

        # Class base classes
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                chain = _extract_attr_chain(base)
                if chain is not None:
                    resolved = _resolve_chain(chain)
                    if resolved is not None:
                        targets.add(resolved)

        # Parameter and return type annotations (on functions/methods)
        def _scan_annotation(ann: Optional[ast.AST]) -> None:
            if ann is None:
                return
            for sub in ast.walk(ann):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    chain = _extract_attr_chain(sub)
                    if chain is not None:
                        resolved = _resolve_chain(chain)
                        if resolved is not None:
                            targets.add(resolved)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args: List[ast.arg] = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                _scan_annotation(arg.annotation)
            _scan_annotation(node.returns)

        # Calls inside the symbol body (skipping nested class definitions to avoid leaking scopes)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if _is_dynamic_call(sub):
                    continue
                chain = _extract_attr_chain(sub.func)
                if chain is not None:
                    resolved = _resolve_chain(chain)
                    if resolved is not None:
                        targets.add(resolved)
            elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                if enclosing_class is not None:
                    cand = f"{enclosing_class}.{sub.attr}"
                    if cand in self._symbols_by_qualname:
                        targets.add(cand)

        return targets

    def get_dependencies(self, qualified_name: str) -> Tuple[str, ...]:
        """Returns concise, deterministically sorted collaborator summaries for a symbol."""
        targets = self._forward_edges.get(qualified_name, set())
        entries: List[str] = []
        for target_qn in sorted(targets):
            contract = self._symbols_by_qualname.get(target_qn)
            if contract is not None:
                entries.append(_format_dependency_entry(contract))
        return tuple(entries)

    def populate_symbol_dependencies(
        self,
        symbols: Sequence[SymbolContract],
    ) -> List[SymbolContract]:
        """Returns new SymbolContract instances populated with forward dependency summaries."""
        updated: List[SymbolContract] = []
        for sym in symbols:
            deps = self.get_dependencies(sym.qualified_name)
            if deps == sym.dependencies:
                updated.append(sym)
            else:
                updated.append(
                    SymbolContract(
                        qualified_name=sym.qualified_name,
                        symbol_type=sym.symbol_type,
                        file_path=sym.file_path,
                        line_range=sym.line_range,
                        signature=sym.signature,
                        docstring=sym.docstring,
                        dependencies=deps,
                        is_affected=sym.is_affected,
                        body_start_line=sym.body_start_line,
                    )
                )
        return updated

    def resolve_upstream_impact(
        self,
        affected_symbols: Sequence[SymbolContract],
        deleted_symbols: Sequence[SymbolContract],
        renamed_old_modules: Sequence[str] = (),
        max_private_hops: int = DEFAULT_MAX_PRIVATE_HOPS,
        max_upstream_dependents: int = DEFAULT_MAX_UPSTREAM_DEPENDENTS,
    ) -> Tuple[SymbolContract, ...]:
        """
        Bounded upstream reverse-dependency propagation (A-12b, Option B1):
        - Lifts modified/deleted _private helpers up to max_private_hops (default: 2)
          to their nearest public callers.
        - Collects direct 1-hop upstream callers for all affected/deleted symbols.
        - Collects symbols in modules importing any renamed old module (git mv).
        - Excludes symbols already in affected_symbols or deleted_symbols.
        - Caps total returned indirect symbols at max_upstream_dependents (default: 15).
        """
        direct_qualnames: Set[str] = {
            s.qualified_name for s in affected_symbols
        } | {s.qualified_name for s in deleted_symbols}

        indirect_candidates: Set[str] = set()

        # 1. Direct 1-hop upstream callers + bounded private-helper lifting
        for direct_qn in sorted(direct_qualnames):
            # 1-hop callers
            for caller_qn in self._reverse_edges.get(direct_qn, set()):
                if caller_qn not in direct_qualnames:
                    indirect_candidates.add(caller_qn)

            # Lift _private helpers up to max_private_hops to nearest public callers
            if _is_private_name(direct_qn) and max_private_hops > 0:
                visited: Set[str] = {direct_qn}
                queue: deque[Tuple[str, int]] = deque([(direct_qn, 0)])
                while queue:
                    cur_qn, depth = queue.popleft()
                    if depth >= max_private_hops:
                        continue
                    for caller_qn in sorted(self._reverse_edges.get(cur_qn, set())):
                        if caller_qn in visited:
                            continue
                        visited.add(caller_qn)
                        if caller_qn not in direct_qualnames:
                            indirect_candidates.add(caller_qn)
                        # Continue expanding only through private helpers
                        if _is_private_name(caller_qn):
                            queue.append((caller_qn, depth + 1))

        # 2. Old-module importers from git mv (A-02a / PS-08)
        for old_mod in renamed_old_modules:
            if not old_mod:
                continue
            prefix = f"{old_mod}."
            for imported_mod, importer_syms in self._module_importers.items():
                if imported_mod == old_mod or imported_mod.startswith(prefix):
                    for sym_qn in importer_syms:
                        if sym_qn not in direct_qualnames:
                            indirect_candidates.add(sym_qn)

        # Return sorted, deterministically capped SymbolContract objects
        result: List[SymbolContract] = []
        for qn in sorted(indirect_candidates):
            if len(result) >= max_upstream_dependents:
                break
            sym = self._symbols_by_qualname.get(qn)
            if sym is not None:
                result.append(
                    SymbolContract(
                        qualified_name=sym.qualified_name,
                        symbol_type=sym.symbol_type,
                        file_path=sym.file_path,
                        line_range=sym.line_range,
                        signature=sym.signature,
                        docstring=sym.docstring,
                        dependencies=self.get_dependencies(sym.qualified_name),
                        is_affected=False,
                        body_start_line=sym.body_start_line,
                    )
                )
        return tuple(result)
