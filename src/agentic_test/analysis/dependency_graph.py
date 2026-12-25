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
    _property_accessor_suffix,
    normalize_repo_rel_posix,
)
from agentic_test.core.models import SymbolContract, SymbolType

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


def _iter_scoped_body_nodes(
    stmts: Sequence[ast.stmt],
    stop_at_classes: bool = False,
    stop_at_functions: bool = False,
) -> List[ast.AST]:
    """
    Scope-bounded AST traversal helper (WP-11.8):
    - Halts descent into child ClassDef/FunctionDef/AsyncFunctionDef according to flags.
    - Respects `if TYPE_CHECKING:` guards (skips body, visits else branch).
    """
    collected: List[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef):
            if stop_at_classes:
                return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stop_at_functions:
                return
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for s in node.orelse:
                _visit(s)
            return
        collected.append(node)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in stmts:
        _visit(stmt)
    return collected


def _extract_annotated_class_name(ann: Optional[ast.AST]) -> Optional[List[str]]:
    """Extracts a dotted class reference from a simple annotation or Optional[T] / T | None."""
    if ann is None:
        return None
    chain = _extract_attr_chain(ann)
    if chain is not None:
        return chain
    # Handle Optional[MyService] / Union[MyService, None]
    if isinstance(ann, ast.Subscript):
        base_chain = _extract_attr_chain(ann.value)
        if base_chain and base_chain[-1] in ("Optional", "Union"):
            elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
            non_none = [
                e for e in elts
                if not (isinstance(e, ast.Constant) and e.value is None)
            ]
            if len(non_none) == 1:
                return _extract_annotated_class_name(non_none[0])
    # Handle PEP 604 MyService | None
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        sides = [ann.left, ann.right]
        non_none = [
            s for s in sides
            if not (isinstance(s, ast.Constant) and s.value is None)
        ]
        if len(non_none) == 1:
            return _extract_annotated_class_name(non_none[0])
    return None


class StaticDependencyGraph:
    """
    Ephemeral, purely static internal dependency graph over parsed repository symbols.

    Supports:
    - A-12a: Forward collaborator extraction populating SymbolContract.dependencies.
    - A-12b: Bounded reverse-dependency propagation (resolve_upstream_impact).
    - WP-11.7: Reverse-only edges for deleted symbols/modules.
    - WP-11.8: Property accessor AST disambiguation, scope-bounded visitor, D-05 cap priority.
    - WP-11.9a: Lightweight OOP receiver type tracking for method calls.
    """

    def __init__(
        self,
        all_symbols: Sequence[SymbolContract],
        file_contents: Mapping[str, str],
        repo_path: Path,
        source_roots: Tuple[Path, ...] = (),
        deleted_symbols: Sequence[SymbolContract] = (),
    ) -> None:
        self._repo_path = repo_path
        self._source_roots = source_roots
        self._symbols_by_qualname: Dict[str, SymbolContract] = {}
        self._deleted_qualnames: Set[str] = set()
        self._known_internal_modules: Set[str] = set()
        self._deleted_top_level_by_module: Dict[str, Dict[str, str]] = defaultdict(dict)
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

        self._index_modules_and_symbols(all_symbols, file_contents, deleted_symbols)
        self._index_reexports()
        self._build_edges()

    def _index_modules_and_symbols(
        self,
        all_symbols: Sequence[SymbolContract],
        file_contents: Mapping[str, str],
        deleted_symbols: Sequence[SymbolContract] = (),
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
            self._known_internal_modules.add(module_name)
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
            self._known_internal_modules.add(sym_module_name)
            self._symbols_by_module[sym_module_name][sym.qualified_name] = sym
            prefix = f"{sym_module_name}."
            if sym.qualified_name.startswith(prefix):
                local_path = sym.qualified_name[len(prefix):]
                if "." not in local_path:
                    self._top_level_by_module[sym_module_name][local_path] = sym

        # WP-11.7: Index deleted symbols and their modules for reverse-only edges
        for sym in deleted_symbols:
            if sym.qualified_name in self._symbols_by_qualname:
                continue
            self._deleted_qualnames.add(sym.qualified_name)
            del_module_name = _derive_module_name(
                sym.file_path,
                self._repo_path,
                source_roots=self._source_roots,
            )
            self._known_internal_modules.add(del_module_name)
            prefix = f"{del_module_name}."
            if sym.qualified_name.startswith(prefix):
                local_path = sym.qualified_name[len(prefix):]
                if "." not in local_path:
                    self._deleted_top_level_by_module[del_module_name][local_path] = sym.qualified_name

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
                base_qn = f"{scope_qualname}.{stmt.name}"
                # WP-11.8: Keep @property, .setter, and .deleter AST nodes distinct
                accessor = _property_accessor_suffix(stmt) if enclosing_class is not None else None
                qn = f"{base_qn}.{accessor}" if accessor else base_qn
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
        if direct_qn in self._symbols_by_qualname or direct_qn in self._deleted_qualnames:
            return direct_qn
        if (
            direct_qn in self._trees_by_module
            or direct_qn in self._file_by_module
            or direct_qn in self._known_internal_modules
        ):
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
                    if (
                        alias.name in self._file_by_module
                        or alias.name in self._trees_by_module
                        or alias.name in self._known_internal_modules
                    ):
                        if alias.asname:
                            module_bindings[alias.asname] = alias.name
                        else:
                            root = alias.name.split(".")[0]
                            module_bindings[alias.name] = alias.name
                            if (
                                root in self._file_by_module
                                or root in self._trees_by_module
                                or root in self._known_internal_modules
                            ):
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
                        for local_name, del_qn in self._deleted_top_level_by_module.get(target_mod, {}).items():
                            symbol_bindings.setdefault(local_name, del_qn)
                        continue
                    bound = alias.asname or alias.name
                    self._module_imports[module_name].add(f"{target_mod}.{alias.name}")
                    resolved = self._resolve_symbol_in_module(target_mod, alias.name)
                    if resolved is None:
                        continue
                    if resolved in self._symbols_by_qualname or resolved in self._deleted_qualnames:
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
                if target_qn in self._symbols_by_qualname:
                    self._forward_edges[qn].add(target_qn)
                    self._reverse_edges[target_qn].add(qn)
                elif target_qn in self._deleted_qualnames:
                    # WP-11.7: Reverse-only edge so dead targets never pollute forward dependencies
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
        # WP-11.9a: Lightweight per-symbol receiver type bindings (var / self.<attr> -> internal class qualname)
        local_var_types: Dict[str, str] = {}
        self_attr_types: Dict[str, str] = {}

        def _is_known_symbol(cand: str) -> bool:
            return cand in self._symbols_by_qualname or cand in self._deleted_qualnames

        def _resolve_chain(parts: List[str]) -> Optional[str]:
            if not parts:
                return None
            # WP-11.9a: self.<attr>.<method> using constructor-initialized self attribute types
            if parts[0] == "self" and len(parts) >= 3 and parts[1] in self_attr_types:
                cls_qn = self_attr_types[parts[1]]
                method_qn = f"{cls_qn}.{parts[2]}"
                if _is_known_symbol(method_qn):
                    return method_qn
                return cls_qn
            # Intra-class self.<attr> resolution
            if parts[0] == "self" and len(parts) >= 2 and enclosing_class is not None:
                cand = f"{enclosing_class}.{parts[1]}"
                if _is_known_symbol(cand):
                    return cand
                return None
            # WP-11.9a: local variable / parameter receiver resolution (x.method())
            if parts[0] in local_var_types and len(parts) >= 2:
                cls_qn = local_var_types[parts[0]]
                method_qn = f"{cls_qn}.{parts[1]}"
                if _is_known_symbol(method_qn):
                    return method_qn
                return cls_qn
            # Bound internal symbol (possibly followed by attribute e.g. Cls.method)
            if parts[0] in sym_bindings:
                base_qn = sym_bindings[parts[0]]
                if len(parts) >= 2:
                    sub_qn = f"{base_qn}.{parts[1]}"
                    if _is_known_symbol(sub_qn):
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
                        if first is not None and _is_known_symbol(first):
                            if len(rest) >= 2:
                                nested = f"{first}.{rest[1]}"
                                if _is_known_symbol(nested):
                                    return nested
                            return first
            return None

        def _is_class_symbol(qualname: Optional[str]) -> bool:
            if not qualname:
                return False
            sym = self._symbols_by_qualname.get(qualname)
            return sym is not None and sym.symbol_type == SymbolType.CLASS

        # Pre-seed self_attr_types from enclosing class __init__ (WP-11.9a)
        if enclosing_class is not None:
            init_qn = f"{enclosing_class}.__init__"
            if init_qn != self_qualname and init_qn in self._symbols_by_qualname:
                targets.add(init_qn)
            init_node = self._symbol_nodes.get(init_qn)
            if isinstance(init_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                init_body_nodes = _iter_scoped_body_nodes(init_node.body, stop_at_classes=True)
                for bnode in init_body_nodes:
                    if isinstance(bnode, ast.Assign) and isinstance(bnode.value, ast.Call):
                        call_chain = _extract_attr_chain(bnode.value.func)
                        cls_target = _resolve_chain(call_chain) if call_chain else None
                        if _is_class_symbol(cls_target):
                            assert cls_target is not None
                            for tgt in bnode.targets:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                ):
                                    self_attr_types[tgt.attr] = cls_target
                    elif isinstance(bnode, ast.AnnAssign):
                        if (
                            isinstance(bnode.target, ast.Attribute)
                            and isinstance(bnode.target.value, ast.Name)
                            and bnode.target.value.id == "self"
                        ):
                            ann_chain = _extract_annotated_class_name(bnode.annotation)
                            cls_target = _resolve_chain(ann_chain) if ann_chain else None
                            if not cls_target and isinstance(bnode.value, ast.Call):
                                call_chain = _extract_attr_chain(bnode.value.func)
                                cls_target = _resolve_chain(call_chain) if call_chain else None
                            if _is_class_symbol(cls_target):
                                assert cls_target is not None
                                self_attr_types[bnode.target.attr] = cls_target

        # Class base classes, decorators, and class-level expressions (WP-11.8: stop at child defs/classes)
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                chain = _extract_attr_chain(base)
                if chain is not None:
                    resolved = _resolve_chain(chain)
                    if resolved is not None:
                        targets.add(resolved)
            for dec in node.decorator_list:
                for sub in ast.walk(dec):
                    if isinstance(sub, ast.Call) and not _is_dynamic_call(sub):
                        chain = _extract_attr_chain(sub.func)
                        resolved = _resolve_chain(chain) if chain else None
                        if resolved is not None:
                            targets.add(resolved)
            class_body_nodes = _iter_scoped_body_nodes(
                node.body, stop_at_classes=True, stop_at_functions=True
            )
            for sub in class_body_nodes:
                if isinstance(sub, ast.Call) and not _is_dynamic_call(sub):
                    chain = _extract_attr_chain(sub.func)
                    resolved = _resolve_chain(chain) if chain else None
                    if resolved is not None:
                        targets.add(resolved)
            return targets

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
            def _scan_expr_calls(expr: Optional[ast.AST]) -> None:
                if expr is None:
                    return
                for sub in ast.walk(expr):
                    if isinstance(sub, ast.Call) and not _is_dynamic_call(sub):
                        chain = _extract_attr_chain(sub.func)
                        resolved = _resolve_chain(chain) if chain else None
                        if resolved is not None:
                            targets.add(resolved)
                    elif isinstance(sub, (ast.Name, ast.Attribute)):
                        chain = _extract_attr_chain(sub)
                        resolved = _resolve_chain(chain) if chain else None
                        if resolved is not None:
                            targets.add(resolved)

            # WP-11.8 follow-up: Scan function/method decorators and positional/kw-only defaults
            for dec in node.decorator_list:
                _scan_expr_calls(dec)
            for default_expr in node.args.defaults:
                _scan_expr_calls(default_expr)
            for kw_default_expr in node.args.kw_defaults:
                _scan_expr_calls(kw_default_expr)

            for arg in all_args:
                _scan_annotation(arg.annotation)
                # WP-11.9a: bind parameter name to annotated internal class
                ann_chain = _extract_annotated_class_name(arg.annotation)
                if ann_chain is not None:
                    resolved_cls = _resolve_chain(ann_chain)
                    if _is_class_symbol(resolved_cls):
                        assert resolved_cls is not None
                        local_var_types[arg.arg] = resolved_cls
            _scan_annotation(node.returns)

            # WP-11.8: Traverse function body (including nested closures/lambdas)
            # while stopping at nested ClassDef boundaries so `self` never leaks across classes.
            body_nodes = _iter_scoped_body_nodes(node.body, stop_at_classes=True)

            # WP-11.9a: Collect direct local constructor/annotated assignments (SymbolType.CLASS only)
            for sub in body_nodes:
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                    call_chain = _extract_attr_chain(sub.value.func)
                    cls_target = _resolve_chain(call_chain) if call_chain else None
                    if _is_class_symbol(cls_target):
                        assert cls_target is not None
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                local_var_types[tgt.id] = cls_target
                            elif (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "self"
                            ):
                                self_attr_types[tgt.attr] = cls_target
                elif isinstance(sub, ast.AnnAssign):
                    ann_chain = _extract_annotated_class_name(sub.annotation)
                    cls_target = _resolve_chain(ann_chain) if ann_chain else None
                    if not cls_target and isinstance(sub.value, ast.Call):
                        call_chain = _extract_attr_chain(sub.value.func)
                        cls_target = _resolve_chain(call_chain) if call_chain else None
                    if _is_class_symbol(cls_target):
                        assert cls_target is not None
                        if isinstance(sub.target, ast.Name):
                            local_var_types[sub.target.id] = cls_target
                        elif (
                            isinstance(sub.target, ast.Attribute)
                            and isinstance(sub.target.value, ast.Name)
                            and sub.target.value.id == "self"
                        ):
                            self_attr_types[sub.target.attr] = cls_target

            for sub in body_nodes:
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
                        if _is_known_symbol(cand):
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

        tier1_public_callers: Set[str] = set()
        tier2_rename_importers: Set[str] = set()

        # 1. Direct 1-hop public callers + bounded private-helper lifting (max_private_hops=2).
        # WP-11.8 (D-05): traverse intermediate _private helpers without emitting them into output.
        for direct_qn in sorted(direct_qualnames):
            for caller_qn in self._reverse_edges.get(direct_qn, set()):
                if caller_qn not in direct_qualnames and not _is_private_name(caller_qn):
                    tier1_public_callers.add(caller_qn)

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
                        if _is_private_name(caller_qn):
                            queue.append((caller_qn, depth + 1))
                        elif caller_qn not in direct_qualnames:
                            tier1_public_callers.add(caller_qn)
            else:
                # Also lift through 1-hop private callers of a public symbol? Keep 2-hop bound for private helpers.
                for caller_qn in sorted(self._reverse_edges.get(direct_qn, set())):
                    if _is_private_name(caller_qn):
                        visited_p: Set[str] = {direct_qn, caller_qn}
                        queue_p: deque[Tuple[str, int]] = deque([(caller_qn, 1)])
                        while queue_p:
                            cur_p, depth_p = queue_p.popleft()
                            if depth_p >= max_private_hops:
                                continue
                            for up_qn in sorted(self._reverse_edges.get(cur_p, set())):
                                if up_qn in visited_p:
                                    continue
                                visited_p.add(up_qn)
                                if _is_private_name(up_qn):
                                    queue_p.append((up_qn, depth_p + 1))
                                elif up_qn not in direct_qualnames:
                                    tier1_public_callers.add(up_qn)

        # 2. Old-module importers from git mv (A-02a / PS-08) -> Tier 2
        for old_mod in renamed_old_modules:
            if not old_mod:
                continue
            prefix = f"{old_mod}."
            for imported_mod, importer_syms in self._module_importers.items():
                if imported_mod == old_mod or imported_mod.startswith(prefix):
                    for sym_qn in importer_syms:
                        if (
                            sym_qn not in direct_qualnames
                            and sym_qn not in tier1_public_callers
                            and not _is_private_name(sym_qn)
                        ):
                            tier2_rename_importers.add(sym_qn)

        ordered_candidates = sorted(tier1_public_callers) + sorted(tier2_rename_importers)

        # Return deterministically prioritized, capped SymbolContract objects
        result: List[SymbolContract] = []
        for qn in ordered_candidates:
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
