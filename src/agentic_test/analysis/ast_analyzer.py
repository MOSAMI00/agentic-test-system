"""
PythonASTAnalyzer: Concrete implementation of CodeAnalyzer protocol using Python standard library ast.
Stage 3 Section 4.4.4.1 & Listing 4.1.
Enforces INV-01 and INV-02: Zero target application code execution during parsing.
"""

import ast
from pathlib import Path
import posixpath
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from agentic_test.core.models import ChangeType, DiffHunk, SymbolContract, SymbolType
from agentic_test.core.protocols.analyzer import CodeAnalyzer, SyntaxParsingError


def normalize_repo_rel_posix(path: Path, root_path: Optional[Path] = None) -> str:
    """
    Normalizes a file path to its canonical repository-relative POSIX representation
    for exact path comparison (A-06b). Never matches by basename or suffix.
    """
    candidate = path
    if candidate.is_absolute() and root_path is not None:
        try:
            candidate = candidate.resolve().relative_to(root_path.resolve())
        except ValueError:
            pass
    return posixpath.normpath(candidate.as_posix())


def _derive_module_name(
    file_path: Path,
    root_path: Optional[Path] = None,
    source_roots: Tuple[Path, ...] = (),
) -> str:
    """
    Derives a normalized Python module name from a file path (A-06c).

    - Matches against ``source_roots`` using complete path components and selects
      the most specific (longest) matching source root.
    - Strips ``src/`` only when it is a non-package source root (no ``src/__init__.py``).
    - Preserves ``src.<mod>`` when ``src/__init__.py`` makes ``src`` a package.
    - Supports custom roots (e.g. ``lib/``), overlapping roots, and PEP 420 namespace
      packages without requiring ``__init__.py`` in every directory.
    """
    if root_path is not None:
        try:
            rel_path = file_path.resolve().relative_to(root_path.resolve())
        except ValueError:
            rel_path = file_path
    else:
        rel_path = file_path

    parts = list(rel_path.parts)
    if not parts:
        return file_path.stem

    matched_prefix_len: Optional[int] = None
    if source_roots:
        for sroot in source_roots:
            root_parts = () if sroot == Path(".") else sroot.parts
            rlen = len(root_parts)
            if rlen == 0:
                if matched_prefix_len is None or 0 > matched_prefix_len:
                    matched_prefix_len = 0
            elif len(parts) > rlen and tuple(parts[:rlen]) == root_parts:
                if matched_prefix_len is None or rlen > matched_prefix_len:
                    matched_prefix_len = rlen

    if matched_prefix_len is not None:
        parts = parts[matched_prefix_len:]
    elif parts[0] == "src":
        # Fallback when no explicit source_roots were supplied:
        # strip leading 'src' only if src is NOT itself a Python package.
        src_is_pkg = root_path is not None and (root_path / "src" / "__init__.py").is_file()
        if not src_is_pkg:
            parts = parts[1:]

    if not parts:
        return file_path.stem

    # If the file is __init__.py, the module name is the enclosing directory
    if parts[-1] == "__init__.py" or rel_path.stem == "__init__":
        if len(parts) > 1:
            return ".".join(parts[:-1])
        return rel_path.parent.name or "package"

    # Replace last element with its stem
    stem = Path(parts[-1]).stem
    dotted_parts = parts[:-1] + [stem]
    return ".".join(dotted_parts)


def _decorator_text(dec: ast.expr) -> str:
    try:
        return f"@{ast.unparse(dec)}"
    except Exception:
        return "@..."


def _node_line_range(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
) -> Tuple[int, int]:
    """Returns 1-indexed (start, end) including leading decorator lines (A-04)."""
    start = min((d.lineno for d in node.decorator_list), default=node.lineno)
    end = getattr(node, "end_lineno", node.lineno)
    return (start, end)


def _node_body_start_line(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
) -> Optional[int]:
    """Returns 1-indexed first executable body line after decorators, header, and docstring (A-11c)."""
    body = node.body
    if not body:
        return None
    start_idx = 0
    first = body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        start_idx = 1
    if start_idx >= len(body):
        return None
    return body[start_idx].lineno


def _is_declarative_body(stmts: Sequence[ast.stmt]) -> bool:
    """
    True iff every statement in `stmts` is `pass`, a docstring string constant,
    or `...` (Ellipsis) (PL-04, OD-04 = A). Empty bodies also return True.
    """
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if stmt.value.value is Ellipsis or isinstance(stmt.value.value, str):
                continue
        return False
    return True


def _is_declarative_protocol_body(stmts: Sequence[ast.stmt]) -> bool:
    """
    True iff every statement in a Protocol class body is declarative:
    `pass`, a docstring string constant, `...` (Ellipsis), an annotation-only
    member (`ast.AnnAssign` with `value is None`), or a FunctionDef /
    AsyncFunctionDef whose own body is declarative under `_is_declarative_body`
    (PL-04, OD-04 = A, WP-08d, WP-08g).
    """
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if stmt.value.value is Ellipsis or isinstance(stmt.value.value, str):
                continue
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_declarative_body(stmt.body):
                continue
        return False
    return True


def _is_abstractmethod_decorator(dec: ast.expr) -> bool:
    """Matches @abstractmethod and @abc.abstractmethod (including call forms if any)."""
    target: ast.expr = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id == "abstractmethod"
    if isinstance(target, ast.Attribute) and target.attr == "abstractmethod":
        return isinstance(target.value, ast.Name) and target.value.id == "abc"
    return False


def _has_abstractmethod_decorator(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
) -> bool:
    return any(_is_abstractmethod_decorator(d) for d in node.decorator_list)


def _is_protocol_base(base: ast.expr) -> bool:
    """Matches Protocol, typing.Protocol, typing_extensions.Protocol (and subscripted forms)."""
    target: ast.expr = base.value if isinstance(base, ast.Subscript) else base
    if isinstance(target, ast.Name):
        return target.id == "Protocol"
    if isinstance(target, ast.Attribute) and target.attr == "Protocol":
        return isinstance(target.value, ast.Name) and target.value.id in ("typing", "typing_extensions")
    return False


def _is_protocol_class(node: ast.ClassDef) -> bool:
    return any(_is_protocol_base(b) for b in node.bases)


def _is_typeddict_base(base: ast.expr) -> bool:
    """Matches TypedDict, typing.TypedDict, typing_extensions.TypedDict (and subscripted forms)."""
    target: ast.expr = base.value if isinstance(base, ast.Subscript) else base
    if isinstance(target, ast.Name):
        return target.id == "TypedDict"
    if isinstance(target, ast.Attribute) and target.attr == "TypedDict":
        return isinstance(target.value, ast.Name) and target.value.id in ("typing", "typing_extensions")
    return False


def _is_typeddict_class(node: ast.ClassDef) -> bool:
    """True iff any base matches TypedDict; class keywords (e.g. total=) are ignored (WP-08h)."""
    return any(_is_typeddict_base(b) for b in node.bases)


def _is_declarative_typeddict_body(stmts: Sequence[ast.stmt]) -> bool:
    """
    True iff every statement in a TypedDict class body is declarative:
    `pass`, a docstring string constant, `...` (Ellipsis), or an annotation-only
    member (`ast.AnnAssign` with `value is None`) (WP-08h).
    """
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if stmt.value.value is Ellipsis or isinstance(stmt.value.value, str):
                continue
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            continue
        return False
    return True


def _is_dataclass_class(node: ast.ClassDef) -> bool:
    """Matches @dataclass and @dataclasses.dataclass (optionally called with kwargs)."""
    for dec in node.decorator_list:
        target: ast.expr = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "dataclass":
            return True
        if (
            isinstance(target, ast.Attribute)
            and target.attr == "dataclass"
            and isinstance(target.value, ast.Name)
            and target.value.id == "dataclasses"
        ):
            return True
    return False


def _is_overload_decorator(dec: ast.expr) -> bool:
    """Matches @overload, @typing.overload, and @typing_extensions.overload (A-17a)."""
    if isinstance(dec, ast.Name):
        return dec.id == "overload"
    if isinstance(dec, ast.Attribute) and dec.attr == "overload":
        if isinstance(dec.value, ast.Name):
            return dec.value.id in ("typing", "typing_extensions")
    return False


def _has_overload_decorator(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
) -> bool:
    return any(_is_overload_decorator(d) for d in node.decorator_list)


def _property_accessor_suffix(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
) -> Optional[str]:
    """Returns 'setter' or 'deleter' for @<prop>.setter / @<prop>.deleter (A-17a)."""
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr in ("setter", "deleter"):
            return dec.attr
    return None


def _is_type_checking_guard(test: ast.expr) -> bool:
    """Matches `if TYPE_CHECKING:` and `if typing.TYPE_CHECKING:` guards (A-17b)."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _iter_scoped_statements(stmts: Sequence[ast.stmt]) -> Iterable[ast.stmt]:
    """
    Bounded recursive visitor yielding direct FunctionDef/AsyncFunctionDef/ClassDef
    statements inside module/class scopes, descending through If, Try, TryStar,
    With/AsyncWith, and Match blocks (A-17b).

    - Skips the body of ``if TYPE_CHECKING:`` while still visiting its ``else:`` branch.
    - Never descends into function bodies (closures are never extracted as symbols).
    """
    try_types: Tuple[type, ...] = (ast.Try,)
    try_star = getattr(ast, "TryStar", None)
    if try_star is not None:
        try_types = (ast.Try, try_star)

    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield stmt
        elif isinstance(stmt, ast.If):
            if not _is_type_checking_guard(stmt.test):
                yield from _iter_scoped_statements(stmt.body)
            yield from _iter_scoped_statements(stmt.orelse)
        elif isinstance(stmt, try_types):
            if isinstance(stmt, ast.Try) or (try_star is not None and isinstance(stmt, try_star)):
                yield from _iter_scoped_statements(stmt.body)
                for handler in stmt.handlers:
                    yield from _iter_scoped_statements(handler.body)
                yield from _iter_scoped_statements(stmt.orelse)
                yield from _iter_scoped_statements(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_scoped_statements(stmt.body)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_scoped_statements(case.body)


def _format_signature(node: ast.AST) -> str:
    """Reconstructs the function/method signature string from an AST node, including decorators (A-04)."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""

    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    name = node.name

    # Build argument list using ast.unparse for annotations and defaults
    args_str = ""
    try:
        args_str = ast.unparse(node.args)
    except Exception:
        # Fallback manual reconstruction if unparse fails
        arg_names = [arg.arg for arg in node.args.args]
        args_str = ", ".join(arg_names)

    return_annot = ""
    if node.returns:
        try:
            return_annot = f" -> {ast.unparse(node.returns)}"
        except Exception:
            return_annot = ""

    sig_line = f"{prefix}{name}({args_str}){return_annot}"
    if node.decorator_list:
        dec_lines = [_decorator_text(d) for d in node.decorator_list]
        return "\n".join([*dec_lines, sig_line])
    return sig_line


def _format_class_signature(node: ast.ClassDef) -> str:
    """
    Formats a class signature including decorators, base classes, and ``__init__``
    parameters when present (A-04, A-05a). Plain classes remain ``class <Name>``.
    """
    bases_str = ""
    if node.bases:
        try:
            bases_str = f"({', '.join(ast.unparse(b) for b in node.bases)})"
        except Exception:
            bases_str = ""

    init_suffix = ""
    for stmt in _iter_scoped_statements(node.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__":
            try:
                init_args = ast.unparse(stmt.args)
                init_suffix = f" [__init__({init_args})]"
            except Exception:
                init_suffix = ""
            break

    sig_line = f"class {node.name}{bases_str}{init_suffix}"
    if node.decorator_list:
        dec_lines = [_decorator_text(d) for d in node.decorator_list]
        return "\n".join([*dec_lines, sig_line])
    return sig_line


class PythonASTAnalyzer(CodeAnalyzer):
    """
    Concrete realization of the CodeAnalyzer protocol.
    Parses Python source files using the standard library ast module without executing target code.
    """

    def __init__(self, root_path: Optional[Path] = None) -> None:
        """
        Initializes PythonASTAnalyzer with an optional repository/source root path.

        :param root_path: Root directory used to derive normalized module names.
        """
        self._root_path = root_path

    def parse_symbols(
        self,
        file_path: Path,
        content: str,
        root_path: Optional[Path] = None,
        source_roots: Tuple[Path, ...] = (),
    ) -> List[SymbolContract]:
        """
        Statically parses Python source code content into structured SymbolContract entities.
        Does NOT execute or import the parsed code. Preserves two-argument calls with
        optional layout context keywords (A-06a, A-06c).

        :param file_path: Path to the target source file.
        :param content: Raw UTF-8 source code string.
        :param root_path: Optional repository root overriding the instance root.
        :param source_roots: Optional repository-relative source roots from ProjectLayout.
        :return: List of parsed callable symbols (functions, methods, classes).
        :raises SyntaxParsingError: If source contains unrecoverable syntax errors.
        """
        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError as err:
            raise SyntaxParsingError(f"Syntax error parsing {file_path}: {err}") from err

        effective_root = root_path if root_path is not None else self._root_path
        module_name = _derive_module_name(
            file_path,
            effective_root,
            source_roots=source_roots,
        )
        symbols: List[SymbolContract] = []
        self._collect_scope_symbols(
            stmts=tree.body,
            scope_qualname=module_name,
            file_path=file_path,
            is_class_scope=False,
            out=symbols,
        )
        return symbols

    @classmethod
    def _collect_scope_symbols(
        cls,
        stmts: Sequence[ast.stmt],
        scope_qualname: str,
        file_path: Path,
        is_class_scope: bool,
        out: List[SymbolContract],
        is_protocol_scope: bool = False,
    ) -> None:
        """
        Extracts symbols from a module or class scope with:
        - A-04 decorator line spans and structural signatures,
        - A-17a @overload folding and .setter/.deleter disambiguation (zero duplicate qualnames),
        - A-17b bounded recursive descent into conditional/nested-class blocks, and
        - A-05a enriched CLASS signatures.
        """
        overload_stubs: Dict[str, List[Tuple[Tuple[int, int], str]]] = {}
        emitted_index: Dict[str, int] = {}

        def _record_contract(contract: SymbolContract) -> None:
            qn = contract.qualified_name
            if qn in emitted_index:
                idx = emitted_index[qn]
                existing = out[idx]
                merged_range = (
                    min(existing.line_range[0], contract.line_range[0]),
                    max(existing.line_range[1], contract.line_range[1]),
                )
                merged_doc = existing.docstring or contract.docstring
                merged_sig = (
                    existing.signature
                    if existing.signature == contract.signature
                    else f"{existing.signature}\n{contract.signature}"
                )
                out[idx] = SymbolContract(
                    qualified_name=qn,
                    symbol_type=existing.symbol_type,
                    file_path=existing.file_path,
                    line_range=merged_range,
                    signature=merged_sig,
                    docstring=merged_doc,
                    dependencies=existing.dependencies,
                    is_affected=existing.is_affected or contract.is_affected,
                    body_start_line=(
                        contract.body_start_line
                        if contract.body_start_line is not None
                        else existing.body_start_line
                    ),
                    is_declarative_stub=existing.is_declarative_stub and contract.is_declarative_stub,
                )
            else:
                emitted_index[qn] = len(out)
                out.append(contract)

        for node in _iter_scoped_statements(stmts):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                base_name = f"{scope_qualname}.{node.name}" if scope_qualname else node.name
                if is_class_scope:
                    accessor = _property_accessor_suffix(node)
                    qualname = f"{base_name}.{accessor}" if accessor else base_name
                    sym_type = SymbolType.METHOD
                else:
                    qualname = base_name
                    sym_type = SymbolType.FUNCTION

                line_range = _node_line_range(node)
                sig = _format_signature(node)

                if _has_overload_decorator(node):
                    overload_stubs.setdefault(qualname, []).append((line_range, sig))
                    continue

                stubs = overload_stubs.pop(qualname, [])
                if stubs:
                    stub_starts = [sr[0] for sr, _ in stubs]
                    line_range = (min(line_range[0], *stub_starts), line_range[1])
                    sig = "\n".join([*(ss for _, ss in stubs), sig])

                doc = ast.get_docstring(node)
                is_fn_stub = _is_declarative_body(node.body) and (
                    _has_abstractmethod_decorator(node)
                    or (is_class_scope and is_protocol_scope)
                )
                _record_contract(
                    SymbolContract(
                        qualified_name=qualname,
                        symbol_type=sym_type,
                        file_path=file_path,
                        line_range=line_range,
                        signature=sig,
                        docstring=doc,
                        is_affected=False,
                        body_start_line=_node_body_start_line(node),
                        is_declarative_stub=is_fn_stub,
                    )
                )

            elif isinstance(node, ast.ClassDef):
                cls_qualname = f"{scope_qualname}.{node.name}" if scope_qualname else node.name
                cls_line_range = _node_line_range(node)
                cls_doc = ast.get_docstring(node)
                cls_sig = _format_class_signature(node)
                cls_is_protocol = _is_protocol_class(node)
                cls_is_typeddict = _is_typeddict_class(node)
                # @dataclass synthesizes executable runtime methods even with a `pass` body.
                cls_is_stub = (
                    (
                        _is_declarative_protocol_body(node.body)
                        if cls_is_protocol
                        else (
                            _is_declarative_typeddict_body(node.body)
                            if cls_is_typeddict
                            else _is_declarative_body(node.body)
                        )
                    )
                    and not _is_dataclass_class(node)
                )

                _record_contract(
                    SymbolContract(
                        qualified_name=cls_qualname,
                        symbol_type=SymbolType.CLASS,
                        file_path=file_path,
                        line_range=cls_line_range,
                        signature=cls_sig,
                        docstring=cls_doc,
                        is_affected=False,
                        body_start_line=_node_body_start_line(node),
                        is_declarative_stub=cls_is_stub,
                    )
                )

                cls._collect_scope_symbols(
                    stmts=node.body,
                    scope_qualname=cls_qualname,
                    file_path=file_path,
                    is_class_scope=True,
                    out=out,
                    is_protocol_scope=cls_is_protocol,
                )

        # Flush any stub-only @overload definitions (e.g., stub files without concrete def)
        for qualname, stubs in overload_stubs.items():
            stub_starts = [sr[0] for sr, _ in stubs]
            stub_ends = [sr[1] for sr, _ in stubs]
            merged_sig = "\n".join(ss for _, ss in stubs)
            _record_contract(
                SymbolContract(
                    qualified_name=qualname,
                    symbol_type=SymbolType.METHOD if is_class_scope else SymbolType.FUNCTION,
                    file_path=file_path,
                    line_range=(min(stub_starts), max(stub_ends)),
                    signature=merged_sig,
                    docstring=None,
                    is_affected=False,
                    is_declarative_stub=True,
                )
            )

    def extract_dependencies(self, file_path: Path, content: str) -> List[str]:
        """
        Extracts imported module dependencies, packages, and standard libraries.

        :param file_path: Path to the target source file.
        :param content: Raw source code string.
        :return: Sorted list of imported module names (e.g., ['math', 'os', 'typing']).
        """
        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError as err:
            raise SyntaxParsingError(f"Syntax error extracting dependencies from {file_path}: {err}") from err

        dependencies: Set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    if root_pkg:
                        dependencies.add(root_pkg)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_pkg = node.module.split(".")[0]
                    if root_pkg:
                        dependencies.add(root_pkg)
                elif node.level and node.level > 0:
                    # Relative import without module (e.g., 'from . import foo')
                    for alias in node.names:
                        dependencies.add(alias.name.split(".")[0])

        return sorted(dependencies)

    @staticmethod
    def _extract_hunk_changes(hunk: DiffHunk) -> Tuple[Set[int], List[Tuple[int, int, bool]], bool]:
        """
        Parses unified diff hunk content to extract changed lines and deletion insertion boundaries.
        Returns:
            (added_lines, deletion_boundaries, has_evidence)
            - added_lines: Set of 1-based new-file line numbers for '+' lines.
            - deletion_boundaries: List of (L_prev, L_next, is_indented_body) for deletion blocks.
            - has_evidence: True if hunk content contained parseable unified diff lines.
        """
        if not hunk.content or not hunk.content.strip():
            return set(), [], False

        lines = hunk.content.splitlines()
        header_idx = -1
        for idx, line in enumerate(lines):
            if line.startswith("@@"):
                header_idx = idx
                break

        if header_idx == -1:
            return set(), [], False

        added_lines: Set[int] = set()
        deletion_boundaries: List[Tuple[int, int, bool]] = []
        curr_new_line = hunk.new_start
        has_evidence = False

        in_deletion_run = False
        del_prev_line = curr_new_line - 1
        del_lines_content: List[str] = []

        for line in lines[header_idx + 1:]:
            if not line:
                continue
            prefix = line[0]
            if prefix == " ":
                if in_deletion_run:
                    is_indented = all(
                        c.startswith((" ", "\t")) and not c.lstrip().startswith(("def ", "class ", "@"))
                        for c in del_lines_content if c.strip()
                    ) and any(c.strip() for c in del_lines_content)
                    deletion_boundaries.append((del_prev_line, curr_new_line, is_indented))
                    in_deletion_run = False
                    del_lines_content = []

                curr_new_line += 1
                del_prev_line = curr_new_line - 1
            elif prefix == "+":
                if in_deletion_run:
                    is_indented = all(
                        c.startswith((" ", "\t")) and not c.lstrip().startswith(("def ", "class ", "@"))
                        for c in del_lines_content if c.strip()
                    ) and any(c.strip() for c in del_lines_content)
                    deletion_boundaries.append((del_prev_line, curr_new_line, is_indented))
                    in_deletion_run = False
                    del_lines_content = []

                added_lines.add(curr_new_line)
                curr_new_line += 1
                del_prev_line = curr_new_line - 1
                has_evidence = True
            elif prefix == "-":
                if not in_deletion_run:
                    in_deletion_run = True
                    del_prev_line = curr_new_line - 1
                    del_lines_content = []
                del_lines_content.append(line[1:])
                has_evidence = True

        if in_deletion_run:
            is_indented = all(
                c.startswith((" ", "\t")) and not c.lstrip().startswith(("def ", "class ", "@"))
                for c in del_lines_content if c.strip()
            ) and any(c.strip() for c in del_lines_content)
            deletion_boundaries.append((del_prev_line, curr_new_line, is_indented))

        return added_lines, deletion_boundaries, has_evidence

    def resolve_affected_symbols(
        self,
        symbols: List[SymbolContract],
        diff_hunks: List[DiffHunk],
    ) -> List[SymbolContract]:
        """
        Intersects unified diff line ranges with AST symbol spans to identify
        all callable symbols modified or introduced by the working tree diff.
        Uses exact changed-line evidence and insertion boundaries from hunk.content when available;
        falls back to coarse hunk bounding box only for synthetic hunks.

        :param symbols: Full list of extracted symbols for the repository.
        :param diff_hunks: Parsed unified diff hunks.
        :return: Subset of symbols directly intersected by modified lines, with is_affected=True.
        """
        affected_symbols: List[SymbolContract] = []

        # Precompute child method / nested-class spans for each CLASS symbol (A-05a)
        class_child_spans: Dict[str, List[Tuple[int, int]]] = {}
        for s in symbols:
            if s.symbol_type == SymbolType.CLASS:
                prefix = f"{s.qualified_name}."
                children = [
                    other.line_range
                    for other in symbols
                    if other.qualified_name.startswith(prefix)
                    and self._paths_match(other.file_path, s.file_path, self._root_path)
                    and other.symbol_type in (SymbolType.METHOD, SymbolType.CLASS)
                ]
                class_child_spans[s.qualified_name] = children

        def _in_child_span(line: int, child_spans: List[Tuple[int, int]]) -> bool:
            return any(cs <= line <= ce for cs, ce in child_spans)

        for symbol in symbols:
            is_affected = False
            sym_start, sym_end = symbol.line_range
            child_spans = (
                class_child_spans.get(symbol.qualified_name, [])
                if symbol.symbol_type == SymbolType.CLASS
                else []
            )
            for hunk in diff_hunks:
                # Pure rename hunks (no text changes) must not mark unchanged moved symbols affected (A-02a)
                if hunk.change_type == ChangeType.RENAMED and hunk.new_lines == 0 and not hunk.content:
                    continue

                # Compare exact normalized repository-relative POSIX paths (A-06b)
                if not self._paths_match(symbol.file_path, hunk.file_path, self._root_path):
                    continue

                added_lines, deletion_boundaries, has_evidence = self._extract_hunk_changes(hunk)

                if has_evidence:
                    # 1. Exact added-line intersection
                    for line in added_lines:
                        if sym_start <= line <= sym_end:
                            if child_spans and _in_child_span(line, child_spans):
                                continue
                            is_affected = True
                            break
                    if is_affected:
                        break

                    # 2. Deletion insertion-boundary intersection
                    for l_prev, l_next, is_indented in deletion_boundaries:
                        in_class_boundary = False
                        # Case A: Interior deletion (flanked by lines inside symbol)
                        if sym_start <= l_prev and l_next <= sym_end:
                            in_class_boundary = True
                        # Case B: Trailing deletion of indented body
                        elif l_prev == sym_end and is_indented:
                            in_class_boundary = True

                        if in_class_boundary:
                            if child_spans and any(
                                cs <= l_prev and l_next <= ce for cs, ce in child_spans
                            ):
                                continue
                            is_affected = True
                            break
                    if is_affected:
                        break
                else:
                    # 3. Fallback coarse bounding box for synthetic hunks without content
                    hunk_start = hunk.new_start
                    hunk_end = hunk.new_start + max(hunk.new_lines - 1, 0) if hunk.new_lines > 0 else hunk.new_start
                    if max(sym_start, hunk_start) <= min(sym_end, hunk_end):
                        is_affected = True
                        break

            if is_affected:
                # Create an updated SymbolContract preserving all fields with is_affected=True
                affected_symbols.append(
                    symbol.model_copy(update={"is_affected": True})
                )

        return affected_symbols

    @staticmethod
    def _paths_match(path1: Path, path2: Path, root_path: Optional[Path] = None) -> bool:
        """
        Determines whether two paths refer to the exact same normalized
        repository-relative file (A-06b). Does not match by basename or suffix.
        """
        return normalize_repo_rel_posix(path1, root_path) == normalize_repo_rel_posix(path2, root_path)
