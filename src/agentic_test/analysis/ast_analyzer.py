"""
PythonASTAnalyzer: Concrete implementation of CodeAnalyzer protocol using Python standard library ast.
Stage 3 Section 4.4.4.1 & Listing 4.1.
Enforces INV-01 and INV-02: Zero target application code execution during parsing.
"""

import ast
from pathlib import Path
import posixpath
from typing import List, Optional, Set, Tuple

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


def _format_signature(node: ast.AST) -> str:
    """Reconstructs the function/method signature string from an AST node."""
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

    return f"{prefix}{name}({args_str}){return_annot}"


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

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_qualname = f"{module_name}.{node.name}" if module_name else node.name
                line_range = (node.lineno, getattr(node, "end_lineno", node.lineno))
                sig = _format_signature(node)
                doc = ast.get_docstring(node)
                symbols.append(
                    SymbolContract(
                        qualified_name=func_qualname,
                        symbol_type=SymbolType.FUNCTION,
                        file_path=file_path,
                        line_range=line_range,
                        signature=sig,
                        docstring=doc,
                        is_affected=False,
                    )
                )

            elif isinstance(node, ast.ClassDef):
                cls_qualname = f"{module_name}.{node.name}" if module_name else node.name
                cls_line_range = (node.lineno, getattr(node, "end_lineno", node.lineno))
                cls_doc = ast.get_docstring(node)

                # Class contract
                symbols.append(
                    SymbolContract(
                        qualified_name=cls_qualname,
                        symbol_type=SymbolType.CLASS,
                        file_path=file_path,
                        line_range=cls_line_range,
                        signature=f"class {node.name}",
                        docstring=cls_doc,
                        is_affected=False,
                    )
                )

                # Methods inside class
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        method_qualname = f"{cls_qualname}.{item.name}"
                        method_line_range = (item.lineno, getattr(item, "end_lineno", item.lineno))
                        method_sig = _format_signature(item)
                        method_doc = ast.get_docstring(item)
                        symbols.append(
                            SymbolContract(
                                qualified_name=method_qualname,
                                symbol_type=SymbolType.METHOD,
                                file_path=file_path,
                                line_range=method_line_range,
                                signature=method_sig,
                                docstring=method_doc,
                                is_affected=False,
                            )
                        )

        return symbols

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

        for symbol in symbols:
            is_affected = False
            sym_start, sym_end = symbol.line_range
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
                    if any(sym_start <= line <= sym_end for line in added_lines):
                        is_affected = True
                        break

                    # 2. Deletion insertion-boundary intersection
                    for l_prev, l_next, is_indented in deletion_boundaries:
                        # Case A: Interior deletion (flanked by lines inside symbol)
                        if sym_start <= l_prev and l_next <= sym_end:
                            is_affected = True
                            break
                        # Case B: Trailing deletion of indented body
                        if l_prev == sym_end and is_indented:
                            is_affected = True
                            break
                else:
                    # 3. Fallback coarse bounding box for synthetic hunks without content
                    hunk_start = hunk.new_start
                    hunk_end = hunk.new_start + max(hunk.new_lines - 1, 0) if hunk.new_lines > 0 else hunk.new_start
                    if max(sym_start, hunk_start) <= min(sym_end, hunk_end):
                        is_affected = True
                        break

            if is_affected:
                # Create an updated SymbolContract with is_affected=True
                affected_symbols.append(
                    SymbolContract(
                        qualified_name=symbol.qualified_name,
                        symbol_type=symbol.symbol_type,
                        file_path=symbol.file_path,
                        line_range=symbol.line_range,
                        signature=symbol.signature,
                        docstring=symbol.docstring,
                        dependencies=symbol.dependencies,
                        is_affected=True,
                    )
                )

        return affected_symbols

    @staticmethod
    def _paths_match(path1: Path, path2: Path, root_path: Optional[Path] = None) -> bool:
        """
        Determines whether two paths refer to the exact same normalized
        repository-relative file (A-06b). Does not match by basename or suffix.
        """
        return normalize_repo_rel_posix(path1, root_path) == normalize_repo_rel_posix(path2, root_path)
