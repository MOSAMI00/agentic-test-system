"""
Gate 2 Security Validator enforcing conservative static safety invariants.
Iteration 1.4 Component Architecture.
"""

import ast
from typing import List, Optional, Set, Tuple

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.staging import StagingValidationError, format_candidate_artifact
from agentic_test.validation.base import BaseValidator
from agentic_test.validation.models import ValidationResult


FORBIDDEN_MODULES: Set[str] = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "http",
    "urllib",
    "requests",
    "multiprocessing",
    "threading",
    "ctypes",
    "pty",
    "commands",
    "telnetlib",
    "ftplib",
    "poplib",
    "smtplib",
    "importlib",
    "builtins",
    "runpy",
    "code",
    "codeop",
    "webbrowser",
    "tempfile",
    "sqlite3",
    "shelve",
    "dbm",
    "mmap",
    "fcntl",
    "resource",
    "signal",
    "httpx",
    "aiohttp",
    "urllib3",
    "websockets",
}

FORBIDDEN_BUILTINS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "delattr",
}

FORBIDDEN_DIRECT_EXECUTION: Set[str] = {
    "system",
    "popen",
    "spawn",
    "fork",
    "execve",
    "execl",
    "execv",
}

SUBPROCESS_EXECUTION_METHODS: Set[str] = {
    "run",
    "call",
    "Popen",
    "check_call",
    "check_output",
}

FORBIDDEN_WRITE_METHODS: Set[str] = {
    "write_text",
    "write_bytes",
    "mkdir",
    "makedirs",
    "rmdir",
    "unlink",
    "chmod",
    "chown",
    "touch",
    "copyfile",
    "copy2",
    "copytree",
    "rmtree",
}

AMBIGUOUS_FS_METHODS: Set[str] = {
    "remove",
    "rename",
    "replace",
    "move",
    "truncate",
}

OPEN_MODULE_RECEIVERS: Set[str] = {
    "io",
    "codecs",
    "builtins",
    "__builtins__",
    "gzip",
    "bz2",
    "lzma",
}

BUILTIN_MODULE_RECEIVERS: Set[str] = {
    "builtins",
    "__builtins__",
}

PATH_MODULE_NAMES: Set[str] = {
    "os",
    "shutil",
    "pathlib",
}

PATH_CONSTRUCTOR_NAMES: Set[str] = {
    "Path",
    "PurePath",
}

PATH_TRANSFORM_METHODS: Set[str] = {
    "joinpath",
    "with_name",
    "with_suffix",
    "resolve",
    "absolute",
    "expanduser",
}

PATH_TRANSFORM_ATTRS: Set[str] = {
    "parent",
}

PATH_FACTORY_METHODS: Set[str] = {
    "cwd",
    "home",
}

PATH_ITERABLE_METHODS: Set[str] = {
    "iterdir",
    "glob",
    "rglob",
}

PATH_ITERABLE_WRAPPERS: Set[str] = {
    "list",
    "tuple",
    "set",
    "sorted",
    "reversed",
    "iter",
    "enumerate",
}

VALID_MODE_CHARS: Set[str] = {"r", "w", "a", "x", "b", "t", "U", "+"}
WRITE_MODE_CHARS: Set[str] = {"w", "a", "x", "+"}
FORBIDDEN_VALUE_NAMES: Set[str] = FORBIDDEN_BUILTINS | {"open"}


def _is_path_annotation(annotation: Optional[ast.expr], path_module_aliases: Set[str], path_ctor_aliases: Set[str]) -> bool:
    """Returns True when an AST type annotation references Path or pathlib.Path."""
    if annotation is None:
        return False
    if isinstance(annotation, ast.Name):
        return annotation.id in path_ctor_aliases or annotation.id in PATH_CONSTRUCTOR_NAMES
    if isinstance(annotation, ast.Attribute):
        return (
            annotation.attr in PATH_CONSTRUCTOR_NAMES
            and isinstance(annotation.value, ast.Name)
            and (annotation.value.id == "pathlib" or annotation.value.id in path_module_aliases)
        )
    if isinstance(annotation, ast.Subscript):
        return _is_path_annotation(annotation.slice, path_module_aliases, path_ctor_aliases)
    if isinstance(annotation, ast.Tuple):
        return any(_is_path_annotation(elt, path_module_aliases, path_ctor_aliases) for elt in annotation.elts)
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _is_path_annotation(annotation.left, path_module_aliases, path_ctor_aliases) or _is_path_annotation(
            annotation.right, path_module_aliases, path_ctor_aliases
        )
    return False


class _SecurityASTVisitor(ast.NodeVisitor):
    """
    AST visitor detecting security violations and statically recognizable filesystem writes.
    """

    def __init__(self, tree: ast.Module) -> None:
        self.violations: List[str] = []
        self._subprocess_symbols: Set[str] = set()
        self._open_module_aliases: Set[str] = set(OPEN_MODULE_RECEIVERS)
        self._builtins_aliases: Set[str] = set(BUILTIN_MODULE_RECEIVERS)
        self._path_module_aliases: Set[str] = set(PATH_MODULE_NAMES)
        self._path_ctor_aliases: Set[str] = set(PATH_CONSTRUCTOR_NAMES)
        self._path_like_vars: Set[str] = {"tmp_path", "tmp_path_factory"}
        self._checked_call_funcs: Set[int] = set()
        self._collect_symbols_and_paths(tree)

    def _collect_symbols_and_paths(self, tree: ast.Module) -> None:
        """Collects import aliases, path-typed parameters, and propagates path-like assignments to a fixpoint."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local_name = alias.asname or alias.name
                    root_mod = alias.name.split(".")[0]
                    if alias.name == "subprocess":
                        self._subprocess_symbols.add(local_name)
                    if alias.name in OPEN_MODULE_RECEIVERS or root_mod in OPEN_MODULE_RECEIVERS:
                        self._open_module_aliases.add(local_name)
                    if alias.name in BUILTIN_MODULE_RECEIVERS:
                        self._builtins_aliases.add(local_name)
                    if alias.name in PATH_MODULE_NAMES:
                        self._path_module_aliases.add(local_name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod == "subprocess":
                    for alias in node.names:
                        self._subprocess_symbols.add(alias.asname or alias.name)
                if root_mod == "pathlib":
                    for alias in node.names:
                        if alias.name in PATH_CONSTRUCTOR_NAMES:
                            self._path_ctor_aliases.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                for arg in all_args:
                    if arg.arg in ("tmp_path", "tmp_path_factory") or _is_path_annotation(
                        arg.annotation, self._path_module_aliases, self._path_ctor_aliases
                    ):
                        self._path_like_vars.add(arg.arg)

        path_assigns: List[Tuple[ast.expr, ast.expr]] = []
        iter_bindings: List[Tuple[ast.expr, ast.expr]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    path_assigns.append((target, node.value))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                path_assigns.append((node.target, node.value))
            elif isinstance(node, ast.NamedExpr):
                path_assigns.append((node.target, node.value))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        path_assigns.append((item.optional_vars, item.context_expr))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                iter_bindings.append((node.target, node.iter))
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                for gen in node.generators:
                    iter_bindings.append((gen.target, gen.iter))

        changed = True
        while changed:
            changed = False
            for target_expr, value_expr in path_assigns:
                if self._propagate_path_target(target_expr, value_expr):
                    changed = True
            for target_expr, iter_expr in iter_bindings:
                if self._propagate_iter_target(target_expr, iter_expr):
                    changed = True

    def _add_path_var(self, name: str) -> bool:
        if name not in self._path_like_vars:
            self._path_like_vars.add(name)
            return True
        return False

    def _extract_target_names(self, target: ast.expr) -> List[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            names: List[str] = []
            for elt in target.elts:
                names.extend(self._extract_target_names(elt))
            return names
        return []

    def _propagate_path_target(self, target: ast.expr, value: ast.expr) -> bool:
        changed = False
        if isinstance(target, ast.Name):
            if self._is_path_like_expr(value):
                changed = self._add_path_var(target.id) or changed
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
                for tgt_elt, val_elt in zip(target.elts, value.elts):
                    changed = self._propagate_path_target(tgt_elt, val_elt) or changed
            elif self._is_path_like_expr(value):
                for name in self._extract_target_names(target):
                    changed = self._add_path_var(name) or changed
        return changed

    def _propagate_iter_target(self, target: ast.expr, iter_expr: ast.expr) -> bool:
        if isinstance(iter_expr, ast.Call) and isinstance(iter_expr.func, ast.Name) and iter_expr.func.id == "enumerate":
            if (
                iter_expr.args
                and self._is_path_iterable_expr(iter_expr.args[0])
                and isinstance(target, (ast.Tuple, ast.List))
                and len(target.elts) >= 2
            ):
                changed = False
                for name in self._extract_target_names(target.elts[1]):
                    changed = self._add_path_var(name) or changed
                return changed
            return False
        if self._is_path_iterable_expr(iter_expr):
            changed = False
            for name in self._extract_target_names(target):
                changed = self._add_path_var(name) or changed
            return changed
        return False

    def _is_path_ctor_expr(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self._path_ctor_aliases
        if isinstance(node, ast.Attribute):
            return (
                node.attr in PATH_CONSTRUCTOR_NAMES
                and isinstance(node.value, ast.Name)
                and node.value.id in self._path_module_aliases
            )
        return False

    def _is_path_iterable_expr(self, node: ast.expr) -> bool:
        """Returns True when an expression yields path-like items (iterdir/glob/rglob or wrappers)."""
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in PATH_ITERABLE_METHODS
                and self._is_path_like_expr(node.func.value)
            ):
                return True
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in PATH_ITERABLE_WRAPPERS
                and node.args
                and self._is_path_iterable_expr(node.args[0])
            ):
                return True
        return False

    def _is_path_like_expr(self, node: ast.expr) -> bool:
        """Determines whether an expression statically evaluates to a path-like or OS/path receiver."""
        if isinstance(node, ast.Name):
            return (
                node.id in self._path_like_vars
                or node.id in self._path_module_aliases
                or node.id in self._path_ctor_aliases
            )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return self._is_path_like_expr(node.left)
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "parents"
                and self._is_path_like_expr(node.value.value)
            ):
                return True
            if self._is_path_iterable_expr(node.value):
                # Indexing enumerate(path_iter) yields (int, path) tuple rather than a bare path.
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "enumerate"
                ):
                    return False
                return True
            return False
        if isinstance(node, ast.Attribute):
            if node.attr in PATH_TRANSFORM_ATTRS and self._is_path_like_expr(node.value):
                return True
            if node.attr in PATH_CONSTRUCTOR_NAMES and isinstance(node.value, ast.Name):
                return node.value.id in self._path_module_aliases
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                return node.func.id in self._path_ctor_aliases
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in PATH_CONSTRUCTOR_NAMES and isinstance(node.func.value, ast.Name):
                    return node.func.value.id in self._path_module_aliases
                if attr in PATH_FACTORY_METHODS and self._is_path_ctor_expr(node.func.value):
                    return True
                if attr == "mktemp" and self._is_path_like_expr(node.func.value):
                    return True
                if attr in PATH_TRANSFORM_METHODS and self._is_path_like_expr(node.func.value):
                    return True
        return False

    def _is_builtins_receiver(self, node: ast.expr) -> bool:
        """Returns True if the receiver expression identifies builtins / __builtins__."""
        if isinstance(node, ast.Name):
            return node.id in self._builtins_aliases
        return False

    def _is_open_module_receiver(self, node: ast.expr) -> bool:
        """Returns True if the receiver expression identifies a stdlib module exposing module-form open()."""
        if isinstance(node, ast.Name):
            return node.id in self._open_module_aliases
        return False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if root_mod in FORBIDDEN_MODULES:
                self.violations.append(
                    f"Forbidden import '{alias.name}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_MODULES:
                self.violations.append(
                    f"Forbidden from-import '{node.module}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def _is_subprocess_receiver(self, node: ast.expr) -> bool:
        """Determines if the receiver expression statically identifies the subprocess module."""
        if isinstance(node, ast.Name):
            return node.id == "subprocess" or node.id in self._subprocess_symbols
        if isinstance(node, ast.Attribute):
            return node.attr == "subprocess" or self._is_subprocess_receiver(node.value)
        return False

    def visit_Call(self, node: ast.Call) -> None:
        # 1. Direct function call (e.g., eval(), exec(), open(), or imported subprocess call)
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in FORBIDDEN_BUILTINS:
                self._checked_call_funcs.add(id(node.func))
                self.violations.append(
                    f"Forbidden builtin call '{func_name}()' at line {node.lineno}"
                )
            elif func_name in FORBIDDEN_DIRECT_EXECUTION:
                self.violations.append(
                    f"Forbidden execution call '{func_name}()' at line {node.lineno}"
                )
            elif func_name in self._subprocess_symbols:
                self.violations.append(
                    f"Forbidden subprocess call '{func_name}()' at line {node.lineno}"
                )
            elif func_name == "open":
                self._checked_call_funcs.add(id(node.func))
                self._check_open_mode(node, is_module_form=True)

        # 2. Attribute / method call (e.g., path.write_text(), subprocess.run(), os.system())
        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            if attr_name in FORBIDDEN_WRITE_METHODS:
                self.violations.append(
                    f"Forbidden filesystem mutation '{attr_name}()' at line {node.lineno}"
                )
            elif attr_name in AMBIGUOUS_FS_METHODS and self._is_path_like_expr(node.func.value):
                self.violations.append(
                    f"Forbidden filesystem mutation '{attr_name}()' at line {node.lineno}"
                )
            elif attr_name in FORBIDDEN_DIRECT_EXECUTION:
                self.violations.append(
                    f"Forbidden execution call '{attr_name}()' at line {node.lineno}"
                )
            elif attr_name in SUBPROCESS_EXECUTION_METHODS and self._is_subprocess_receiver(node.func.value):
                self.violations.append(
                    f"Forbidden subprocess execution call '{attr_name}()' at line {node.lineno}"
                )
            elif attr_name in FORBIDDEN_BUILTINS and self._is_builtins_receiver(node.func.value):
                self._checked_call_funcs.add(id(node.func))
                self.violations.append(
                    f"Forbidden builtin call '{attr_name}()' at line {node.lineno}"
                )
            elif attr_name == "open":
                self._checked_call_funcs.add(id(node.func))
                self._check_open_mode(node, is_module_form=self._is_open_module_receiver(node.func.value))

        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if (
            isinstance(node.ctx, ast.Load)
            and id(node) not in self._checked_call_funcs
            and node.id in FORBIDDEN_VALUE_NAMES
        ):
            self.violations.append(
                f"Forbidden reference to '{node.id}' at line {node.lineno}"
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            isinstance(node.ctx, ast.Load)
            and id(node) not in self._checked_call_funcs
            and self._is_builtins_receiver(node.value)
            and node.attr in FORBIDDEN_VALUE_NAMES
        ):
            self.violations.append(
                f"Forbidden reference to '{node.attr}' on builtins at line {node.lineno}"
            )
        self.generic_visit(node)

    def _check_mode_expr(self, arg: ast.expr, lineno: int) -> None:
        """Validates a single open() mode argument AST expression."""
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            mode_val = arg.value
            if all(ch in VALID_MODE_CHARS for ch in mode_val) and any(
                ch in WRITE_MODE_CHARS for ch in mode_val
            ):
                self.violations.append(
                    f"Forbidden filesystem write mode '{mode_val}' in open() at line {lineno}"
                )
        else:
            self.violations.append(
                f"Dynamic or non-constant open mode at line {lineno} cannot be verified safe"
            )

    def _check_open_mode(self, node: ast.Call, is_module_form: bool) -> None:
        """Inspects open() call to reject unpacking, dynamic modes, and write/append/mutate modes."""
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                self.violations.append(
                    f"Starred argument unpacking in open() at line {node.lineno} cannot be verified safe"
                )
                return

        for kw in node.keywords:
            if kw.arg is None:
                self.violations.append(
                    f"Keyword argument unpacking in open() at line {node.lineno} cannot be verified safe"
                )
                return

        if is_module_form:
            if len(node.args) >= 2:
                self._check_mode_expr(node.args[1], node.lineno)
        else:
            if len(node.args) >= 1:
                self._check_mode_expr(node.args[0], node.lineno)
            if len(node.args) >= 2:
                arg1 = node.args[1]
                # Path.open(mode, buffering): allow integer buffering literals (e.g. -1),
                # but still reject non-integer second positional arguments (e.g. 'w').
                is_int_buffering = (
                    isinstance(arg1, ast.Constant)
                    and isinstance(arg1.value, int)
                    and not isinstance(arg1.value, bool)
                ) or (
                    isinstance(arg1, ast.UnaryOp)
                    and isinstance(arg1.op, (ast.USub, ast.UAdd))
                    and isinstance(arg1.operand, ast.Constant)
                    and isinstance(arg1.operand.value, int)
                    and not isinstance(arg1.operand.value, bool)
                )
                if not is_int_buffering:
                    self._check_mode_expr(arg1, node.lineno)

        for kw in node.keywords:
            if kw.arg == "mode":
                self._check_mode_expr(kw.value, node.lineno)


class SecurityValidator(BaseValidator):
    """
    Gate 2: Static security validator inspecting AST for forbidden operations.
    Enforces zero untrusted execution (INV-01) and rejects all statically recognizable
    filesystem writes (no exceptions for tmp_path or tempfile fixtures; OD-VA-02 = A).

    Known static limitations:
    - Ambiguous method names (remove, rename, replace, move, truncate) are allowed on
      unknown receivers that cannot be statically traced as path-like or OS/path modules.
      Traced path-like sources include ``os``/``shutil``/``pathlib`` (and aliases),
      ``Path``/``PurePath`` (and aliases), ``Path.cwd()``/``Path.home()``, ``tmp_path`` /
      ``tmp_path_factory`` and ``Path``-annotated parameters, ``mktemp(...)``, ``/``
      joining, ``.parent``, ``.parents[...]``, ``.joinpath``/``.with_name``/
      ``.with_suffix``/``.resolve``/``.absolute``/``.expanduser``, ``.iterdir()`` /
      ``.glob(...)`` / ``.rglob(...)`` iteration targets (``for``/``async for`` and
      comprehensions), ``with``/``async with`` ``as`` targets, walrus (``:=``), and
      tuple/list unpacking assignments propagated to a fixpoint within the module.
    - Names imported from other modules that shadow builtins (e.g., ``from re import compile``)
      are out of scope for attribute/alias tracking.
    - Function return values are intentionally untraced (no interprocedural return-type
      inference); container sandboxing remains the authoritative runtime boundary.
    - ``list``, ``tuple``, ``set``, ``sorted``, ``reversed``, ``iter``, and ``enumerate``
      wrappers around path-iterables (and non-``enumerate`` subscripts of them) are traced.
    """

    @property
    def gate_name(self) -> str:
        return "GATE_2_SECURITY"

    def validate(self, candidate: TestCandidate) -> ValidationResult:
        """
        Assembles candidate source via ``format_candidate_artifact``, parses with
        ``ast.parse``, and visits AST nodes to detect security and write violations.
        """
        try:
            combined_source = format_candidate_artifact(candidate)
        except StagingValidationError as err:
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=f"Invalid candidate source: {err}",
                diagnostics=(str(err),),
            )

        try:
            tree = ast.parse(combined_source)
        except SyntaxError as err:
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SYNTAX,
                gate=self.gate_name,
                passed=False,
                error_message=f"Cannot perform security analysis due to syntax error: {err}",
                diagnostics=(str(err),),
            )

        visitor = _SecurityASTVisitor(tree)
        visitor.visit(tree)

        if visitor.violations:
            return ValidationResult(
                candidate_id=candidate.candidate_id,
                status=ValidationStatus.REJECTED_SECURITY,
                gate=self.gate_name,
                passed=False,
                error_message=f"Security policy violation: {visitor.violations[0]}",
                diagnostics=tuple(visitor.violations),
            )

        return ValidationResult(
            candidate_id=candidate.candidate_id,
            status=ValidationStatus.PASSED,
            gate=self.gate_name,
            passed=True,
        )
