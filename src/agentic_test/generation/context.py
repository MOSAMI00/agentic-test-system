"""
Context assembly and prompt preparation for cognitive test generation.
Iteration 1.4 Component Architecture.
"""

import ast
import keyword
import posixpath
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
from pydantic import BaseModel, ConfigDict, Field

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    FixtureSummary,
    SymbolContract,
    SymbolType,
    TestConventions,
)
from agentic_test.core.paths import is_safe_repo_file, read_python_source
from agentic_test.core.protocols.llm import LLMService
from agentic_test.generation.exceptions import ContextBudgetExceededError


DEFAULT_MAX_TOKEN_BUDGET: int = 4000
MAX_PROMPT_FIXTURES: int = 15
_MAX_MODULE_IMPORTS_COUNT: int = 40
_MAX_MODULE_IMPORTS_CHARS: int = 1200
_MAX_CLASS_CONTEXT_CHARS: int = 600

SYSTEM_INSTRUCTION: str = (
    "You are an expert Python test engineer generating robust, isolated pytest unit tests. "
    "Adhere strictly to standard pytest conventions and follow the repository mocking style guidance provided in the prompt (or in-memory fixtures). "
    "Each item in 'imports' must be a valid, complete Python import statement starting with 'import ' or 'from '. "
    "Never generate direct filesystem write operations, shell commands, or network calls. "
    "Do not import os, sys, or subprocess, do not write files, and do not use the network; use in-memory fakes. "
    "Output must conform strictly to the required structured schema."
)

# Secret redaction rules (linear-time, non-backtracking, LHS-preserving)
_PEM_BEGIN_PREFIX = "-----BEGIN "
_PEM_BEGIN_SUFFIX = "PRIVATE KEY-----"
_PEM_END_PREFIX = "-----END "
_PEM_END_SUFFIX = "PRIVATE KEY-----"


def _mask_pem_blocks(text: str) -> str:
    """Single-pass O(n) PEM private key block redactor; masks unterminated BEGIN to EOF."""
    if _PEM_BEGIN_PREFIX not in text:
        return text
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        b_start = text.find(_PEM_BEGIN_PREFIX, pos)
        if b_start == -1:
            out.append(text[pos:])
            break
        b_end = text.find(_PEM_BEGIN_SUFFIX, b_start + len(_PEM_BEGIN_PREFIX))
        if b_end == -1:
            out.append(text[pos:])
            break
        # Validate header contains only uppercase ASCII, digits, or spaces
        header_mid = text[b_start + len(_PEM_BEGIN_PREFIX) : b_end]
        if not all(ch.isdigit() or ch == " " or ("A" <= ch <= "Z") for ch in header_mid):
            out.append(text[pos : b_start + len(_PEM_BEGIN_PREFIX)])
            pos = b_start + len(_PEM_BEGIN_PREFIX)
            continue
        out.append(text[pos:b_start])
        out.append("[REDACTED_SECRET]")
        after_header = b_end + len(_PEM_BEGIN_SUFFIX)
        e_start = text.find(_PEM_END_PREFIX, after_header)
        if e_start == -1:
            # Unterminated PEM block: mask from BEGIN to end of input and stop.
            pos = n
            break
        e_end = text.find(_PEM_END_SUFFIX, e_start + len(_PEM_END_PREFIX))
        if e_end == -1:
            pos = n
            break
        end_mid = text[e_start + len(_PEM_END_PREFIX) : e_end]
        if not all(ch.isdigit() or ch == " " or ("A" <= ch <= "Z") for ch in end_mid):
            pos = n
            break
        pos = e_end + len(_PEM_END_SUFFIX)
    return "".join(out)


_SECRET_RULES: List[Tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]{0,15}://[^:/\s@]{1,256}:)([^@/\s]{1,256})(@)"),
        r"\1[REDACTED_SECRET]\3",
    ),  # Credentialed URL (password/token only; bounded, excludes /, @, whitespace)
    (re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b"), "[REDACTED_SECRET]"),  # AWS key ID
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "[REDACTED_SECRET]"),  # Google API key
    (re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}\b"), "[REDACTED_SECRET]"),  # Modern GitHub PAT
    (re.compile(r"\bgh[pousr]_[0-9A-Za-z]{36,}\b"), "[REDACTED_SECRET]"),  # Classic GitHub token
    (re.compile(r"\bsk-ant-[0-9A-Za-z_\-]{10,}\b"), "[REDACTED_SECRET]"),  # Anthropic API key
    (re.compile(r"\bsk-or-v1-[0-9A-Za-z_\-]{10,}\b"), "[REDACTED_SECRET]"),  # OpenRouter API key
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_SECRET]"),  # OpenAI / sk- key
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"), "[REDACTED_SECRET]"),  # Slack token
    (re.compile(r"(?i)\bbearer\s+[0-9A-Za-z_\-\.]{20,}"), "[REDACTED_SECRET]"),  # Bearer token
    (
        re.compile(
            r"""(?i)((?:['"]?(?:api[_-]?key|secret|password|access[_-]?token|auth[_-]?token)['"]?)\s*[:=]\s*['"])([^'"\n]{8,})(['"])"""
        ),
        r"\1[REDACTED_SECRET]\3",
    ),  # Assignment / dict-key secret (preserves LHS)
]

# Backward-compatible pattern list view
SECRET_PATTERNS: List[re.Pattern[str]] = [pattern for pattern, _ in _SECRET_RULES]


def mask_secrets(text: str) -> str:
    """
    Sanitizes string by replacing detected secret values with [REDACTED_SECRET]
    while preserving assignment targets and non-secret URL components.
    """
    sanitized = _mask_pem_blocks(text)
    for pattern, replacement in _SECRET_RULES:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class GenerationContext(BaseModel):
    """
    Structured context package prepared for cognitive model test synthesis.
    """
    model_config = ConfigDict(frozen=True)

    target_symbol: SymbolContract
    diff_content: str
    source_code: str
    dependencies: Tuple[str, ...] = Field(default_factory=tuple)
    existing_test_samples: Tuple[str, ...] = Field(default_factory=tuple)
    fixture_signatures: Tuple[str, ...] = Field(default_factory=tuple)
    mocking_style: Optional[str] = None
    module_imports: Tuple[str, ...] = Field(default_factory=tuple)
    enclosing_class_context: Optional[str] = None
    canonical_import_hint: Optional[str] = None
    token_count: int = 0


class ContextAssembler:
    """
    Assembles, sanitizes, and prunes context for cognitive test generation.
    Enforces a strict token ceiling with 3-tier progressive pruning.
    """

    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        max_token_budget: int = DEFAULT_MAX_TOKEN_BUDGET,
    ) -> None:
        if isinstance(max_token_budget, bool) or not isinstance(max_token_budget, int):
            raise TypeError(
                f"max_token_budget must be a positive int (not bool), got {type(max_token_budget).__name__}."
            )
        if max_token_budget <= 0:
            raise ValueError(f"max_token_budget must be > 0, got {max_token_budget}.")
        self._llm_service = llm_service
        self._max_token_budget = max_token_budget

    @property
    def max_token_budget(self) -> int:
        return self._max_token_budget

    def estimate_tokens(self, text: str) -> int:
        """Estimates token count via LLMService or conservative heuristic."""
        if self._llm_service is not None:
            return self._llm_service.estimate_tokens(text)
        # Fallback offline heuristic: 1 token ~= 4 characters
        return max(1, len(text) // 4)

    def assemble(
        self,
        target_symbol: SymbolContract,
        repo_root: Optional[Path] = None,
        diff_hunks: Sequence[DiffHunk] = (),
        existing_test_samples: Sequence[str] = (),
        source_code_override: Optional[str] = None,
        test_conventions: Optional[TestConventions] = None,
        test_file_path: Optional[Path] = None,
        source_roots: Sequence[Path] = (),
    ) -> GenerationContext:
        """
        Assembles, sanitizes, and validates context for the given target symbol.
        Applies 3-tier pruning if token budget is exceeded.
        """
        # 1. Resolve source code (single confined read when repo_root is provided; GE-12)
        module_source = self._read_module_source(target_symbol, repo_root)
        if source_code_override is not None:
            raw_source = source_code_override
        elif module_source is not None:
            raw_source = self._slice_symbol_source(module_source, target_symbol)
        else:
            raw_source = self._fallback_symbol_source(target_symbol)

        raw_imports: Tuple[str, ...] = ()
        raw_class_ctx: Optional[str] = None
        if module_source is not None:
            raw_imports, raw_class_ctx = self._extract_ast_context(module_source, target_symbol)

        raw_import_hint = self._build_canonical_import_hint(
            target_symbol, repo_root, source_roots=source_roots
        )

        # 2. Extract and format diff content relevant to target symbol
        diff_text = self._format_diff_content(target_symbol, diff_hunks, repo_root=repo_root)

        # 3. Apply secret masking to all ingested text
        source_code = mask_secrets(raw_source)
        diff_content = mask_secrets(diff_text)
        dependencies = tuple(mask_secrets(d) for d in target_symbol.dependencies)
        test_samples = tuple(mask_secrets(s) for s in existing_test_samples)
        module_imports = tuple(mask_secrets(imp) for imp in raw_imports)
        enclosing_class_context = mask_secrets(raw_class_ctx) if raw_class_ctx else None
        canonical_import_hint = mask_secrets(raw_import_hint) if raw_import_hint else None
        fixture_signatures, mocking_style = self._prepare_conventions(
            test_conventions=test_conventions,
            test_file_path=test_file_path,
        )

        # 4. Multi-tier progressive pruning against token budget
        return self._prune_and_package(
            target_symbol=target_symbol,
            diff_content=diff_content,
            source_code=source_code,
            dependencies=dependencies,
            test_samples=test_samples,
            fixture_signatures=fixture_signatures,
            mocking_style=mocking_style,
            module_imports=module_imports,
            enclosing_class_context=enclosing_class_context,
            canonical_import_hint=canonical_import_hint,
        )

    @staticmethod
    def _is_fixture_visible(fixture: FixtureSummary, candidate_test_path: Optional[Path]) -> bool:
        """True when fixture's conftest.py directory is at root or an ancestor of candidate_test_path."""
        src_parent = posixpath.normpath(fixture.source_file.parent.as_posix().replace("\\", "/")).strip("/")
        if src_parent in ("", "."):
            return True
        if candidate_test_path is None:
            return True
        cand_parent = posixpath.normpath(candidate_test_path.parent.as_posix().replace("\\", "/")).strip("/")
        if cand_parent in ("", "."):
            return False
        return cand_parent == src_parent or cand_parent.startswith(f"{src_parent}/")

    @classmethod
    def _prepare_conventions(
        cls,
        test_conventions: Optional[TestConventions],
        test_file_path: Optional[Path],
    ) -> Tuple[Tuple[str, ...], Optional[str]]:
        if test_conventions is None:
            return (), "unittest.mock"
        visible: List[str] = []
        for fix in test_conventions.available_fixtures:
            if not cls._is_fixture_visible(fix, test_file_path):
                continue
            params_str = ", ".join(fix.params)
            ret_str = f" -> {fix.return_annotation}" if fix.return_annotation else ""
            doc_str = f"  # {fix.docstring_summary}" if fix.docstring_summary else ""
            line = f"{fix.name}({params_str}){ret_str} [scope={fix.scope}]{doc_str}"
            visible.append(mask_secrets(line))
            if len(visible) >= MAX_PROMPT_FIXTURES:
                break
        return tuple(visible), test_conventions.mocking_style

    @staticmethod
    def _format_mocking_guidance(mocking_style: Optional[str]) -> Optional[str]:
        if mocking_style is None:
            return None
        if mocking_style == "pytest-mock":
            style_hint = "Repository mocking style: pytest-mock (prefer the `mocker` fixture)."
        elif mocking_style == "monkeypatch":
            style_hint = "Repository mocking style: pytest `monkeypatch` fixture."
        elif mocking_style == "mixed":
            style_hint = (
                "Repository mocking style: mixed (unittest.mock / pytest-mock / monkeypatch; "
                "match local test conventions)."
            )
        else:
            style_hint = "Repository mocking style: unittest.mock (prefer unittest.mock.patch/MagicMock)."
        return (
            f"{style_hint} Security Gate-2 constraint: never generate direct filesystem writes "
            "(including tmp_path.write_text), shell execution, or network calls."
        )

    @staticmethod
    def _fallback_symbol_source(target_symbol: SymbolContract) -> str:
        """Builds fallback stub from signature + docstring when disk read is unavailable."""
        doc = f'    """{target_symbol.docstring}"""\n' if target_symbol.docstring else ""
        return f"{target_symbol.signature}:\n{doc}    ..."

    @staticmethod
    def _slice_symbol_source(module_source: str, target_symbol: SymbolContract) -> str:
        """Slices 1-indexed [start, end] lines for target_symbol from module_source."""
        lines = module_source.splitlines()
        start, end = target_symbol.line_range
        return "\n".join(lines[max(0, start - 1) : end])

    def _read_module_source(
        self, target_symbol: SymbolContract, repo_root: Optional[Path]
    ) -> Optional[str]:
        """Reads target module source if repo_root is provided and passes confinement (GE-12)."""
        if repo_root is None:
            return None

        if not target_symbol.file_path.is_absolute():
            full_path = repo_root / target_symbol.file_path
        else:
            full_path = target_symbol.file_path

        if is_safe_repo_file(repo_root, full_path):
            try:
                return read_python_source(full_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError):
                return None
        return None

    def _extract_symbol_source(
        self, target_symbol: SymbolContract, repo_root: Optional[Path]
    ) -> str:
        """Reads target symbol source lines from disk if available, else signature."""
        module_source = self._read_module_source(target_symbol, repo_root)
        if module_source is not None:
            return self._slice_symbol_source(module_source, target_symbol)
        return self._fallback_symbol_source(target_symbol)

    @staticmethod
    def _format_init_signature(init_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        """Formats only the def __init__(...) signature line without the body."""
        prefix = "async def" if isinstance(init_node, ast.AsyncFunctionDef) else "def"
        args_src = ast.unparse(init_node.args)
        ret_src = f" -> {ast.unparse(init_node.returns)}" if init_node.returns is not None else ""
        return f"    {prefix} {init_node.name}({args_src}){ret_src}:"

    @classmethod
    def _extract_ast_context(
        cls,
        module_source: str,
        target_symbol: SymbolContract,
    ) -> Tuple[Tuple[str, ...], Optional[str]]:
        """Statically extracts bounded top-level imports and enclosing class header/__init__."""
        try:
            tree = ast.parse(module_source)
        except SyntaxError:
            return (), None

        # 1. Top-level imports in source order, deduplicated and bounded
        seen: Set[str] = set()
        imports: List[str] = []
        total_chars = 0
        for node in tree.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            stmt = ast.unparse(node).strip()
            if not stmt or stmt in seen:
                continue
            if len(imports) >= _MAX_MODULE_IMPORTS_COUNT:
                break
            next_len = total_chars + len(stmt) + (1 if imports else 0)
            if next_len > _MAX_MODULE_IMPORTS_CHARS:
                break
            seen.add(stmt)
            imports.append(stmt)
            total_chars = next_len

        # 2. Enclosing class header + __init__ signature (strictly for METHOD targets)
        class_ctx: Optional[str] = None
        if target_symbol.symbol_type == SymbolType.METHOD:
            target_line = target_symbol.line_range[0]
            enclosing: Optional[ast.ClassDef] = None
            for walk_node in ast.walk(tree):
                if isinstance(walk_node, ast.ClassDef):
                    end_line = walk_node.end_lineno if walk_node.end_lineno is not None else walk_node.lineno
                    if walk_node.lineno <= target_line <= end_line:
                        if enclosing is None or walk_node.lineno >= enclosing.lineno:
                            enclosing = walk_node
            if enclosing is not None:
                if enclosing.bases:
                    bases_str = ", ".join(ast.unparse(b) for b in enclosing.bases)
                    header = f"class {enclosing.name}({bases_str}):"
                else:
                    header = f"class {enclosing.name}:"
                lines = [header]
                for child in enclosing.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == "__init__":
                        lines.append(cls._format_init_signature(child))
                        lines.append("        ...")
                        break
                joined = "\n".join(lines)
                if len(joined) > _MAX_CLASS_CONTEXT_CHARS:
                    joined = joined[: _MAX_CLASS_CONTEXT_CHARS - 3].rstrip() + "..."
                class_ctx = joined

        return tuple(imports), class_ctx

    @classmethod
    def _build_canonical_import_hint(
        cls,
        target_symbol: SymbolContract,
        repo_root: Optional[Path],
        source_roots: Sequence[Path] = (),
    ) -> Optional[str]:
        """Builds a single deterministic Canonical Import hint for project-root imports."""
        rel_norm = cls._normalize_rel_posix(target_symbol.file_path, repo_root)
        if rel_norm is None:
            return None

        parts = rel_norm.split("/")
        matched_root = False
        sorted_roots = sorted(
            (
                [p for p in r.as_posix().replace("\\", "/").strip("/").split("/") if p and p != "."]
                for r in source_roots
            ),
            key=len,
            reverse=True,
        )
        for root_parts in sorted_roots:
            if root_parts and len(parts) > len(root_parts) and parts[: len(root_parts)] == root_parts:
                parts = parts[len(root_parts) :]
                matched_root = True
                break
        if not matched_root and len(parts) > 1 and parts[0] == "src":
            parts = parts[1:]
        if parts and parts[-1].endswith(".py"):
            parts[-1] = parts[-1][:-3]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts or not all(p.isidentifier() and not keyword.iskeyword(p) for p in parts):
            return None

        module_name = ".".join(parts)
        qname = target_symbol.qualified_name
        prefix = f"{module_name}."
        remainder = qname[len(prefix) :] if qname.startswith(prefix) else qname
        rem_parts = [p for p in remainder.split(".") if p]

        if not rem_parts or rem_parts == ["__init__"]:
            return f"Canonical Import: import {module_name}"

        import_name = rem_parts[0]
        if not import_name.isidentifier() or keyword.iskeyword(import_name):
            return None
        if import_name == module_name:
            return f"Canonical Import: import {module_name}"
        return f"Canonical Import: from {module_name} import {import_name}"

    @staticmethod
    def _normalize_rel_posix(path: Path, repo_root: Optional[Path] = None) -> Optional[str]:
        """
        Normalizes a path to canonical repository-relative POSIX form for exact
        diff-hunk matching (POSIX separators, no './' prefix, no '..').
        Returns None for paths that cannot be safely resolved relative to repo_root.
        """
        candidate = path
        if candidate.is_absolute():
            if repo_root is None:
                return None
            try:
                candidate = candidate.relative_to(repo_root)
            except ValueError:
                try:
                    candidate = candidate.resolve().relative_to(repo_root.resolve())
                except (ValueError, OSError):
                    return None
        raw = candidate.as_posix().replace("\\", "/")
        norm = posixpath.normpath(raw)
        if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
            return None
        return norm

    def _format_diff_content(
        self,
        target_symbol: SymbolContract,
        diff_hunks: Sequence[DiffHunk],
        repo_root: Optional[Path] = None,
    ) -> str:
        """Filters diff hunks matching target normalized repo-relative path (never basename alone)."""
        target_norm = self._normalize_rel_posix(target_symbol.file_path, repo_root)
        if target_norm is None:
            return "No diff hunks recorded."

        relevant_hunks: List[str] = []
        for hunk in diff_hunks:
            hunk_norm = self._normalize_rel_posix(hunk.file_path, repo_root)
            is_match = hunk_norm == target_norm
            if (
                not is_match
                and hunk.change_type == ChangeType.RENAMED
                and hunk.old_file_path is not None
            ):
                old_norm = self._normalize_rel_posix(hunk.old_file_path, repo_root)
                is_match = old_norm == target_norm
            if is_match:
                relevant_hunks.append(hunk.content)
        return "\n".join(relevant_hunks) if relevant_hunks else "No diff hunks recorded."

    def _prune_and_package(
        self,
        target_symbol: SymbolContract,
        diff_content: str,
        source_code: str,
        dependencies: Tuple[str, ...],
        test_samples: Tuple[str, ...],
        fixture_signatures: Tuple[str, ...] = (),
        mocking_style: Optional[str] = None,
        module_imports: Tuple[str, ...] = (),
        enclosing_class_context: Optional[str] = None,
        canonical_import_hint: Optional[str] = None,
    ) -> GenerationContext:
        """
        Applies deterministic progressive pruning:
        - Tier 1: Prune test samples, dependencies, fixture conventions, and mocking hint.
        - Tier 2a: Prune module_imports.
        - Tier 2b: Prune enclosing_class_context.
        - Tier 2c: Prune canonical_import_hint.
        - Tier 2d: Prune docstrings from source code.
        - Tier 3: Core invariant (target symbol source + diff content).
        Raises ContextBudgetExceededError if minimal core exceeds budget.
        """
        system_tokens = self.estimate_tokens(SYSTEM_INSTRUCTION)

        def _package(
            src: str,
            deps: Tuple[str, ...],
            samples: Tuple[str, ...],
            fixtures: Tuple[str, ...],
            style: Optional[str],
            mod_imps: Tuple[str, ...],
            cls_ctx: Optional[str],
            imp_hint: Optional[str],
        ) -> Optional[GenerationContext]:
            candidate_prompt = self._build_prompt_text(
                target_symbol,
                diff_content,
                src,
                deps,
                samples,
                fixtures,
                style,
                mod_imps,
                cls_ctx,
                imp_hint,
            )
            tokens = system_tokens + self.estimate_tokens(candidate_prompt)
            if tokens <= self._max_token_budget:
                return GenerationContext(
                    target_symbol=target_symbol,
                    diff_content=diff_content,
                    source_code=src,
                    dependencies=deps,
                    existing_test_samples=samples,
                    fixture_signatures=fixtures,
                    mocking_style=style,
                    module_imports=mod_imps,
                    enclosing_class_context=cls_ctx,
                    canonical_import_hint=imp_hint,
                    token_count=tokens,
                )
            return None

        # Baseline full candidate
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 1a: Drop existing test samples
        test_samples = ()
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 1b: Drop fixture signatures
        fixture_signatures = ()
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 1c: Drop dependencies
        dependencies = ()
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 1d: Drop mocking style guidance
        mocking_style = None
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 2a Pruning: Drop module imports
        module_imports = ()
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 2b Pruning: Drop enclosing class context
        enclosing_class_context = None
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 2c Pruning: Drop canonical import hint
        canonical_import_hint = None
        pkg = _package(
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 2d Pruning: Prune docstrings from source code
        source_code_no_docstrings = self._strip_docstrings(source_code)
        pkg = _package(
            source_code_no_docstrings,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        if pkg is not None:
            return pkg

        # Tier 3: Invariant Core Check
        minimal_prompt = self._build_prompt_text(
            target_symbol,
            diff_content,
            source_code_no_docstrings,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
            module_imports,
            enclosing_class_context,
            canonical_import_hint,
        )
        total_tokens = system_tokens + self.estimate_tokens(minimal_prompt)
        raise ContextBudgetExceededError(
            f"Context budget exceeded: minimal core requires {total_tokens} tokens, "
            f"exceeding ceiling of {self._max_token_budget}."
        )

    def _strip_docstrings(self, code: str) -> str:
        """Removes real AST docstring nodes (module/class/function); preserves code literals."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code

        # Compute line start character offsets (1-indexed lines -> 0-indexed offset)
        lines = code.splitlines(keepends=True)
        line_offsets: List[int] = [0]
        for line in lines:
            line_offsets.append(line_offsets[-1] + len(line))

        spans: List[Tuple[int, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.body:
                    continue
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                    and first.end_lineno is not None
                    and first.end_col_offset is not None
                ):
                    start_off = line_offsets[first.lineno - 1] + first.col_offset
                    end_off = line_offsets[first.end_lineno - 1] + first.end_col_offset
                    spans.append((start_off, end_off))

        if not spans:
            return code

        result = code
        for start_off, end_off in sorted(spans, key=lambda s: s[0], reverse=True):
            result = result[:start_off] + '"""[Docstring pruned]"""' + result[end_off:]
        return result

    def _build_prompt_text(
        self,
        target_symbol: SymbolContract,
        diff_content: str,
        source_code: str,
        dependencies: Tuple[str, ...],
        test_samples: Tuple[str, ...],
        fixture_signatures: Tuple[str, ...] = (),
        mocking_style: Optional[str] = None,
        module_imports: Tuple[str, ...] = (),
        enclosing_class_context: Optional[str] = None,
        canonical_import_hint: Optional[str] = None,
    ) -> str:
        """Constructs full prompt representation for token estimation."""
        parts = [
            f"Target Symbol: {target_symbol.qualified_name} ({target_symbol.symbol_type.value})",
            f"Signature: {mask_secrets(target_symbol.signature)}",
            f"Source File: {target_symbol.file_path}",
        ]
        if canonical_import_hint:
            parts.append(mask_secrets(canonical_import_hint))
        if module_imports:
            parts.append("Module Imports:\n" + "\n".join(module_imports))
        if enclosing_class_context:
            parts.append(f"Enclosing Class:\n{enclosing_class_context}")
        parts.extend([
            f"Source Code:\n{source_code}",
            f"Unified Diff:\n{diff_content}",
        ])
        if dependencies:
            parts.append(f"Dependencies:\n" + "\n".join(f"- {d}" for d in dependencies))
        mock_guidance = self._format_mocking_guidance(mocking_style)
        if mock_guidance:
            parts.append(mock_guidance)
        if fixture_signatures:
            parts.append(
                "Available Pytest Fixtures:\n" + "\n".join(f"- {f}" for f in fixture_signatures)
            )
        if test_samples:
            parts.append(f"Existing Test Samples:\n" + "\n---\n".join(test_samples))
        return "\n\n".join(parts)

    def format_prompt(self, context: GenerationContext) -> str:
        """Formats GenerationContext into the final prompt string for LLMService."""
        return self._build_prompt_text(
            context.target_symbol,
            context.diff_content,
            context.source_code,
            context.dependencies,
            context.existing_test_samples,
            context.fixture_signatures,
            context.mocking_style,
            context.module_imports,
            context.enclosing_class_context,
            context.canonical_import_hint,
        )
