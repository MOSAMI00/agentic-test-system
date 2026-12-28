"""
Context assembly and prompt preparation for cognitive test generation.
Iteration 1.4 Component Architecture.
"""

import posixpath
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from pydantic import BaseModel, ConfigDict, Field

from agentic_test.core.models import ChangeType, DiffHunk, FixtureSummary, SymbolContract, TestConventions
from agentic_test.core.paths import is_safe_repo_file, read_python_source
from agentic_test.core.protocols.llm import LLMService
from agentic_test.generation.exceptions import ContextBudgetExceededError


DEFAULT_MAX_TOKEN_BUDGET: int = 4000
MAX_PROMPT_FIXTURES: int = 15

SYSTEM_INSTRUCTION: str = (
    "You are an expert Python test engineer generating robust, isolated pytest unit tests. "
    "Adhere strictly to standard pytest conventions. Use unittest.mock or in-memory fixtures. "
    "Each item in 'imports' must be a valid, complete Python import statement starting with 'import ' or 'from '. "
    "Never generate direct filesystem write operations, shell commands, or network calls. "
    "Output must conform strictly to the required structured schema."
)

# Secret pattern regexes for sanitization
SECRET_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"sk-[a-zA-Z0-9_\-]{20,}"),  # OpenAI/API key pattern
    re.compile(r"ghp_[a-zA-Z0-9]{36,}"),  # GitHub personal access token
    re.compile(r"(?i)bearer\s+[a-zA-Z0-9_\-\.]{20,}"),  # Bearer token
    re.compile(r"(?i)(api[_-]?key|secret|password|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
]


def mask_secrets(text: str) -> str:
    """
    Sanitizes string by replacing detected secret patterns with [REDACTED_SECRET].
    """
    sanitized = text
    for pattern in SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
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
    ) -> GenerationContext:
        """
        Assembles, sanitizes, and validates context for the given target symbol.
        Applies 3-tier pruning if token budget is exceeded.
        """
        # 1. Resolve source code
        if source_code_override is not None:
            raw_source = source_code_override
        else:
            raw_source = self._extract_symbol_source(target_symbol, repo_root)

        # 2. Extract and format diff content relevant to target symbol
        diff_text = self._format_diff_content(target_symbol, diff_hunks, repo_root=repo_root)

        # 3. Apply secret masking to all ingested text
        source_code = mask_secrets(raw_source)
        diff_content = mask_secrets(diff_text)
        dependencies = tuple(mask_secrets(d) for d in target_symbol.dependencies)
        test_samples = tuple(mask_secrets(s) for s in existing_test_samples)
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
        )

    @staticmethod
    def _is_fixture_visible(fixture: FixtureSummary, candidate_test_path: Optional[Path]) -> bool:
        """True when fixture's conftest.py directory is at root or an ancestor of candidate_test_path."""
        src_parent = fixture.source_file.parent.as_posix().strip("/")
        if src_parent in ("", "."):
            return True
        if candidate_test_path is None:
            return True
        cand_parent = candidate_test_path.parent.as_posix().strip("/")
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
            return (), None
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

    def _extract_symbol_source(
        self, target_symbol: SymbolContract, repo_root: Optional[Path]
    ) -> str:
        """Reads target symbol source lines from disk if available, else signature."""
        # Fail closed when no explicit repo_root is provided (GE-12 / A-19a Option A).
        if repo_root is None:
            doc = f'    """{target_symbol.docstring}"""\n' if target_symbol.docstring else ""
            return f"{target_symbol.signature}:\n{doc}    ..."

        if not target_symbol.file_path.is_absolute():
            full_path = repo_root / target_symbol.file_path
        else:
            full_path = target_symbol.file_path

        if is_safe_repo_file(repo_root, full_path):
            try:
                lines = read_python_source(full_path).splitlines()
                start, end = target_symbol.line_range
                # line_range is 1-indexed [start, end]
                symbol_lines = lines[max(0, start - 1) : end]
                return "\n".join(symbol_lines)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError):
                pass

        # Fallback to signature + docstring
        doc = f'    """{target_symbol.docstring}"""\n' if target_symbol.docstring else ""
        return f"{target_symbol.signature}:\n{doc}    ..."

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
    ) -> GenerationContext:
        """
        Applies 3-tier pruning:
        - Tier 1: Prune test samples, dependencies, fixture conventions, and mocking hint.
        - Tier 2: Prune docstrings from source code.
        - Tier 3: Core invariant (target symbol source + diff content).
        Raises ContextBudgetExceededError if minimal core exceeds budget.
        """
        # Baseline full candidate
        candidate_prompt = self._build_prompt_text(
            target_symbol,
            diff_content,
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
        )
        total_tokens = self.estimate_tokens(candidate_prompt)

        if total_tokens <= self._max_token_budget:
            return GenerationContext(
                target_symbol=target_symbol,
                diff_content=diff_content,
                source_code=source_code,
                dependencies=dependencies,
                existing_test_samples=test_samples,
                fixture_signatures=fixture_signatures,
                mocking_style=mocking_style,
                token_count=total_tokens,
            )

        # Tier 1 Pruning: Drop test samples, dependencies, and test conventions
        dependencies = ()
        test_samples = ()
        fixture_signatures = ()
        mocking_style = None
        candidate_prompt = self._build_prompt_text(
            target_symbol,
            diff_content,
            source_code,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
        )
        total_tokens = self.estimate_tokens(candidate_prompt)

        if total_tokens <= self._max_token_budget:
            return GenerationContext(
                target_symbol=target_symbol,
                diff_content=diff_content,
                source_code=source_code,
                dependencies=dependencies,
                existing_test_samples=test_samples,
                fixture_signatures=fixture_signatures,
                mocking_style=mocking_style,
                token_count=total_tokens,
            )

        # Tier 2 Pruning: Prune docstrings from source code
        source_code_no_docstrings = self._strip_docstrings(source_code)
        candidate_prompt = self._build_prompt_text(
            target_symbol,
            diff_content,
            source_code_no_docstrings,
            dependencies,
            test_samples,
            fixture_signatures,
            mocking_style,
        )
        total_tokens = self.estimate_tokens(candidate_prompt)

        if total_tokens <= self._max_token_budget:
            return GenerationContext(
                target_symbol=target_symbol,
                diff_content=diff_content,
                source_code=source_code_no_docstrings,
                dependencies=dependencies,
                existing_test_samples=test_samples,
                fixture_signatures=fixture_signatures,
                mocking_style=mocking_style,
                token_count=total_tokens,
            )

        # Tier 3: Invariant Core Check
        # Even with minimal source and diff, the budget is exceeded
        raise ContextBudgetExceededError(
            f"Context budget exceeded: minimal core requires {total_tokens} tokens, "
            f"exceeding ceiling of {self._max_token_budget}."
        )

    def _strip_docstrings(self, code: str) -> str:
        """Removes triple-quoted docstrings from source code."""
        # Simple regex stripping for triple single and double quotes
        stripped = re.sub(r'"""[\s\S]*?"""', '"""[Docstring pruned]"""', code)
        stripped = re.sub(r"'''[\s\S]*?'''", "'''[Docstring pruned]'''", stripped)
        return stripped

    def _build_prompt_text(
        self,
        target_symbol: SymbolContract,
        diff_content: str,
        source_code: str,
        dependencies: Tuple[str, ...],
        test_samples: Tuple[str, ...],
        fixture_signatures: Tuple[str, ...] = (),
        mocking_style: Optional[str] = None,
    ) -> str:
        """Constructs full prompt representation for token estimation."""
        parts = [
            f"Target Symbol: {target_symbol.qualified_name} ({target_symbol.symbol_type.value})",
            f"Signature: {target_symbol.signature}",
            f"Source File: {target_symbol.file_path}",
            f"Source Code:\n{source_code}",
            f"Unified Diff:\n{diff_content}",
        ]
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
        )
