"""
GenerationService orchestrating cognitive unit test synthesis for execution plans.
Iteration 1.4 Component Architecture.
"""

import ast
import hashlib
import re
import uuid
from pathlib import Path
from typing import FrozenSet, List, Optional, Sequence, Set, Tuple

from agentic_test.core.models import (
    DiffHunk,
    ExecutionPlan,
    ProjectLayout,
    SymbolContract,
    TestCandidate,
    TestConventions,
    ValidationStatus,
)
from agentic_test.core.paths import is_safe_repo_file, read_python_source
from agentic_test.core.protocols.llm import LLMService
from agentic_test.generation.context import (
    ContextAssembler,
    DEFAULT_MAX_TOKEN_BUDGET,
    GenerationContext,
    SYSTEM_INSTRUCTION,
    mask_secrets,
)
from agentic_test.generation.exceptions import (
    ContextBudgetExceededError,
    GenerationError,
    LLMCommunicationError,
    LLMRunAbortError,
    SchemaValidationError,
)
from agentic_test.generation.schemas import CandidateSynthesisSchema


R_MAX_REPAIRS: int = 2
REPAIR_PROMPT_TOKEN_CEILING: int = DEFAULT_MAX_TOKEN_BUDGET
_TRUNCATION_MARKER: str = "[TRUNCATED]"

# OD-GE-03: Advisory Gate-2 pre-validation screening denylist (AST-only, never rejects).
ADVISORY_GATE2_FORBIDDEN_MODULES: FrozenSet[str] = frozenset({"os", "sys", "subprocess"})
ADVISORY_GATE2_FORBIDDEN_WRITE_METHODS: FrozenSet[str] = frozenset({"write_text", "write_bytes"})

_OUTER_FENCE_RE = re.compile(r"^\s*```(?:python|py)?\s*\r?\n(.*?)\r?\n```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_outer_code_fence(code: str) -> str:
    """Strips a single outer Markdown triple-backtick code fence if present."""
    match = _OUTER_FENCE_RE.match(code)
    return match.group(1) if match else code
_MAX_TEST_STEM_LEN: int = 120
_MAX_TEST_SAMPLE_FILES: int = 3
_MAX_TEST_SAMPLE_CHARS: int = 1200
_NON_ASCII_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


def _sanitize_path_segment(raw: str, fallback: str) -> str:
    """Sanitizes a string to an ASCII-safe identifier segment containing only [A-Za-z0-9_]."""
    cleaned = _NON_ASCII_IDENT_RE.sub("_", raw).strip("_")
    return cleaned if cleaned else fallback


def _cap_test_stem(base_stem: str, suffix: str, digest: str) -> str:
    """Deterministically caps a test filename stem (excluding .py) to _MAX_TEST_STEM_LEN."""
    full = f"{base_stem}{suffix}"
    if len(full) <= _MAX_TEST_STEM_LEN:
        return full
    reserve = len(suffix) + len(digest) + 1  # "_" + digest + suffix
    keep = max(5, _MAX_TEST_STEM_LEN - reserve)
    prefix = base_stem[:keep].rstrip("_")
    if not prefix:
        prefix = "test"
    return f"{prefix}_{digest}{suffix}"


class GenerationService:
    """
    Coordinates cognitive test synthesis for target symbols identified in an ExecutionPlan.
    Applies bounded pre-validation repairs (R_max = 2) before packaging candidates.
    """

    def __init__(
        self,
        llm_service: LLMService,
        context_assembler: Optional[ContextAssembler] = None,
        run_id: Optional[str] = None,
        repo_root: Optional[Path] = None,
        source_roots: Sequence[Path] = (),
    ) -> None:
        self._llm_service = llm_service
        self._context_assembler = context_assembler or ContextAssembler(llm_service=llm_service)
        self._run_id = run_id
        self._repo_root = repo_root
        self._source_roots = tuple(source_roots)

    def generate(
        self,
        plan: ExecutionPlan,
        diff_hunks: Sequence[DiffHunk] = (),
        test_conventions: Optional[TestConventions] = None,
        project_layout: Optional[ProjectLayout] = None,
        existing_test_samples: Optional[Sequence[str]] = None,
        existing_test_files: Optional[Sequence[Path]] = None,
    ) -> List[TestCandidate]:
        """
        Generates TestCandidate instances strictly for plan.target_symbols.
        Pre-validation repairs are capped at R_max = 2.
        Unrepairable candidates are marked QUARANTINED with reason EXHAUSTED_GENERATION_REPAIRS.
        """
        candidates: List[TestCandidate] = []
        used_paths: Set[str] = set()
        effective_run_id = self._run_id or plan.plan_id

        resolved_samples: Sequence[str]
        if existing_test_samples is not None:
            resolved_samples = tuple(existing_test_samples)
        elif existing_test_files is not None:
            resolved_samples = self._extract_existing_test_samples(existing_test_files)
        else:
            resolved_samples = ()

        effective_source_roots = (
            project_layout.source_roots if project_layout is not None else self._source_roots
        )
        test_root = self._resolve_test_root(project_layout)

        for target_symbol in plan.target_symbols:
            candidate = self._generate_candidate_for_symbol(
                target_symbol=target_symbol,
                run_id=effective_run_id,
                diff_hunks=diff_hunks,
                test_conventions=test_conventions,
                used_paths=used_paths,
                source_roots=effective_source_roots,
                test_root=test_root,
                existing_test_samples=resolved_samples,
            )
            candidates.append(candidate)

        return candidates

    @staticmethod
    def _resolve_test_root(project_layout: Optional[ProjectLayout]) -> Path:
        """Returns a safe relative output test root from project_layout.test_paths or 'tests'."""
        if project_layout is None or not project_layout.test_paths:
            return Path("tests")
        candidate = project_layout.test_paths[0]
        raw = candidate.as_posix().replace("\\", "/")
        if candidate.is_absolute() or _DRIVE_PREFIX_RE.match(raw) or raw.startswith("/"):
            return Path("tests")
        parts = [p for p in raw.split("/") if p and p != "."]
        if not parts or ".." in parts:
            return Path("tests")
        return Path(*parts)

    def _extract_existing_test_samples(self, existing_test_files: Sequence[Path]) -> Tuple[str, ...]:
        """Reads bounded, sorted, secret-masked test samples confined to repo_root (GE-08/GE-12)."""
        if self._repo_root is None:
            return ()
        samples: List[str] = []
        for rel_path in sorted(set(existing_test_files), key=lambda p: p.as_posix()):
            if len(samples) >= _MAX_TEST_SAMPLE_FILES:
                break
            full_path = rel_path if rel_path.is_absolute() else (self._repo_root / rel_path)
            if not is_safe_repo_file(self._repo_root, full_path):
                continue
            try:
                content = read_python_source(full_path)
            except (OSError, UnicodeDecodeError, LookupError, SyntaxError):
                continue
            masked = mask_secrets(content)[:_MAX_TEST_SAMPLE_CHARS]
            if masked.strip():
                samples.append(masked)
        return tuple(samples)

    def _generate_candidate_for_symbol(
        self,
        target_symbol: SymbolContract,
        run_id: str,
        diff_hunks: Sequence[DiffHunk] = (),
        test_conventions: Optional[TestConventions] = None,
        used_paths: Optional[Set[str]] = None,
        source_roots: Optional[Sequence[Path]] = None,
        test_root: Path = Path("tests"),
        existing_test_samples: Sequence[str] = (),
    ) -> TestCandidate:
        """
        Synthesizes and repairs a test candidate for an individual symbol.
        """
        candidate_id = f"tc-{uuid.uuid4().hex[:8]}"
        effective_roots = self._source_roots if source_roots is None else source_roots
        test_file_path = self._derive_test_file_path(
            target_symbol,
            used_paths=used_paths,
            source_roots=effective_roots,
            test_root=test_root,
        )

        # 1. Assemble context
        try:
            context = self._context_assembler.assemble(
                target_symbol=target_symbol,
                repo_root=self._repo_root,
                diff_hunks=diff_hunks,
                existing_test_samples=existing_test_samples,
                test_conventions=test_conventions,
                test_file_path=test_file_path,
                source_roots=effective_roots,
            )
        except ContextBudgetExceededError as err:
            return TestCandidate(
                candidate_id=candidate_id,
                run_id=run_id,
                target_symbol_name=target_symbol.qualified_name,
                test_file_path=test_file_path,
                candidate_code="",
                imports=(),
                validation_status=ValidationStatus.QUARANTINED,
                quarantine_reason=mask_secrets(f"CONTEXT_BUDGET_EXCEEDED: {err}"),
                retry_count=0,
            )

        initial_prompt = self._context_assembler.format_prompt(context)
        current_prompt = initial_prompt
        repair_count = 0
        last_error_message = ""
        last_code = ""
        last_imports: tuple[str, ...] = ()

        # Pre-validation synthesis + repair loop (up to R_MAX_REPAIRS)
        while True:
            try:
                synthesis = self._llm_service.generate_structured(
                    prompt=current_prompt,
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_schema=CandidateSynthesisSchema,
                )
                last_code = _strip_outer_code_fence(synthesis.test_code)
                last_imports = tuple(synthesis.imports)

                # Hard structural verification (GE-04)
                parsed_tree = self._verify_candidate_structure(last_code, last_imports)

                # Advisory Gate-2 AST screening (OD-GE-03): triggers repair, never quarantines.
                advisory_findings = self._screen_advisory_gate2(parsed_tree)
                if advisory_findings and repair_count < R_MAX_REPAIRS:
                    repair_count += 1
                    last_error_message = mask_secrets("\n".join(advisory_findings))
                    current_prompt = self._build_repair_prompt(
                        initial_prompt=initial_prompt,
                        previous_code=last_code,
                        error_message=last_error_message,
                        attempt_number=repair_count,
                    )
                    continue

                # Syntactically & structurally valid (or exhausted only advisory findings)
                return TestCandidate(
                    candidate_id=candidate_id,
                    run_id=run_id,
                    target_symbol_name=target_symbol.qualified_name,
                    test_file_path=test_file_path,
                    candidate_code=last_code,
                    imports=last_imports,
                    validation_status=ValidationStatus.PENDING,
                    quarantine_reason=None,
                    retry_count=repair_count,
                )

            except LLMRunAbortError:
                # OD-GE-01 = Option A: run-wide failure aborts generation immediately (0 repairs).
                raise

            except LLMCommunicationError as err:
                # OD-GE-01 = Option A: per-symbol terminal failure quarantines only this symbol (0 repairs).
                return TestCandidate(
                    candidate_id=candidate_id,
                    run_id=run_id,
                    target_symbol_name=target_symbol.qualified_name,
                    test_file_path=test_file_path,
                    candidate_code=last_code,
                    imports=last_imports,
                    validation_status=ValidationStatus.QUARANTINED,
                    quarantine_reason=type(err).__name__,
                    retry_count=repair_count,
                )

            except (SchemaValidationError, SyntaxError) as err:
                repair_count += 1
                last_error_message = f"{type(err).__name__}: {err}"

                if repair_count > R_MAX_REPAIRS:
                    # Repair budget exhausted: quarantine candidate
                    return TestCandidate(
                        candidate_id=candidate_id,
                        run_id=run_id,
                        target_symbol_name=target_symbol.qualified_name,
                        test_file_path=test_file_path,
                        candidate_code=last_code,
                        imports=last_imports,
                        validation_status=ValidationStatus.QUARANTINED,
                        quarantine_reason="EXHAUSTED_GENERATION_REPAIRS",
                        retry_count=repair_count - 1,
                    )

                # Prepare repair prompt
                current_prompt = self._build_repair_prompt(
                    initial_prompt=initial_prompt,
                    previous_code=last_code,
                    error_message=last_error_message,
                    attempt_number=repair_count,
                )

    def _verify_candidate_structure(self, code: str, imports: tuple[str, ...]) -> ast.Module:
        """
        Verifies candidate imports and test_code form valid, pytest-collectable Python (GE-04).
        Raises SyntaxError on any structural or syntax defect.
        """
        for entry in imports:
            stripped = entry.strip()
            if not stripped:
                continue
            imp_tree = ast.parse(stripped)
            if not imp_tree.body or not all(
                isinstance(stmt, (ast.Import, ast.ImportFrom)) for stmt in imp_tree.body
            ):
                raise SyntaxError(
                    f"Invalid import entry '{stripped}': must be an 'import' or 'from ... import' statement."
                )

        combined_source = "\n".join(imports) + "\n\n" + code
        full_tree = ast.parse(combined_source)

        code_tree = ast.parse(code)
        has_collectable = False
        for node in code_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                has_collectable = True
                break
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                if any(
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name.startswith("test_")
                    for item in node.body
                ):
                    has_collectable = True
                    break

        if not has_collectable:
            raise SyntaxError(
                "Candidate defines no pytest-collectable test_* function or Test* class method."
            )

        return full_tree

    @staticmethod
    def _screen_advisory_gate2(tree: ast.Module) -> List[str]:
        """
        Pure AST advisory Gate-2 pre-screen (OD-GE-03).
        Flags only ADVISORY_GATE2_FORBIDDEN_MODULES and ADVISORY_GATE2_FORBIDDEN_WRITE_METHODS.
        """
        findings: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in ADVISORY_GATE2_FORBIDDEN_MODULES:
                        findings.append(
                            f"Remove forbidden import '{alias.name}' and use in-memory fakes."
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in ADVISORY_GATE2_FORBIDDEN_MODULES:
                    findings.append(
                        f"Remove forbidden import from '{node.module}' and use in-memory fakes."
                    )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ADVISORY_GATE2_FORBIDDEN_WRITE_METHODS:
                    findings.append(
                        f"Remove forbidden filesystem write call '.{node.func.attr}()' and use in-memory fakes."
                    )
        return findings

    def _build_repair_prompt(
        self,
        initial_prompt: str,
        previous_code: str,
        error_message: str,
        attempt_number: int,
    ) -> str:
        """Constructs secret-masked repair prompt capped at min(REPAIR_PROMPT_TOKEN_CEILING, max_token_budget)."""
        # Mask secrets FIRST before any truncation so no fragment can leak at the cut point.
        safe_code = mask_secrets(previous_code)
        safe_error = mask_secrets(error_message)

        def _render(code_text: str, err_text: str) -> str:
            return (
                f"{initial_prompt}\n\n"
                f"=== PREVIOUS SYNTHESIS ATTEMPT (Attempt {attempt_number}) ===\n"
                f"{code_text}\n\n"
                f"=== REPAIR INSTRUCTION ===\n"
                f"The previous attempt failed with the following error:\n{err_text}\n"
                f"Please correct the error, fix syntax or schema issues, and return a clean, "
                f"compliant unit test candidate."
            )

        ceiling = min(REPAIR_PROMPT_TOKEN_CEILING, self._context_assembler.max_token_budget)
        sys_tokens = self._context_assembler.estimate_tokens(SYSTEM_INSTRUCTION)

        def _fits(prompt_text: str) -> bool:
            return (sys_tokens + self._context_assembler.estimate_tokens(prompt_text)) <= ceiling

        candidate = _render(safe_code, safe_error)
        if _fits(candidate):
            return candidate

        def _shrink_to_fit(fixed_other: str, target_text: str, is_error: bool) -> str:
            low, high = 0, len(target_text)
            best = _TRUNCATION_MARKER
            while low <= high:
                mid = (low + high) // 2
                piece = target_text[:mid] + _TRUNCATION_MARKER if mid < len(target_text) else target_text
                rendered = _render(fixed_other, piece) if is_error else _render(piece, fixed_other)
                if _fits(rendered):
                    best = piece
                    low = mid + 1
                else:
                    high = mid - 1
            return best

        # Truncate error_message first, keeping previous_code intact if possible
        shrunk_error = _shrink_to_fit(safe_code, safe_error, is_error=True)
        candidate = _render(safe_code, shrunk_error)
        if _fits(candidate):
            return candidate

        # If still over ceiling, truncate previous_code as well
        shrunk_code = _shrink_to_fit(shrunk_error, safe_code, is_error=False)
        return _render(shrunk_code, shrunk_error)

    def _derive_test_file_path(
        self,
        target_symbol: SymbolContract,
        used_paths: Optional[Set[str]] = None,
        source_roots: Optional[Sequence[Path]] = None,
        test_root: Path = Path("tests"),
    ) -> Path:
        """
        Derives a deterministic, unique, ASCII-safe flat pytest path under test_root
        (OD-GE-02 Option A: <test_root>/test_<pkg>_<mod>__<symbol>.py).
        """
        raw_posix = target_symbol.file_path.as_posix().replace("\\", "/")
        stripped_posix = _DRIVE_PREFIX_RE.sub("", raw_posix).lstrip("/")
        raw_parts = [p for p in stripped_posix.split("/") if p and p not in (".", "..")]

        # Strip configured source_roots (longest prefix match first); fallback to leading "src"
        mod_parts = list(raw_parts)
        matched_root = False
        roots_to_use = self._source_roots if source_roots is None else source_roots
        sorted_roots = sorted(
            (
                [p for p in r.as_posix().replace("\\", "/").strip("/").split("/") if p and p != "."]
                for r in roots_to_use
            ),
            key=len,
            reverse=True,
        )
        for root_parts in sorted_roots:
            if root_parts and len(mod_parts) > len(root_parts) and mod_parts[: len(root_parts)] == root_parts:
                mod_parts = mod_parts[len(root_parts) :]
                matched_root = True
                break
        if not matched_root and len(mod_parts) > 1 and mod_parts[0] == "src":
            mod_parts = mod_parts[1:]

        if mod_parts and mod_parts[-1].endswith(".py"):
            mod_parts[-1] = mod_parts[-1][:-3]
        if mod_parts and mod_parts[-1] == "__init__":
            mod_parts = mod_parts[:-1]
        if not mod_parts:
            mod_parts = ["init"]

        mod_dotted = ".".join(mod_parts)
        mod_slug = _sanitize_path_segment("_".join(mod_parts), fallback="module")

        qname = target_symbol.qualified_name
        prefix = f"{mod_dotted}."
        sym_raw = qname[len(prefix) :] if qname.startswith(prefix) else qname
        sym_slug = _sanitize_path_segment(sym_raw.replace(".", "_"), fallback="symbol")

        base_stem = f"test_{mod_slug}__{sym_slug}"
        start_line = target_symbol.line_range[0]
        digest = hashlib.sha256(
            f"{qname}\x00{raw_posix}\x00{start_line}".encode("utf-8")
        ).hexdigest()[:8]

        candidate_stem = _cap_test_stem(base_stem, "", digest)
        if used_paths is not None:
            if candidate_stem in used_paths:
                candidate_stem = _cap_test_stem(base_stem, f"_L{start_line}", digest)
            if candidate_stem in used_paths:
                candidate_stem = _cap_test_stem(base_stem, f"_L{start_line}_{digest}", digest)
            counter = 2
            while candidate_stem in used_paths:
                candidate_stem = _cap_test_stem(base_stem, f"_L{start_line}_{digest}_{counter}", digest)
                counter += 1
            used_paths.add(candidate_stem)

        return test_root / f"{candidate_stem}.py"
