"""
Deterministic rule-based failure triage classifier (Engine 1).
Evaluates ExecutionEvidence fields and tracebacks using deterministic,
linear-time, bounded per-line scanning without calling cognitive models
or executing target/generated code.
Stage 2 Section 4.3.1.6 [FR-18], Stage 3 Section 4.4.4.6.
"""

import re
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from agentic_test.core.models import ExecutionEvidence, FailureCategory

# Upstream adapters (DockerSandbox, MockSandbox, PytestRunner, ExecutionService)
# impose no size cap on stdout/stderr/traceback. Bound Engine-1 scanning explicitly:
# first 256 KiB + last 768 KiB (1 MiB total), ignoring the middle when exceeded.
# When a bound is reached and no rule matches inside the scanned windows, Engine 1
# returns None to defer to Engine 2.
_HEAD_SCAN_CHARS = 256 * 1024
_TAIL_SCAN_CHARS = 768 * 1024
_MAX_SCAN_CHARS = _HEAD_SCAN_CHARS + _TAIL_SCAN_CHARS
_MAX_LINE_CHARS = 4096

_SYNTAX_ERROR_NAMES = frozenset(("SyntaxError", "IndentationError", "TabError"))


class RuleClassificationResult(BaseModel):
    """
    Immutable typed result of deterministic rule classification (Engine 1).
    Stage 3 Section 4.4.4.6.
    """
    model_config = ConfigDict(frozen=True)

    category: FailureCategory
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    explanation: str


class DeterministicRuleClassifier:
    """
    Deterministic rule-based failure triage classifier (Engine 1).
    Uses bounded linear-time per-line token parsing and non-backtracking
    patterns to classify unambiguous infrastructure, import, collection,
    and test syntax/name failures in strict priority order.
    Stage 2 §4.3.1.6 [FR-18], Stage 3 §4.4.4.6.
    """

    # Explicit kernel/runtime OOM markers checked on bounded stderr only (DI-02a)
    _STDERR_OOM_PATTERNS = (
        re.compile(r"\bout of memory\b", re.IGNORECASE),
        re.compile(r"\boom[- ]?kill\w*\b", re.IGNORECASE),
        re.compile(r"\bcontainer killed by oom\b", re.IGNORECASE),
        re.compile(r"\bkilled process \d+", re.IGNORECASE),
        re.compile(r"^Process terminated:\s*MemoryError\b", re.IGNORECASE),
        re.compile(r"^Killed\s*$"),
        re.compile(r":\s+\d+\s+Killed\b"),
    )

    # Collection and fixture error patterns (PytestCollectionWarning removed per DI-07a)
    _COLLECTION_FIXTURE_PATTERNS = (
        re.compile(r"ERROR collecting\b"),
        re.compile(r"\bcollection error\b", re.IGNORECASE),
        re.compile(r"\bcollection failure\b", re.IGNORECASE),
        re.compile(r"\bfailed on collection\b", re.IGNORECASE),
        re.compile(r"Interrupted:\s*\d+\s*errors?\s*during\s*collection", re.IGNORECASE),
        re.compile(r"collected 0 items\s*/\s*\d+\s*error", re.IGNORECASE),
        re.compile(r"fixture\s+['\"][^'\"]+['\"]\s+not found", re.IGNORECASE),
        re.compile(r"\bFixtureLookupError\b"),
        re.compile(r"\bScopeMismatch\b"),
        re.compile(r"recursive dependency involving fixture", re.IGNORECASE),
        re.compile(r"has no fixture named\b", re.IGNORECASE),
        re.compile(r"ERROR at setup of\b", re.IGNORECASE),
        re.compile(r"ERROR at teardown of\b", re.IGNORECASE),
    )

    # Simple non-nested per-line frame extractors
    _PYTEST_FRAME_RE = re.compile(r"^([^\s:()]+\.py):\d+:\s*in\s+")
    _PY_FRAME_RE = re.compile(r'File "([^"]+\.py)", line \d+')
    _INLINE_FILE_RE = re.compile(r"^([^\s:()]+\.py):(\d+):\s*(.*)$")

    @staticmethod
    def _bound_lines(text: str) -> List[str]:
        """
        Returns bounded lines from text: first _HEAD_SCAN_CHARS and last
        _TAIL_SCAN_CHARS when len(text) exceeds _MAX_SCAN_CHARS (middle ignored).
        Each returned line is capped at _MAX_LINE_CHARS characters.
        """
        if not text:
            return []
        if len(text) > _MAX_SCAN_CHARS:
            head = text[:_HEAD_SCAN_CHARS]
            tail = text[-_TAIL_SCAN_CHARS:]
            raw_lines = head.splitlines() + tail.splitlines()
        else:
            raw_lines = text.splitlines()
        return [line[:_MAX_LINE_CHARS] for line in raw_lines]

    @staticmethod
    def _is_test_path(path_str: str) -> bool:
        """Determines if a file path belongs to test code rather than production source."""
        normalized = path_str.replace("\\", "/").lower()
        if "/workspace/tests/" in normalized or normalized.startswith("tests/"):
            return True
        if "/workspace/src/" in normalized or normalized.startswith("src/"):
            # CC-DI-01: nested tests/test directories inside src/ are test paths, not production.
            parts = normalized.split("/")
            return any(part in ("tests", "test") for part in parts[:-1])
        if "site-packages" in normalized or "dist-packages" in normalized:
            return False
        parts = normalized.split("/")
        filename = parts[-1]
        if any(part in ("tests", "test") for part in parts[:-1]):
            return True
        if filename.startswith("test_") or filename.endswith("_test.py"):
            return True
        return False

    @classmethod
    def _is_production_or_site_packages_path(cls, path_str: str) -> bool:
        """Returns True if path explicitly belongs to production source or installed packages."""
        if cls._is_test_path(path_str):
            return False
        normalized = path_str.replace("\\", "/").lower()
        if "site-packages" in normalized or "dist-packages" in normalized:
            return True
        if "/workspace/src/" in normalized or normalized.startswith("src/"):
            return True
        return False

    @classmethod
    def _extract_frame_from_line(cls, line: str) -> Optional[str]:
        """Extracts a .py frame path from a single bounded line if present."""
        stripped = line.lstrip()
        if stripped.startswith("E ") or stripped.startswith("E\t"):
            stripped = stripped[1:].lstrip()
        if ".py" not in stripped:
            return None
        m = cls._PYTEST_FRAME_RE.match(stripped)
        if m:
            return str(m.group(1))
        m = cls._PY_FRAME_RE.search(stripped)
        if m:
            return str(m.group(1))
        return None

    @classmethod
    def _extract_raised_exception_name(cls, line: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Linear per-line raised-exception parser (DI-10, DI-14).
        Strips leading whitespace and an optional pytest 'E' marker, handles inline
        'file.py:line: [E ]ExcName' format, extracts the token before ':' or whitespace,
        and returns (final_dotted_exc_name, inline_file_path_or_None).
        """
        if "Error" not in line and "Exception" not in line:
            return None, None
        s = line.lstrip()
        inline_file: Optional[str] = None
        if ".py:" in s:
            m_inline = cls._INLINE_FILE_RE.match(s)
            if m_inline:
                inline_file = str(m_inline.group(1))
                s = m_inline.group(3).lstrip()
        if s.startswith("E ") or s.startswith("E\t"):
            s = s[1:].lstrip()
        if not s:
            return None, None
        token = s.split(":", 1)[0]
        ws_split = token.split(None, 1)
        if not ws_split:
            return None, None
        token = ws_split[0]
        if not token or token.startswith(".") or token.endswith("."):
            return None, None
        parts = token.split(".")
        if not all(part.isidentifier() for part in parts):
            return None, None
        final_name = parts[-1]
        if final_name.endswith("Error") or final_name.endswith("Exception"):
            return final_name, inline_file
        return None, None

    @classmethod
    def _scan_bounded_lines(
        cls, stderr_lines: List[str], combined_lines: List[str]
    ) -> Tuple[bool, Optional[str], Optional[str], bool, bool, bool, bool]:
        """
        Single linear pass over bounded lines to collect all deterministic signals.
        Returns:
        (has_oom, mnf_frame_or_sentinel, imp_frame_or_sentinel,
         has_collection_err, has_syntax_in_test, has_name_in_test, has_mixed_app_or_assertion)
        """
        has_oom = False
        for line in stderr_lines:
            if any(pat.search(line) for pat in cls._STDERR_OOM_PATTERNS):
                has_oom = True
                break

        last_frame: Optional[str] = None
        mnf_seen = False
        mnf_frame: Optional[str] = None
        imp_seen = False
        imp_frame: Optional[str] = None
        has_collection_err = False
        has_syntax_in_test = False
        has_name_in_test = False
        has_mixed_app_or_assertion = False

        recent_lines: List[str] = []
        for line in combined_lines:
            # Update collection/fixture signal (short-circuit once found)
            if not has_collection_err and (
                "ERROR" in line
                or "collection" in line.lower()
                or "fixture" in line.lower()
                or "Fixture" in line
                or "ScopeMismatch" in line
                or "Interrupted:" in line
                or "collected 0 items" in line
            ):
                if any(pat.search(line) for pat in cls._COLLECTION_FIXTURE_PATTERNS):
                    has_collection_err = True

            # Track preceding frame path
            frame = cls._extract_frame_from_line(line)
            if frame is not None:
                last_frame = frame

            # Linear raised-exception parsing
            exc_name, inline_file = cls._extract_raised_exception_name(line)
            if exc_name is not None:
                effective_frame = inline_file if inline_file is not None else last_frame

                if exc_name == "MemoryError":
                    has_oom = True
                elif exc_name == "ModuleNotFoundError":
                    if not mnf_seen:
                        mnf_seen = True
                        mnf_frame = effective_frame
                elif exc_name == "ImportError":
                    if not imp_seen:
                        imp_seen = True
                        imp_frame = effective_frame
                elif exc_name == "AssertionError":
                    has_mixed_app_or_assertion = True
                elif exc_name in _SYNTAX_ERROR_NAMES:
                    if not has_syntax_in_test:
                        if inline_file is not None:
                            if cls._is_test_path(inline_file):
                                has_syntax_in_test = True
                        else:
                            syn_frame: Optional[str] = None
                            for prev in recent_lines:
                                pf = cls._extract_frame_from_line(prev)
                                if pf is not None:
                                    syn_frame = pf
                            if syn_frame is not None:
                                if cls._is_test_path(syn_frame):
                                    has_syntax_in_test = True
                            else:
                                window_lower = "\n".join(recent_lines).lower()
                                if any(kw in window_lower for kw in ("test_", "_test.py", "tests/")):
                                    has_syntax_in_test = True
                elif exc_name == "NameError":
                    if not has_name_in_test and effective_frame is not None:
                        if cls._is_test_path(effective_frame):
                            has_name_in_test = True
                else:
                    if effective_frame is not None and cls._is_production_or_site_packages_path(
                        effective_frame
                    ):
                        has_mixed_app_or_assertion = True

            recent_lines.append(line)
            if len(recent_lines) > 5:
                recent_lines.pop(0)

        mnf_result = (mnf_frame or "") if mnf_seen else None
        imp_result = (imp_frame or "") if imp_seen else None
        return (
            has_oom,
            mnf_result,
            imp_result,
            has_collection_err,
            has_syntax_in_test,
            has_name_in_test,
            has_mixed_app_or_assertion,
        )

    def classify(self, evidence: ExecutionEvidence) -> Optional[RuleClassificationResult]:
        """
        Classifies execution evidence using deterministic, linear-time, bounded rules
        in strict priority order.

        Scan bounds: first 256 KiB + last 768 KiB (1 MiB total) per stream, each line
        capped at 4096 characters. The middle region of larger outputs is ignored;
        if no rule matches within the scanned windows, None is returned to defer to Engine 2.

        Priority order:
        1. evidence.timed_out is True OR exit_code == 124 -> ENVIRONMENT_FAILURE (1.0)
        2. exit_code in (137, -9) OR explicit kernel/runtime OOM marker on stderr
           OR raised MemoryError -> ENVIRONMENT_FAILURE (1.0)
        3. ModuleNotFoundError / ImportError origin split (OD-DI-02 = A):
           - ModuleNotFoundError: never classified solely for being a missing module.
             If innermost frame is a production file or site-packages/dist-packages ->
             CONFIGURATION_ERROR (1.0). If innermost frame is a candidate test file or
             missing/ambiguous -> None (defer to Engine 2 immediately; do not fall through).
           - ImportError (not ModuleNotFoundError): if candidate_id is not None and
             innermost frame is a test file -> INVALID_GENERATED_TEST (1.0). Otherwise
             (production frame, baseline, frame-less, or ambiguous) -> None immediately.
        4. Collection/fixture/import-time error (candidate_id not None, no mixed
           AssertionError or app-frame exception) -> INVALID_GENERATED_TEST (1.0)
        5. SyntaxError or NameError in test code (candidate_id not None, no mixed
           AssertionError or app-frame exception) -> INVALID_GENERATED_TEST (1.0)
        6. AssertionError, target-application runtime failure, or ambiguous -> None
        """
        # Rule 2a: Timeout
        if evidence.timed_out or evidence.exit_code == 124:
            return RuleClassificationResult(
                category=FailureCategory.ENVIRONMENT_FAILURE,
                confidence=1.0,
                explanation="Execution timed out (timeout flag set or exit code 124).",
            )

        # Rule 2b (exit code fast path)
        if evidence.exit_code in (137, -9):
            return RuleClassificationResult(
                category=FailureCategory.ENVIRONMENT_FAILURE,
                confidence=1.0,
                explanation="Execution terminated due to out-of-memory condition (exit code 137/-9 or OOM marker).",
            )

        stderr_lines = self._bound_lines(evidence.stderr or "")
        combined_lines = (
            self._bound_lines(evidence.stdout or "")
            + stderr_lines
            + self._bound_lines(evidence.traceback or "")
        )

        (
            has_oom,
            mnf_frame,
            imp_frame,
            has_collection_err,
            has_syntax_in_test,
            has_name_in_test,
            has_mixed_app_or_assertion,
        ) = self._scan_bounded_lines(stderr_lines, combined_lines)

        # Rule 2b: OOM markers / raised MemoryError (DI-02a)
        if has_oom:
            return RuleClassificationResult(
                category=FailureCategory.ENVIRONMENT_FAILURE,
                confidence=1.0,
                explanation="Execution terminated due to out-of-memory condition (exit code 137/-9 or OOM marker).",
            )

        # Rule 2c: ModuleNotFoundError / ImportError origin split (DI-02b, DI-10, OD-DI-02 = A)
        if mnf_frame is not None:
            if mnf_frame and self._is_production_or_site_packages_path(mnf_frame):
                return RuleClassificationResult(
                    category=FailureCategory.CONFIGURATION_ERROR,
                    confidence=1.0,
                    explanation="Environment configuration error: missing module imported from production code or installed package.",
                )
            return None

        if imp_frame is not None:
            if (
                evidence.candidate_id is not None
                and imp_frame
                and self._is_test_path(imp_frame)
            ):
                return RuleClassificationResult(
                    category=FailureCategory.INVALID_GENERATED_TEST,
                    confidence=1.0,
                    explanation="Generated test raised an unresolvable ImportError in test code.",
                )
            return None

        # Rule 2d: Collection / Fixture / Setup error
        if has_collection_err:
            if evidence.candidate_id is not None and not has_mixed_app_or_assertion:
                return RuleClassificationResult(
                    category=FailureCategory.INVALID_GENERATED_TEST,
                    confidence=1.0,
                    explanation="Generated test failed pytest collection or fixture resolution.",
                )
            return None

        # Rule 2e: SyntaxError or NameError attributable to generated test (DI-07c)
        if evidence.candidate_id is not None and (has_syntax_in_test or has_name_in_test):
            if has_mixed_app_or_assertion:
                return None
            return RuleClassificationResult(
                category=FailureCategory.INVALID_GENERATED_TEST,
                confidence=1.0,
                explanation="Generated test failed due to a syntax or name error attributable to the test code.",
            )

        # Rule 2f: AssertionError, target application runtime failures, or ambiguous exit codes
        return None
