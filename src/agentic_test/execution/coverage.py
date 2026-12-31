"""
Coverage report parser and coverage telemetry delta calculator.
Stage 3 Section 4.4.4.5 Listing 4.2.
Iteration 1.5 Slice C.2.
"""

import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from agentic_test.core.models import BaselineCoverageMap, SymbolCoverageContexts


class CoverageExtractionError(Exception):
    """Raised when coverage report parsing fails in strict mode."""
    pass


class FileCoverageMetrics(BaseModel):
    """
    Coverage telemetry metrics for an individual source file.
    Stage 3 Section 4.4.4.5.
    """
    model_config = ConfigDict(frozen=True)

    file_path: str
    covered_lines: int = 0
    num_statements: int = 0
    missing_lines: int = 0
    excluded_lines: int = 0
    line_coverage: float = 0.0
    num_branches: int = 0
    covered_branches: int = 0
    missing_branches: int = 0
    branch_coverage: float = 0.0
    executed_lines: Tuple[int, ...] = Field(default_factory=tuple)
    missing_line_numbers: Tuple[int, ...] = Field(default_factory=tuple)


class CoverageMetrics(BaseModel):
    """
    Aggregate coverage metrics and per-file telemetry breakdown parsed from coverage.json.
    Stage 3 Section 4.4.4.5.
    """
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    line_coverage: Optional[float] = None
    branch_coverage: Optional[float] = None
    covered_lines: int = 0
    num_statements: int = 0
    missing_lines: int = 0
    excluded_lines: int = 0
    num_branches: int = 0
    covered_branches: int = 0
    missing_branches: int = 0
    files: Mapping[str, FileCoverageMetrics] = Field(default_factory=lambda: MappingProxyType({}))
    is_valid: bool = True
    error_message: Optional[str] = None

    @field_validator("files", mode="after")
    @classmethod
    def _freeze_files_mapping(
        cls, value: Mapping[str, FileCoverageMetrics]
    ) -> Mapping[str, FileCoverageMetrics]:
        if isinstance(value, MappingProxyType):
            return value
        return MappingProxyType(dict(value))

    @field_serializer("files")
    def _serialize_files(
        self, value: Mapping[str, FileCoverageMetrics]
    ) -> Dict[str, Any]:
        return {k: v.model_dump() for k, v in value.items()}


class CoverageExtractor:
    """
    Pure Python parser for coverage.py JSON reports and delta calculation.
    Stage 3 Section 4.4.4.5.
    """

    def parse_coverage_json(
        self,
        json_path: Union[Path, str],
        strict: bool = False,
    ) -> CoverageMetrics:
        """
        Reads and parses a coverage.py JSON report file from disk.

        :param json_path: Path to coverage.json artifact.
        :param strict: If True, raises CoverageExtractionError on missing/malformed report.
                       If False, returns a deterministic CoverageMetrics(is_valid=False, ...).
        :return: CoverageMetrics populated with parsed line/branch telemetry.
        :raises CoverageExtractionError: If strict is True and reading or parsing fails.
        """
        path_obj = Path(json_path)
        if not path_obj.is_file():
            err_msg = f"Coverage report file not found: {json_path}"
            if strict:
                raise CoverageExtractionError(err_msg)
            return CoverageMetrics(is_valid=False, error_message=err_msg)

        try:
            content = path_obj.read_text(encoding="utf-8")
        except Exception as err:
            err_msg = f"Failed to read coverage report file '{json_path}': {err}"
            if strict:
                raise CoverageExtractionError(err_msg) from err
            return CoverageMetrics(is_valid=False, error_message=err_msg)

        return self.parse_coverage_string(content, strict=strict)

    def parse_coverage_string(
        self,
        json_content: str,
        strict: bool = False,
    ) -> CoverageMetrics:
        """
        Parses raw coverage JSON text in memory.

        :param json_content: Serialized JSON report string.
        :param strict: If True, raises CoverageExtractionError on malformed JSON.
                       If False, returns a deterministic CoverageMetrics(is_valid=False, ...).
        :return: CoverageMetrics populated with parsed telemetry.
        :raises CoverageExtractionError: If strict is True and parsing fails.
        """
        if not json_content or not json_content.strip():
            err_msg = "Coverage JSON content is empty"
            if strict:
                raise CoverageExtractionError(err_msg)
            return CoverageMetrics(is_valid=False, error_message=err_msg)

        try:
            data = json.loads(json_content)
        except Exception as err:
            err_msg = f"Malformed JSON in coverage report: {err}"
            if strict:
                raise CoverageExtractionError(err_msg) from err
            return CoverageMetrics(is_valid=False, error_message=err_msg)

        if not isinstance(data, dict):
            err_msg = "Coverage JSON root must be a JSON object (dict)"
            if strict:
                raise CoverageExtractionError(err_msg)
            return CoverageMetrics(is_valid=False, error_message=err_msg)

        return self.parse_coverage_dict(data)

    def parse_coverage_dict(
        self,
        data: Dict[str, Any],
    ) -> CoverageMetrics:
        """
        Extracts structured coverage telemetry from an in-memory parsed coverage dictionary.

        :param data: Parsed JSON data dictionary conforming to coverage.py schema.
        :return: Fully populated CoverageMetrics instance.
        """
        files_map: Dict[str, FileCoverageMetrics] = {}
        raw_files = data.get("files", {})
        if isinstance(raw_files, dict):
            for file_path, file_data in raw_files.items():
                if isinstance(file_data, dict):
                    parsed_file, file_err = self._parse_file_entry(file_path, file_data)
                    if file_err is not None or parsed_file is None:
                        return CoverageMetrics(is_valid=False, error_message=file_err)
                    files_map[file_path] = parsed_file

        # 1. Primary path: extract from 'totals' section if present
        raw_totals = data.get("totals")
        if isinstance(raw_totals, dict):
            covered_lines, num_statements, totals_err = self._validate_line_counts(
                raw_totals, "Invalid coverage totals"
            )
            if totals_err is not None or covered_lines is None or num_statements is None:
                return CoverageMetrics(is_valid=False, error_message=totals_err)

            missing_lines = int(raw_totals.get("missing_lines", 0))
            excluded_lines = int(raw_totals.get("excluded_lines", 0))

            num_branches = int(raw_totals.get("num_branches", 0))
            covered_branches = int(raw_totals.get("covered_branches", 0))
            missing_branches = int(raw_totals.get("missing_branches", 0))

            # EX-03 (OD-EX-02 = A): pure line coverage ratio (covered_lines / num_statements)
            # instead of coverage.py's percent_covered (which mixes in branch coverage).
            line_coverage = self._compute_percentage(covered_lines, num_statements)
            branch_coverage = self._compute_percentage(covered_branches, num_branches)

            return CoverageMetrics(
                line_coverage=line_coverage,
                branch_coverage=branch_coverage,
                covered_lines=covered_lines,
                num_statements=num_statements,
                missing_lines=missing_lines,
                excluded_lines=excluded_lines,
                num_branches=num_branches,
                covered_branches=covered_branches,
                missing_branches=missing_branches,
                files=files_map,
                is_valid=True,
                error_message=None,
            )

        # 2. Fallback path: aggregate across individual files if 'totals' is absent
        if files_map:
            total_statements = sum(f.num_statements for f in files_map.values())
            total_covered = sum(f.covered_lines for f in files_map.values())
            total_missing = sum(f.missing_lines for f in files_map.values())
            total_excluded = sum(f.excluded_lines for f in files_map.values())

            total_branches = sum(f.num_branches for f in files_map.values())
            total_covered_branches = sum(f.covered_branches for f in files_map.values())
            total_missing_branches = sum(f.missing_branches for f in files_map.values())

            line_cov = self._compute_percentage(total_covered, total_statements)
            branch_cov = self._compute_percentage(total_covered_branches, total_branches)

            return CoverageMetrics(
                line_coverage=line_cov,
                branch_coverage=branch_cov,
                covered_lines=total_covered,
                num_statements=total_statements,
                missing_lines=total_missing,
                excluded_lines=total_excluded,
                num_branches=total_branches,
                covered_branches=total_covered_branches,
                missing_branches=total_missing_branches,
                files=files_map,
                is_valid=True,
                error_message=None,
            )

        # 3. Default empty metrics when no totals or files are present
        return CoverageMetrics(
            line_coverage=0.0,
            branch_coverage=0.0,
            covered_lines=0,
            num_statements=0,
            missing_lines=0,
            excluded_lines=0,
            num_branches=0,
            covered_branches=0,
            missing_branches=0,
            files={},
            is_valid=True,
            error_message=None,
        )

    def calculate_deltas(
        self,
        pre_cov: Optional[float],
        post_cov: Optional[float],
    ) -> Optional[float]:
        """
        Calculates the coverage delta between pre-execution and post-execution coverage.

        :param pre_cov: Baseline coverage percentage [0.0, 100.0] or None.
        :param post_cov: Subsequent coverage percentage [0.0, 100.0] or None.
        :return: Float delta rounded to 4 decimal places (post_cov - pre_cov) or None if either input is None.
        :raises ValueError: If coverage values are non-null but NaN or outside the valid [0.0, 100.0] range.
        """
        if pre_cov is None or post_cov is None:
            return None

        if isinstance(pre_cov, bool) or isinstance(post_cov, bool):
            raise ValueError(f"Coverage percentages cannot be bool: pre={pre_cov!r}, post={post_cov!r}")

        if math.isnan(pre_cov) or math.isnan(post_cov):
            raise ValueError(f"Coverage percentages cannot be NaN: pre={pre_cov}, post={post_cov}")

        if not (0.0 <= pre_cov <= 100.0):
            raise ValueError(f"pre_cov must be between 0.0 and 100.0, got: {pre_cov}")

        if not (0.0 <= post_cov <= 100.0):
            raise ValueError(f"post_cov must be between 0.0 and 100.0, got: {post_cov}")

        return round(post_cov - pre_cov, 4)

    @staticmethod
    def _validate_non_negative_int(value: Any, field_name: str, label: str) -> Tuple[Optional[int], Optional[str]]:
        """Validates a coverage line count is a non-negative finite integer (rejecting bool)."""
        if isinstance(value, bool):
            return None, f"{label}: '{field_name}' cannot be bool ({value!r})."
        if isinstance(value, int):
            if value < 0:
                return None, f"{label}: '{field_name}' must be non-negative, got {value}."
            return value, None
        if isinstance(value, float):
            if not math.isfinite(value):
                return None, f"{label}: '{field_name}' must be finite, got {value!r}."
            if not value.is_integer():
                return None, f"{label}: '{field_name}' must be an integer count, got {value!r}."
            int_val = int(value)
            if int_val < 0:
                return None, f"{label}: '{field_name}' must be non-negative, got {int_val}."
            return int_val, None
        return None, f"{label}: '{field_name}' must be numeric, got {type(value).__name__} ({value!r})."

    @classmethod
    def _validate_line_counts(
        cls,
        section: Dict[str, Any],
        label: str,
    ) -> Tuple[Optional[int], Optional[int], Optional[str]]:
        """Validates required covered_lines and num_statements counts in a totals or file summary dict."""
        if "covered_lines" not in section:
            return None, None, f"{label}: missing required key 'covered_lines'."
        if "num_statements" not in section:
            return None, None, f"{label}: missing required key 'num_statements'."

        covered_lines, err = cls._validate_non_negative_int(
            section["covered_lines"], "covered_lines", label
        )
        if err is not None or covered_lines is None:
            return None, None, err

        num_statements, err = cls._validate_non_negative_int(
            section["num_statements"], "num_statements", label
        )
        if err is not None or num_statements is None:
            return None, None, err

        if covered_lines > num_statements:
            return (
                None,
                None,
                f"{label}: 'covered_lines' ({covered_lines}) exceeds 'num_statements' ({num_statements}).",
            )

        return covered_lines, num_statements, None

    @classmethod
    def _parse_file_entry(
        cls,
        file_path: str,
        file_data: Dict[str, Any],
    ) -> Tuple[Optional[FileCoverageMetrics], Optional[str]]:
        """Parses telemetry for a single file entry in coverage.json."""
        summary = file_data.get("summary")
        if not isinstance(summary, dict):
            return None, f"Invalid coverage entry for '{file_path}': missing or non-dict 'summary'."

        covered_lines, num_statements, err = cls._validate_line_counts(
            summary, f"Invalid coverage entry for '{file_path}'"
        )
        if err is not None or covered_lines is None or num_statements is None:
            return None, err

        missing_lines = int(summary.get("missing_lines", 0))
        excluded_lines = int(summary.get("excluded_lines", 0))

        num_branches = int(summary.get("num_branches", 0))
        covered_branches = int(summary.get("covered_branches", 0))
        missing_branches = int(summary.get("missing_branches", 0))

        # EX-03 (OD-EX-02 = A): pure line coverage ratio (covered_lines / num_statements).
        line_coverage = cls._compute_percentage(covered_lines, num_statements)
        branch_coverage = cls._compute_percentage(covered_branches, num_branches)

        executed_lines = tuple(int(x) for x in file_data.get("executed_lines", []) if isinstance(x, (int, float)))
        missing_line_numbers = tuple(int(x) for x in file_data.get("missing_lines", []) if isinstance(x, (int, float)))

        return FileCoverageMetrics(
            file_path=file_path,
            covered_lines=covered_lines,
            num_statements=num_statements,
            missing_lines=missing_lines,
            excluded_lines=excluded_lines,
            line_coverage=line_coverage,
            num_branches=num_branches,
            covered_branches=covered_branches,
            missing_branches=missing_branches,
            branch_coverage=branch_coverage,
            executed_lines=executed_lines,
            missing_line_numbers=missing_line_numbers,
        ), None

    @staticmethod
    def _compute_percentage(numerator: int, denominator: int) -> float:
        """Computes percentage avoiding division by zero."""
        if denominator <= 0:
            return 0.0
        return round((numerator / denominator) * 100.0, 2)

    @classmethod
    def parse_baseline_coverage_map(
        cls,
        json_path: Union[Path, str],
        exit_code: int = 0,
        ignored_test_files: Sequence[Path] = (),
        strip_prefix: str = "/workspace/src/",
        known_repo_files: Optional[Sequence[Union[Path, str]]] = None,
    ) -> BaselineCoverageMap:
        """
        Parses per-line dynamic coverage contexts from a coverage.json report produced
        with ``--cov-context=test`` and ``[json] show_contexts = true`` (A-11c).
        """
        path = Path(json_path)
        if not path.is_file():
            return BaselineCoverageMap(
                files=(),
                exit_code=exit_code,
                collection_failed=(exit_code == 2),
                ignored_test_files=tuple(ignored_test_files),
            )

        try:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, ValueError):
            return BaselineCoverageMap(
                files=(),
                exit_code=exit_code,
                collection_failed=(exit_code == 2),
                ignored_test_files=tuple(ignored_test_files),
            )

        files_dict = data.get("files", {}) if isinstance(data, dict) else {}
        if not isinstance(files_dict, dict):
            files_dict = {}

        def _normalize_known_path(raw: Union[Path, str]) -> str:
            norm = str(raw).replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            return norm

        known_set: Optional[set[str]] = None
        if known_repo_files is not None:
            known_set = {_normalize_known_path(p) for p in known_repo_files}

        def _strip_mount_prefix(raw: str) -> str:
            norm = raw.replace("\\", "/")
            if strip_prefix and norm.startswith(strip_prefix):
                norm = norm[len(strip_prefix):]
            elif strip_prefix == "/workspace/src/" and norm.startswith("src/"):
                # Disambiguate leading 'src/' against known_repo_files when available (EX-07).
                if known_set is not None:
                    if norm not in known_set and norm[4:] in known_set:
                        norm = norm[4:]
                else:
                    # Fallback when known_repo_files is not supplied.
                    norm = norm[4:]
            while norm.startswith("./"):
                norm = norm[2:]
            return norm

        parsed_files: List[SymbolCoverageContexts] = []
        for raw_file_path in sorted(files_dict.keys()):
            entry = files_dict[raw_file_path]
            if not isinstance(entry, dict):
                continue
            norm_key = _strip_mount_prefix(str(raw_file_path))

            contexts_raw = entry.get("contexts", {})
            line_pairs: List[Tuple[int, Tuple[str, ...]]] = []
            if isinstance(contexts_raw, dict):
                for line_key, ctx_list in contexts_raw.items():
                    try:
                        line_no = int(line_key)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(ctx_list, list):
                        # EX-07 (OD-EX-02 = A): drop empty/whitespace-only coverage contexts.
                        ctxs = tuple(
                            _strip_mount_prefix(c)
                            for c in ctx_list
                            if isinstance(c, str) and c.strip()
                        )
                        if ctxs:
                            line_pairs.append((line_no, ctxs))
            line_pairs.sort(key=lambda pair: pair[0])
            missing_lines_val: Optional[Tuple[int, ...]] = None
            if "missing_lines" in entry and isinstance(entry["missing_lines"], list):
                missing_lines_val = tuple(
                    sorted(
                        {
                            int(ln)
                            for ln in entry["missing_lines"]
                            if isinstance(ln, int) and not isinstance(ln, bool)
                        }
                    )
                )
            parsed_files.append(
                SymbolCoverageContexts(
                    file_path=Path(norm_key),
                    line_contexts=tuple(line_pairs),
                    missing_lines=missing_lines_val,
                )
            )

        return BaselineCoverageMap(
            files=tuple(parsed_files),
            exit_code=exit_code,
            collection_failed=(exit_code == 2),
            ignored_test_files=tuple(ignored_test_files),
        )
