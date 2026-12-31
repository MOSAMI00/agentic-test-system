"""
CC-EX-06 regression tests: FileCoverageMetrics and CoverageMetrics immutability.
"""

from types import MappingProxyType

import pytest

from agentic_test.execution.coverage import CoverageExtractor, FileCoverageMetrics


def test_cc_ex06_file_coverage_metrics_sequences_are_tuples() -> None:
    extractor = CoverageExtractor()
    metrics = extractor.parse_coverage_dict(
        {
            "files": {
                "src/a.py": {
                    "summary": {"covered_lines": 2, "num_statements": 3},
                    "executed_lines": [1, 2],
                    "missing_lines": [3],
                }
            }
        }
    )
    fm = metrics.files["src/a.py"]
    assert isinstance(fm.executed_lines, tuple)
    assert isinstance(fm.missing_line_numbers, tuple)
    assert fm.executed_lines == (1, 2)
    assert fm.missing_line_numbers == (3,)


def test_cc_ex06_coverage_metrics_files_mapping_is_immutable() -> None:
    extractor = CoverageExtractor()
    metrics = extractor.parse_coverage_dict(
        {
            "files": {
                "src/a.py": {
                    "summary": {"covered_lines": 1, "num_statements": 1},
                    "executed_lines": [1],
                    "missing_lines": [],
                }
            }
        }
    )
    assert isinstance(metrics.files, MappingProxyType)
    with pytest.raises(TypeError):
        metrics.files["src/b.py"] = FileCoverageMetrics(file_path="src/b.py")  # type: ignore[index]


def test_cc_ex06_empty_default_files_is_immutable_and_equals_empty_dict() -> None:
    extractor = CoverageExtractor()
    metrics = extractor.parse_coverage_dict({})
    assert isinstance(metrics.files, MappingProxyType)
    assert metrics.files == {}
    with pytest.raises(TypeError):
        metrics.files["x"] = FileCoverageMetrics(file_path="x")  # type: ignore[index]
