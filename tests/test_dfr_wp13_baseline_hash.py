"""DFR-WP-13 P6 tests: optional backward-compatible source_tree_hash on BaselineCoverageMap (row 16f)."""

from agentic_test.core.models import BaselineCoverageMap


def test_dfr_wp13_baseline_coverage_map_source_tree_hash_optional() -> None:
    legacy_json = '{"files":[],"exit_code":0,"collection_failed":false,"ignored_test_files":[]}'
    m_old = BaselineCoverageMap.model_validate_json(legacy_json)
    assert m_old.source_tree_hash == ""

    m_new = BaselineCoverageMap(source_tree_hash="abc123")
    assert m_new.source_tree_hash == "abc123"
