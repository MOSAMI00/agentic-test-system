"""DFR-WP-11 tests: deterministic line-independent symbol_id, old-checkpoint compatibility, optional extract_dependencies."""

from pathlib import Path
from agentic_test.core.models import SymbolContract, SymbolType


def test_dfr_wp11_symbol_id_deterministic_and_line_independent() -> None:
    from agentic_test.core.models import compute_symbol_id

    id1 = compute_symbol_id(Path("src/pkg/mod.py"), "pkg.mod.add", SymbolType.FUNCTION)
    id2 = compute_symbol_id(Path("src/pkg/mod.py"), "pkg.mod.add", SymbolType.FUNCTION)
    id3 = compute_symbol_id(Path("src/pkg/mod.py"), "pkg.mod.sub", SymbolType.FUNCTION)
    id4 = compute_symbol_id(Path("src/pkg/mod.py"), "pkg.mod.add", SymbolType.CLASS)
    assert id1 == id2
    assert id1.startswith("sym-")
    assert len(id1) == 20
    assert id1 != id3
    assert id1 != id4


def test_dfr_wp11_old_checkpoint_without_symbol_id_loads() -> None:
    legacy_json = (
        '{"qualified_name":"pkg.add","symbol_type":"FUNCTION","file_path":"src/pkg.py",'
        '"line_range":[1,5],"signature":"def add(a, b)"}'
    )
    sc = SymbolContract.model_validate_json(legacy_json)
    assert sc.symbol_id == ""
    assert sc.dependencies == ()


def test_dfr_wp11_include_dependencies_flag_off_by_default() -> None:
    from agentic_test.analysis.service import AnalysisService

    svc_default = AnalysisService()
    assert svc_default._include_dependencies is False
    svc_on = AnalysisService(include_dependencies=True)
    assert svc_on._include_dependencies is True
