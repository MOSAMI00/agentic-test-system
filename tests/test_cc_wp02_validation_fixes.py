"""
CC-WP-02 regression tests (CC-VA-01, CC-VA-02).
"""

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.validation.collection import CollectionValidator
from agentic_test.validation.pipeline import ValidationPipeline
from agentic_test.validation.security import SecurityValidator
from agentic_test.validation.syntax import SyntaxValidator


def _make_candidate(code: str = "def test_ok():\n    assert 1 == 1\n") -> TestCandidate:
    return TestCandidate(
        candidate_id="cand-wp02",
        run_id="run-wp02",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_sample.py"),
        candidate_code=code,
    )


def test_cc_va01_rejects_partial_static_validators() -> None:
    mock_coll = MagicMock(spec=CollectionValidator)
    pipeline = ValidationPipeline(
        validators=[SyntaxValidator()],
        collection_validator=mock_coll,
    )
    out_cand, result = pipeline.validate_candidate(_make_candidate())
    assert out_cand.validation_status == ValidationStatus.QUARANTINED
    assert result.passed is False
    mock_coll.validate.assert_not_called()


def test_cc_va01_rejects_collection_validator_in_validators() -> None:
    mock_coll = MagicMock(spec=CollectionValidator)
    with pytest.raises(ValueError, match="CollectionValidator"):
        ValidationPipeline(
            validators=[SyntaxValidator(), SecurityValidator(), mock_coll]
        )


def test_cc_va01_rejects_conflicting_collection_config() -> None:
    mock_coll = MagicMock(spec=CollectionValidator)
    mock_sandbox = MagicMock()
    with pytest.raises(ValueError, match="collection_validator"):
        ValidationPipeline(
            collection_validator=mock_coll,
            sandbox_manager=mock_sandbox,
        )


@pytest.mark.parametrize("bad_flag", ["true", "yes", 1, False, None])
def test_cc_va01_requires_bool_true_static_gates(bad_flag: object) -> None:
    validator = CollectionValidator(sandbox_manager=MagicMock())
    result = validator.validate(_make_candidate(), static_gates_passed=bad_flag)  # type: ignore[arg-type]
    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION


def test_cc_va02_allows_int_buffering_keeps_non_int_blocked() -> None:
    sec = SecurityValidator()
    safe_res = sec.validate(
        _make_candidate("from pathlib import Path\ndef test_r():\n    Path('x').open('r', -1)\n")
    )
    assert safe_res.passed is True

    for bad_code in (
        "from pathlib import Path\ndef test_bw():\n    Path('x').open('r', 'w')\n",
        "from pathlib import Path\ndef test_w():\n    Path('x').open('w', -1)\n",
        "from pathlib import Path\ndef test_kw():\n    Path('x').open(mode='a')\n",
    ):
        bad_res = sec.validate(_make_candidate(bad_code))
        assert bad_res.passed is False, f"Expected rejection for: {bad_code}"
