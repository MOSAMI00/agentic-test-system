"""DFR-WP-15 W4-2 tests: default model openrouter/deepseek/deepseek-v4-flash (row 19, OD-DFR-DEFGE02)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agentic_test.cli.service_factory import ConfigurationError, default_create_workflow_engine
from agentic_test.generation.litellm_service import LiteLLMService

_DEFAULT_MODEL = "openrouter/deepseek/deepseek-v4-flash"
_ENV_VARS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "AGENTIC_TEST_OPENROUTER_API_KEY",
    "AGENTIC_TEST_API_KEY",
    "AGENTIC_TEST_LLM_MODEL",
    "LLM_MODEL",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_test.core.config import settings

    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "gemini_api_key", None)
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    monkeypatch.setattr(settings, "openrouter_api_key", None)
    monkeypatch.setattr(settings, "llm_model", None)


def _fake_services() -> tuple[MagicMock, MagicMock]:
    fake_val = MagicMock()
    fake_exec = MagicMock()
    fake_exec._sandbox_manager = MagicMock()
    return fake_val, fake_exec


def test_dfr_wp15_default_model_exact_string(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-fake-only")
    fake_val, fake_exec = _fake_services()
    engine = default_create_workflow_engine(
        db_path=tmp_path / "test.db",
        repo_path=tmp_path,
        offline=False,
        validation_pipeline=fake_val,
        execution_service=fake_exec,
    )
    assert engine.generation_service is not None
    gen_llm = engine.generation_service._llm_service
    assert isinstance(gen_llm, LiteLLMService)
    assert gen_llm.model == _DEFAULT_MODEL


def test_dfr_wp15_model_override_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-fake-only")
    fake_val, fake_exec = _fake_services()
    engine = default_create_workflow_engine(
        db_path=tmp_path / "test.db",
        repo_path=tmp_path,
        offline=False,
        model="gpt-4o",
        validation_pipeline=fake_val,
        execution_service=fake_exec,
    )
    assert engine.generation_service is not None
    gen_llm = engine.generation_service._llm_service
    assert isinstance(gen_llm, LiteLLMService)
    assert gen_llm.model == "gpt-4o"


def test_dfr_wp15_missing_openrouter_key_fails_live_not_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    fake_val, fake_exec = _fake_services()
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        default_create_workflow_engine(
            db_path=tmp_path / "live.db",
            repo_path=tmp_path,
            offline=False,
            validation_pipeline=fake_val,
            execution_service=fake_exec,
        )

    # Offline mode must still succeed without any API key
    offline_engine = default_create_workflow_engine(
        db_path=tmp_path / "off.db",
        repo_path=tmp_path,
        offline=True,
    )
    assert offline_engine is not None


def test_dfr_wp15_gemini_only_error_message_no_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OD-DFR-KEYMSG (AUD-01): clear message when only GEMINI_API_KEY is present."""
    _clear_env(monkeypatch)
    fake_secret = "AIzaSyFakeSecretValueForTesting1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    fake_val, fake_exec = _fake_services()
    with pytest.raises(ConfigurationError) as exc_info:
        default_create_workflow_engine(
            db_path=tmp_path / "gemini_only.db",
            repo_path=tmp_path,
            offline=False,
            validation_pipeline=fake_val,
            execution_service=fake_exec,
        )
    msg = str(exc_info.value)
    assert "openrouter/deepseek/deepseek-v4-flash" in msg
    assert "OPENROUTER_API_KEY" in msg
    assert "AGENTIC_TEST_OPENROUTER_API_KEY" in msg
    assert "AGENTIC_TEST_API_KEY" in msg
    assert "GEMINI_API_KEY" in msg
    assert "--model" in msg
    assert fake_secret not in msg

    # Offline mode still needs no key
    offline_engine = default_create_workflow_engine(
        db_path=tmp_path / "gemini_off.db",
        repo_path=tmp_path,
        offline=True,
    )
    assert offline_engine is not None
