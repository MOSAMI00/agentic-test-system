"""
Shared pytest configuration and test-environment isolation.
"""

import os

# Typer reads GITHUB_ACTIONS at import time to force ANSI terminal output.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"

import pytest

from agentic_test.core.config import settings

PROVIDER_KEY_ENV_VARS: tuple[str, ...] = (
    "OPENROUTER_API_KEY",
    "AGENTIC_TEST_OPENROUTER_API_KEY",
    "AGENTIC_TEST_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "AGENTIC_TEST_OPENAI_API_KEY",
    "AGENTIC_TEST_GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AGENTIC_TEST_ANTHROPIC_API_KEY",
)

SETTINGS_KEY_ATTRS: tuple[str, ...] = (
    "openai_api_key",
    "gemini_api_key",
    "anthropic_api_key",
    "openrouter_api_key",
)


@pytest.fixture(autouse=True)
def _isolate_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all provider API key env vars and loaded settings keys so tests are host-independent."""
    for env_var in PROVIDER_KEY_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    for attr in SETTINGS_KEY_ATTRS:
        monkeypatch.setattr(settings, attr, None)
