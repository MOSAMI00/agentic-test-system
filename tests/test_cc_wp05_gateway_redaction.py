"""
CC-WP-05 regression tests (CC-GE-02 defensive gateway mask_secrets, CC-GE-03 mask qualified_name/file_path).
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import BaseModel

from agentic_test.core.models import SymbolContract, SymbolType
from agentic_test.core.redaction import mask_secrets
from agentic_test.generation.context import ContextAssembler
from agentic_test.generation.litellm_service import LiteLLMService


class _EchoSchema(BaseModel):
    ok: bool


def test_cc_ge02_gateway_masks_secrets_in_system_and_user_messages() -> None:
    fake_sk = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    fake_gh = "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig1234567890"
    fake_db = "postgresql://admin:Sup3rS3cret!@db.internal:5432/app"
    fake_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQ==\n-----END PRIVATE KEY-----"

    captured_messages: list[dict[str, str]] = []

    def _fake_completion(**kwargs: object) -> object:
        msgs = kwargs["messages"]
        assert isinstance(msgs, list)
        captured_messages.extend(msgs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"ok": true}', refusal=None),
                    finish_reason="stop",
                )
            ]
        )

    service = LiteLLMService(
        model="ollama/local-test",
        api_key="dummy",
        allow_external_transmission=False,
    )
    with patch("agentic_test.generation.litellm_service.litellm.completion", side_effect=_fake_completion):
        result = service.generate_structured(
            prompt=f"user {fake_sk} {fake_gh} {fake_jwt} {fake_db} {fake_pem}",
            system_instruction=f"sys {fake_sk} {fake_gh}",
            response_schema=_EchoSchema,
        )

    assert result.ok is True
    assert len(captured_messages) == 2
    sys_content = captured_messages[0]["content"]
    usr_content = captured_messages[1]["content"]
    for secret in (fake_sk, fake_gh):
        assert secret not in sys_content
    for secret in (fake_sk, fake_gh, fake_jwt, "Sup3rS3cret!", "BEGIN PRIVATE KEY"):
        assert secret not in usr_content
    # Idempotency check
    assert mask_secrets(usr_content) == usr_content
    assert mask_secrets(sys_content) == sys_content


def test_cc_ge03_context_masks_qualified_name_and_file_path() -> None:
    fake_sk = "sk-" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4"
    sym = SymbolContract(
        qualified_name=f"pkg.{fake_sk}.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path(f"src/{fake_sk}/mod.py"),
        line_range=(1, 3),
        signature="def fn() -> int",
    )
    assembler = ContextAssembler()
    text = assembler._build_prompt_text(
        target_symbol=sym,
        diff_content="",
        source_code="def fn() -> int:\n    return 1\n",
        dependencies=(),
        test_samples=(),
    )
    assert fake_sk not in text
    assert "[REDACTED" in text
