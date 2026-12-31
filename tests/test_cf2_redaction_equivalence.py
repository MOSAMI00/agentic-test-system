"""CF-2 tests: all 14 c7f9cc6 token rules (standalone + prefixed), near-misses, and prefilter equivalence."""

import pytest

from agentic_test.core.redaction import _SECRET_RULES, _mask_pem_blocks, mask_secrets


def _unprefiltered_mask(text: str) -> str:
    sanitized = _mask_pem_blocks(text)
    for pattern, replacement in _SECRET_RULES:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


_FOURTEEN_TOKEN_CASES: list[tuple[str, str]] = [
    ("aws_akia", "AKIA" + "0" * 16),
    ("google_aiza", "AIza" + "a" * 35),
    ("github_pat", "github_pat_" + "a" * 24),
    ("github_ghp", "ghp_" + "a" * 36),
    ("anthropic_sk_ant", "sk-ant-" + "a" * 16),
    ("openrouter_sk_or", "sk-or-v1-" + "a" * 16),
    ("openai_sk", "sk-live-" + "a" * 24),
    ("slack_xoxb", "xoxb-" + "1" * 16),
    ("stripe_sk_live", "sk_live_" + "a" * 24),
    ("npm", "npm_" + "a" * 24),
    ("pypi", "pypi-" + "a" * 24),
    ("huggingface", "hf_" + "a" * 24),
    ("twilio_sk", "SK" + "a0" * 16),
    ("jwt", "eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10),
]


@pytest.mark.parametrize(("label", "token"), _FOURTEEN_TOKEN_CASES, ids=[c[0] for c in _FOURTEEN_TOKEN_CASES])
def test_cf2_standalone_and_prefixed_14_rules(label: str, token: str) -> None:
    assert mask_secrets(token) == "[REDACTED_SECRET]", label
    assert mask_secrets(f"dep_{token}") == "dep_[REDACTED_SECRET]", label


@pytest.mark.parametrize(
    "text",
    [
        "task-1234",
        "risk-assessment-notes",
        "task-01234567890123456789",
        "disk_cache_12345678901234567890",
        "plain_identifier_without_secrets",
    ],
)
def test_cf2_near_misses_stay_unchanged(text: str) -> None:
    assert mask_secrets(text) == text


_EQUIVALENCE_CORPUS: list[str] = (
    [tok for _, tok in _FOURTEEN_TOKEN_CASES]
    + [f"dep_{tok}" for _, tok in _FOURTEEN_TOKEN_CASES]
    + [
        "postgres://admin:secretpass123@db.local:5432/app",
        "AUTHORIZATION: basic dXNlcjpwYXNzMTIzNA==",
        "authorization: Token abcd1234efgh5678",
        "Authorization: BeArEr eyJhbGciOiJIUzI1NiJ9.payload1234567890",
        "AccountKey=ABCDEFGHIJKLMNOPQRSTUVWX==",
        "API_KEY='supersecretvalue1234'",
        "export password=mysecretpassword123",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
        "overlap dep_sk_live_" + "a" * 24 + " and token=sk-ant-" + "b" * 16 + " end",
        "mixed case kEy='myMixedCaseSecret123' and bEaReR " + "x" * 24,
        "task-1234 risk-assessment-notes plain text",
        "",
    ]
)


def test_cf2_prefilter_matches_unprefiltered_reference_exactly() -> None:
    for sample in _EQUIVALENCE_CORPUS:
        expected = _unprefiltered_mask(sample)
        actual = mask_secrets(sample)
        assert actual == expected, f"Mismatch on {sample!r}: actual={actual!r} expected={expected!r}"
        # Repeated application idempotence
        assert mask_secrets(actual) == _unprefiltered_mask(expected)
