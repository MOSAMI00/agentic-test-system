"""
Coverage and safety tests for shared linear-time secret redaction (core/redaction.py).
Uses synthetic fake credentials only.
"""

import pytest

from agentic_test.core.redaction import mask_secrets

_FAKE_CREDENTIALS = [
    ("jwt", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
    ("stripe_sk_live", "sk_live_FAKE1234567890ABCDEFGHIJ"),
    ("stripe_rk_live", "rk_live_FAKE1234567890ABCDEFGHIJ"),
    ("auth_basic", "Authorization: Basic dXNlcjpwYXNzMTIzNDU2Nzg5MA=="),
    ("auth_bearer", "Authorization: Bearer FAKEBEARERTOKEN1234567890ABCDEF"),
    ("auth_token", "Authorization: Token FAKETOKEN1234567890ABCDEF"),
    ("postgres_url", "postgres://app:FakePass1234@db.local:5432/main"),
    ("amqp_url", "amqp://rabbit:FakeAmqpPass@mq.local:5672/vh"),
    ("redis_url", "redis://default:FakeRedisPass@cache.local:6379/0"),
    ("client_secret_code", 'client_secret = "FakeClientSecret123!"'),
    ("token_code", 'token = "FakeTokenValue12345!"'),
    ("password_code", 'password = "FakePassword12345!"'),
    ("json_secret", '{"client_secret": "FakeJsonSecret12345"}'),
    ("dotenv_password", "PASSWORD=FakeEnvPassword12345"),
    ("dotenv_token", "TOKEN=FakeEnvToken123456789"),
    ("export_api_key", "export API_KEY=FakeExportKey12345678"),
    ("npm_token", "npm_FAKE1234567890ABCDEFGHIJKLMN123456"),
    ("pypi_token", "pypi-AgEIcHlwaS5vcmcCJFAKE1234567890ABCDEFGH"),
    ("hf_token", "hf_FAKE1234567890ABCDEFGHIJKLMNOPQRST"),
    ("azure_account_key", "AccountKey=FAKEAZUREKEY1234567890ABCDEFGHIJKLMNOP=="),
    ("twilio_sid_key", "SK0123456789abcdef0123456789abcdef"),
    ("pem_rsa", "-----BEGIN RSA PRIVATE KEY-----\nMIIEFAKEKEYBODY\n-----END RSA PRIVATE KEY-----"),
    ("aws_akia", "AKIAIOSFODNN7EXAMPLE"),
    ("google_aiza", "AIzaSyFAKE1234567890ABCDEFGHIJKLMNO1234"),
    ("github_pat", "github_pat_FAKE1234567890ABCDEFGHIJ"),
    ("ghp_token", "ghp_FAKEGITHUBTOKEN1234567890ABCDEFGH1234"),
    ("anthropic_sk", "sk-ant-FAKE1234567890"),
    ("openrouter_sk", "sk-or-v1-FAKE1234567890"),
    ("openai_sk", "sk-FAKEOPENAI1234567890ABCDEF"),
    ("slack_xoxb", "xoxb-FAKE1234567890-ABCDEFGH"),
    ("dotenv_client_secret", "CLIENT_SECRET=FakeDotenvClientSecret123"),
    ("export_token", "export AUTH_TOKEN=FakeExportAuthToken1234"),
]

_BENIGN_SAMPLES = [
    "1 passed in 0.05s",
    "tests/test_sample.py::test_add PASSED",
    "AssertionError: assert 4 == 5",
    "def add(a: int, b: int) -> int: return a + b",
    "commit b2aebcd0a3c4b0b2e17cf00f609139e9efd9335a",
    "version = '1.2.3'",
    "550e8400-e29b-41d4-a716-446655440000",
    "https://example.com/api/v1/items?page=2",
    "path = '/workspace/src/app.py'",
    "status_code = 200",
    "class TokenBucket: pass",
    "def test_hash_75ae5104461cfe141a0b43a28335803ceb5f68d6(): pass",
    "duration_sec = 0.42",
    "error_message = 'connection refused'",
    "E   ModuleNotFoundError: No module named 'numpy'",
    "E   NameError: name 'foo' is not defined",
    "from agentic_test.core.models import ExecutionEvidence",
    "pytest_cache_dir = '/tmp/.pytest_cache'",
    "sha256: 51079726f72ec71d7ad5d86532d7455167cc47db30f31bc939938e7524602e8a",
    "SKLearnClassifier(max_depth=3)",
]


@pytest.mark.parametrize("name,sample", _FAKE_CREDENTIALS)
def test_redaction_masks_all_fake_credentials(name: str, sample: str) -> None:
    masked = mask_secrets(sample)
    assert "[REDACTED_SECRET]" in masked, f"Failed to mask {name}"
    assert masked != sample, f"Output unchanged for {name}"


@pytest.mark.parametrize("sample", _BENIGN_SAMPLES)
def test_redaction_preserves_benign_samples(sample: str) -> None:
    assert mask_secrets(sample) == sample
