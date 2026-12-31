"""
Shared linear-time secret redaction helpers (Layer 2 core).
Extracted verbatim from generation/context.py for cross-component reuse
without violating Layer-3 horizontal isolation.
"""

import re
from typing import List, Tuple

_PEM_BEGIN_PREFIX = "-----BEGIN "
_PEM_BEGIN_SUFFIX = "PRIVATE KEY-----"
_PEM_END_PREFIX = "-----END "
_PEM_END_SUFFIX = "PRIVATE KEY-----"


def _mask_pem_blocks(text: str) -> str:
    """Single-pass O(n) PEM private key block redactor; masks unterminated BEGIN to EOF."""
    if _PEM_BEGIN_PREFIX not in text:
        return text
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        b_start = text.find(_PEM_BEGIN_PREFIX, pos)
        if b_start == -1:
            out.append(text[pos:])
            break
        b_end = text.find(_PEM_BEGIN_SUFFIX, b_start + len(_PEM_BEGIN_PREFIX))
        if b_end == -1:
            out.append(text[pos:])
            break
        header_mid = text[b_start + len(_PEM_BEGIN_PREFIX) : b_end]
        if not all(ch.isdigit() or ch == " " or ("A" <= ch <= "Z") for ch in header_mid):
            out.append(text[pos : b_start + len(_PEM_BEGIN_PREFIX)])
            pos = b_start + len(_PEM_BEGIN_PREFIX)
            continue
        out.append(text[pos:b_start])
        out.append("[REDACTED_SECRET]")
        after_header = b_end + len(_PEM_BEGIN_SUFFIX)
        e_start = text.find(_PEM_END_PREFIX, after_header)
        if e_start == -1:
            pos = n
            break
        e_end = text.find(_PEM_END_SUFFIX, e_start + len(_PEM_END_PREFIX))
        if e_end == -1:
            pos = n
            break
        end_mid = text[e_start + len(_PEM_END_PREFIX) : e_end]
        if not all(ch.isdigit() or ch == " " or ("A" <= ch <= "Z") for ch in end_mid):
            pos = n
            break
        pos = e_end + len(_PEM_END_SUFFIX)
    return "".join(out)


_SECRET_RULES: List[Tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]{0,15}://[^:/\s@]{1,256}:)([^@/\s]{1,256})(@)"),
        r"\1[REDACTED_SECRET]\3",
    ),
    (re.compile(r"(?:(?<=_)|\b)(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)AIza[0-9A-Za-z_\-]{35}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)github_pat_[0-9A-Za-z_]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)gh[pousr]_[0-9A-Za-z]{36,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)sk-ant-[0-9A-Za-z_\-]{10,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)sk-or-v1-[0-9A-Za-z_\-]{10,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)sk-[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)xox[baprs]-[0-9A-Za-z\-]{10,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)[sr]k_live_[0-9A-Za-z]{16,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)npm_[0-9A-Za-z]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)pypi-[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)hf_[0-9A-Za-z]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?:(?<=_)|\b)SK[0-9a-fA-F]{32}\b"), "[REDACTED_SECRET]"),
    (
        re.compile(r"(?:(?<=_)|\b)eyJ[0-9A-Za-z_\-]{8,}\.eyJ[0-9A-Za-z_\-]{8,}\.[0-9A-Za-z_\-]{8,}\b"),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*(?:basic|token)\s+)([0-9A-Za-z_\-\.=+/]{8,})"),
        r"\1[REDACTED_SECRET]",
    ),
    (re.compile(r"(?i)\bbearer\s+[0-9A-Za-z_\-\.]{20,}"), "[REDACTED_SECRET]"),
    (
        re.compile(r"(?i)(accountkey\s*=\s*)([0-9A-Za-z+/=]{16,})"),
        r"\1[REDACTED_SECRET]",
    ),
    (
        re.compile(
            r"""(?i)((?:['"]?(?:api[_-]?key|client[_-]?secret|secret|password|access[_-]?token|auth[_-]?token|token)['"]?)\s*[:=]\s*['"])([^'"\n]{8,})(['"])"""
        ),
        r"\1[REDACTED_SECRET]\3",
    ),
    (
        re.compile(
            r"""(?im)((?:^|[\s;])(?:export\s+)?(?:api[_-]?key|client[_-]?secret|secret|password|access[_-]?token|auth[_-]?token|token)\s*=\s*)([^\s'"\n;,]{8,})"""
        ),
        r"\1[REDACTED_SECRET]",
    ),
]

_RULE_TRIGGERS: Tuple[Tuple[Tuple[str, ...], bool], ...] = (
    (("://",), False),
    (("AKIA", "ASIA", "AROA", "AIDA"), False),
    (("AIza",), False),
    (("github_pat_",), False),
    (("ghp_", "gho_", "ghu_", "ghs_", "ghr_"), False),
    (("sk-ant-",), False),
    (("sk-or-v1-",), False),
    (("sk-",), False),
    (("xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-"), False),
    (("sk_live_", "rk_live_"), False),
    (("npm_",), False),
    (("pypi-",), False),
    (("hf_",), False),
    (("SK",), False),
    (("eyJ",), False),
    (("authorization",), True),
    (("bearer",), True),
    (("accountkey",), True),
    (("key", "secret", "password", "token"), True),
    (("key", "secret", "password", "token"), True),
)

SECRET_PATTERNS: List[re.Pattern[str]] = [pattern for pattern, _ in _SECRET_RULES]


def mask_secrets(text: str) -> str:
    """
    Sanitizes string by replacing detected secret values with [REDACTED_SECRET]
    while preserving assignment targets and non-secret URL components.
    """
    sanitized = _mask_pem_blocks(text)
    lowered: str | None = None
    for (pattern, replacement), (triggers, case_insensitive) in zip(_SECRET_RULES, _RULE_TRIGGERS):
        if case_insensitive:
            if lowered is None:
                lowered = sanitized.lower()
            if not any(t in lowered for t in triggers):
                continue
        else:
            if not any(t in sanitized for t in triggers):
                continue
        updated = pattern.sub(replacement, sanitized)
        if updated != sanitized:
            sanitized = updated
            if case_insensitive:
                lowered = sanitized.lower()
    return sanitized
