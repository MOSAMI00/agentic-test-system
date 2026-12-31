"""CF-1 tests: _retry_after_delay accepts any collections.abc.Mapping (including httpx.Headers)."""

from collections.abc import Iterator, Mapping
from typing import Any
import pytest

import httpx

from agentic_test.generation.litellm_service import BACKOFF_CAP_SECONDS, _retry_after_delay


class _CustomHeaders(Mapping[str, str]):
    """Read-only non-dict Mapping mirroring provider header objects."""

    def __init__(self, data: dict[str, str]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> str:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class _FakeResponse:
    def __init__(self, headers: Any) -> None:
        self.headers = headers


class _FakeErr(Exception):
    def __init__(self, headers: Any = None, response: Any = None) -> None:
        super().__init__("rate limited")
        self.headers = headers
        self.response = response


def test_cf1_a_nondict_mapping_on_err_headers() -> None:
    err = _FakeErr(headers=_CustomHeaders({"Retry-After": "3.5"}))
    assert _retry_after_delay(err, 1.0) == 3.5


def test_cf1_b_nondict_mapping_on_err_response_headers() -> None:
    err = _FakeErr(response=_FakeResponse(headers=_CustomHeaders({"rEtRy-aFtEr": "3.5"})))
    assert _retry_after_delay(err, 1.0) == 3.5


def test_cf1_c_real_httpx_headers_and_response() -> None:
    resp = httpx.Response(429, headers=httpx.Headers({"Retry-After": "2.5"}))
    err = _FakeErr(response=resp)
    assert _retry_after_delay(err, 1.0) == 2.5


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0.0),
        ("99", BACKOFF_CAP_SECONDS),
        ("-5", 1.0),
        ("not-a-number", 1.0),
        ("nan", 1.0),
        ("inf", 1.0),
        ("Wed, 21 Oct 2015 07:28:00 GMT", 1.0),
    ],
)
def test_cf1_d_edge_values_preserve_behavior(raw: str, expected: float) -> None:
    err = _FakeErr(headers={"Retry-After": raw})
    assert _retry_after_delay(err, 1.0) == expected
