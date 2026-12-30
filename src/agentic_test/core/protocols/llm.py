"""
Formal protocol defining Large Language Model (LLM) cognitive services.
Stage 3 Section 4.4.2.3 Listing 4.3.
"""

from typing import Protocol, Type, TypeVar, runtime_checkable
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMCommunicationError(Exception):
    """Raised when communication with an LLM service fails or times out."""


class LLMRunAbortError(LLMCommunicationError):
    """Run-wide terminal failure (auth, privacy, missing key, budget) — abort run."""


class LLMRefusalError(LLMCommunicationError):
    """Per-symbol terminal refusal from the model — quarantine symbol without repair."""


class LLMTransportError(LLMCommunicationError):
    """Per-symbol transport failure after exhausting bounded retries — quarantine without repair."""


class LLMNonRetryableRequestError(LLMCommunicationError):
    """Deterministic client/request error (4xx excluding 429) — do not retry."""


class SchemaValidationError(Exception):
    """Raised when LLM output violates the required structured schema or is unparseable."""


@runtime_checkable
class LLMService(Protocol):
    """
    Formal protocol providing cognitive synthesis and classification services.
    Enforces structured output parsing, token estimation, and timeout handling.
    Stage 3 Listing 4.3.
    """

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[T],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> T:
        """
        Transmits prompt to cognitive model and parses response into validated schema.

        :param prompt: Formatted contextual prompt.
        :param system_instruction: Guiding behavioral system prompt.
        :param response_schema: Pydantic model enforcing JSON schema compliance.
        :param temperature: Sampling temperature (0.0 for deterministic code).
        :param max_tokens: Maximum completion token ceiling.
        :return: Validated Pydantic instance of response_schema.
        """
        ...

    def estimate_tokens(self, text: str) -> int:
        """
        Computes estimated token count for text using target model tokenizers.

        :param text: Text string to analyze.
        :return: Integer count of estimated tokens.
        """
        ...
