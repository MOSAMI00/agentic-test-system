"""
Generation-local exceptions for cognitive test generation.
Iteration 1.4 Component Architecture.
"""


class GenerationError(Exception):
    """Base exception for all test generation errors."""
    pass


class LLMCommunicationError(GenerationError):
    """Raised when communication with an LLM service fails or times out."""
    pass


class LLMRunAbortError(LLMCommunicationError):
    """Run-wide terminal failure (auth, privacy, missing key, budget) — abort generation."""
    pass


class LLMRefusalError(LLMCommunicationError):
    """Per-symbol terminal refusal from the model — quarantine symbol without repair."""
    pass


class LLMTransportError(LLMCommunicationError):
    """Per-symbol transport failure after exhausting bounded retries — quarantine without repair."""
    pass


class LLMNonRetryableRequestError(LLMCommunicationError):
    """Deterministic client/request error (4xx excluding 429) — do not retry."""
    pass


class SchemaValidationError(GenerationError):
    """Raised when LLM output violates the required structured schema or is unparseable."""
    pass


class ContextBudgetExceededError(GenerationError):
    """Raised when prompt assembly exceeds the maximum allowable token budget even after pruning."""
    pass
