"""
Generation-local exceptions for cognitive test generation.
Shared LLM gateway/protocol exceptions are re-exported from core.protocols.llm
to preserve Layer-3 horizontal isolation and object identity.
Iteration 1.4 Component Architecture.
"""

from agentic_test.core.protocols.llm import (
    LLMCommunicationError as LLMCommunicationError,
    LLMNonRetryableRequestError as LLMNonRetryableRequestError,
    LLMRefusalError as LLMRefusalError,
    LLMRunAbortError as LLMRunAbortError,
    LLMTransportError as LLMTransportError,
    SchemaValidationError as SchemaValidationError,
)


class GenerationError(Exception):
    """Base exception for all test generation errors."""
    pass


class ContextBudgetExceededError(GenerationError):
    """Raised when prompt assembly exceeds the maximum allowable token budget even after pruning."""
    pass
