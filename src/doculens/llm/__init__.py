"""LLM abstraction: one Protocol, several providers, chosen by config.

The default provider is :class:`~doculens.llm.mock.MockLLM`, so importing this
package never implies a network call or an API key.
"""

from doculens.llm.base import (
    LLMBudgetExceededError,
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMTransportError,
    LLMValidationError,
    Message,
    Usage,
    assistant,
    system,
    user,
)
from doculens.llm.safety import DATA_FENCE, data_block, data_blocks, guarded_messages

__all__ = [
    "DATA_FENCE",
    "LLMBudgetExceededError",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTransportError",
    "LLMValidationError",
    "Message",
    "Usage",
    "assistant",
    "data_block",
    "data_blocks",
    "guarded_messages",
    "system",
    "user",
]
