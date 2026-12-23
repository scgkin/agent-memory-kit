"""Agent Memory Kit: auditable long-term memory for AI agents."""

from .core import (AgentMemory, ContextPack, MemoryItem, SecretDetected,
                   estimate_tokens, score_memory, tokenize)

__version__ = "0.3.8"
__all__ = ["AgentMemory", "ContextPack", "MemoryItem", "estimate_tokens", "score_memory", "tokenize", "SecretDetected", "__version__"]
