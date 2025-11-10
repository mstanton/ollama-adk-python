"""Ollama-ADK Integration Platform.

This package provides seamless integration between Ollama's local LLM
inference capabilities and Google's Agent Development Kit (ADK) Python framework.
"""

from .provider import OllamaADKProvider, LLMResponse
from .core.config import OllamaConfig, OllamaADKSettings
from .core.exceptions import (
    OllamaADKException,
    OllamaConnectionError,
    OllamaModelError,
    OllamaInferenceError,
    OllamaTimeoutError,
    ContextWindowExceededError,
    RateLimitExceededError,
    CircuitBreakerOpenError,
)
from .models.registry import ModelRegistry, ModelMetadata

__version__ = "0.1.0"

__all__ = [
    # Main provider
    "OllamaADKProvider",
    "LLMResponse",
    # Configuration
    "OllamaConfig",
    "OllamaADKSettings",
    # Model registry
    "ModelRegistry",
    "ModelMetadata",
    # Exceptions
    "OllamaADKException",
    "OllamaConnectionError",
    "OllamaModelError",
    "OllamaInferenceError",
    "OllamaTimeoutError",
    "ContextWindowExceededError",
    "RateLimitExceededError",
    "CircuitBreakerOpenError",
]
