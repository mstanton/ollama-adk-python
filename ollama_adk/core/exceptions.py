"""Custom exceptions for Ollama-ADK integration."""


class OllamaADKException(Exception):
    """Base exception for Ollama-ADK integration."""
    pass


class OllamaConnectionError(OllamaADKException):
    """Raised when connection to Ollama server fails."""
    pass


class OllamaModelError(OllamaADKException):
    """Raised when model operation fails (not found, loading, etc.)."""
    pass


class OllamaInferenceError(OllamaADKException):
    """Raised when inference/generation fails."""
    pass


class OllamaTimeoutError(OllamaADKException):
    """Raised when request times out."""
    pass


class ContextWindowExceededError(OllamaADKException):
    """Raised when context window size is exceeded."""
    pass


class RateLimitExceededError(OllamaADKException):
    """Raised when rate limit is exceeded."""
    pass


class CircuitBreakerOpenError(OllamaADKException):
    """Raised when circuit breaker is open."""
    pass
