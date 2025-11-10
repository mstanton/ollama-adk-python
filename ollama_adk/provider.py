"""Main Ollama-ADK Provider implementation."""

import time
from dataclasses import dataclass
from typing import Optional, Dict, List, AsyncIterator, Any

from .core.config import OllamaConfig, settings
from .core.client import OllamaClient
from .core.context import ContextHandler, MessageRole
from .core.session import SessionManager
from .core.exceptions import (
    OllamaADKException,
    RateLimitExceededError,
    CircuitBreakerOpenError,
)
from .models.registry import ModelRegistry
from .utils.resilience import CircuitBreaker, RateLimiter
from .utils.logging import StructuredLogger


@dataclass
class LLMResponse:
    """Response from LLM generation.

    Attributes:
        text: Generated text
        model: Model name used
        tokens: Total tokens used (prompt + completion)
        prompt_tokens: Tokens in prompt
        completion_tokens: Tokens in completion
        duration_ms: Generation duration in milliseconds
        metadata: Additional response metadata
    """

    text: str
    model: str
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize metadata."""
        if self.metadata is None:
            self.metadata = {}


class OllamaADKProvider:
    """ADK LLM Provider implementation for Ollama.

    This provider integrates Ollama's local LLM inference with
    Google's ADK framework, providing:
    - Local model inference
    - Session management
    - Context handling
    - Rate limiting
    - Circuit breaker protection
    - Structured logging
    """

    def __init__(
        self,
        config: Optional[OllamaConfig] = None,
        enable_rate_limiting: bool = True,
        enable_circuit_breaker: bool = True,
    ):
        """Initialize the Ollama provider.

        Args:
            config: Configuration for Ollama connection and inference
            enable_rate_limiting: Enable rate limiting
            enable_circuit_breaker: Enable circuit breaker
        """
        # Use provided config or create default
        if config is None:
            config = OllamaConfig(
                model_name=settings.default_model,
                base_url=settings.ollama_base_url,
                timeout=settings.ollama_timeout,
                context_window=settings.default_context_window,
            )

        self.config = config
        self.logger = StructuredLogger("ollama_adk_provider")

        # Initialize core components
        self._client = OllamaClient(
            base_url=config.base_url,
            timeout=config.timeout,
        )

        self._session_manager = SessionManager()
        self._model_registry = ModelRegistry(self._client)

        # Initialize resilience components
        self._rate_limiter: Optional[RateLimiter] = None
        if enable_rate_limiting and settings.rate_limit_enabled:
            self._rate_limiter = RateLimiter(
                requests_per_minute=settings.requests_per_minute,
            )

        self._circuit_breaker: Optional[CircuitBreaker] = None
        if enable_circuit_breaker:
            self._circuit_breaker = CircuitBreaker(
                failure_threshold=5,
                recovery_timeout=60,
            )

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[Dict] = None,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate completion from Ollama model.

        Args:
            prompt: User prompt
            system_prompt: System/instruction prompt
            context: Additional context and history
            session_id: Optional session ID for conversation continuity
            model: Optional model override
            **kwargs: Override config parameters

        Returns:
            LLMResponse with generated text and metadata

        Raises:
            OllamaADKException: If generation fails
            RateLimitExceededError: If rate limit exceeded
            CircuitBreakerOpenError: If circuit breaker is open
        """
        start_time = time.time()
        model_name = model or self.config.model_name

        try:
            # Get or create session
            if session_id:
                session = await self._session_manager.get_or_create_session(
                    session_id=session_id,
                    model_name=model_name,
                    context_window=self.config.context_window,
                )
                context_handler = session.context
            else:
                # Create temporary context handler
                context_handler = ContextHandler(
                    context_window=self.config.context_window
                )

            # Set system prompt if provided
            if system_prompt:
                context_handler.set_system_prompt(system_prompt)

            # Add user message to context
            context_handler.add_message(MessageRole.USER, prompt)

            # Check rate limit
            if self._rate_limiter and session_id:
                if not await self._rate_limiter.allow(session_id):
                    raise RateLimitExceededError(
                        f"Rate limit exceeded for session {session_id}"
                    )

            # Prepare options
            options = self.config.to_dict()
            options.update(kwargs)

            # Log request
            prompt_tokens = context_handler._estimate_tokens(prompt)
            if settings.enable_telemetry:
                self.logger.log_request(
                    session_id=session_id or "anonymous",
                    model_name=model_name,
                    prompt_tokens=prompt_tokens,
                )

            # Make API call with circuit breaker if enabled
            if self._circuit_breaker:
                response = await self._circuit_breaker.call(
                    self._client.generate,
                    model=model_name,
                    prompt=prompt,
                    system=system_prompt,
                    options=options,
                    keep_alive=self.config.keep_alive,
                    stream=False,
                )
            else:
                response = await self._client.generate(
                    model=model_name,
                    prompt=prompt,
                    system=system_prompt,
                    options=options,
                    keep_alive=self.config.keep_alive,
                    stream=False,
                )

            # Parse response
            generated_text = response.get("response", "")
            total_duration = response.get("total_duration", 0) / 1_000_000  # ns to ms

            # Add assistant message to context
            context_handler.add_message(MessageRole.ASSISTANT, generated_text)

            # Calculate tokens
            completion_tokens = context_handler._estimate_tokens(generated_text)
            total_tokens = prompt_tokens + completion_tokens

            # Calculate duration
            duration_ms = (time.time() - start_time) * 1000

            # Log response
            if settings.enable_telemetry:
                self.logger.log_response(
                    session_id=session_id or "anonymous",
                    model_name=model_name,
                    completion_tokens=completion_tokens,
                    duration_ms=duration_ms,
                )

            return LLMResponse(
                text=generated_text,
                model=model_name,
                tokens=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                duration_ms=duration_ms,
                metadata={
                    "total_duration_ns": response.get("total_duration", 0),
                    "load_duration_ns": response.get("load_duration", 0),
                    "prompt_eval_count": response.get("prompt_eval_count", 0),
                    "eval_count": response.get("eval_count", 0),
                },
            )

        except Exception as e:
            # Log error
            if settings.enable_telemetry:
                self.logger.log_error(
                    component="generate",
                    error=e,
                    session_id=session_id,
                    model_name=model_name,
                )
            raise

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[Dict] = None,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate streaming completion from Ollama model.

        Args:
            prompt: User prompt
            system_prompt: System/instruction prompt
            context: Additional context and history
            session_id: Optional session ID
            model: Optional model override
            **kwargs: Override config parameters

        Yields:
            Chunks of generated text

        Raises:
            OllamaADKException: If generation fails
            RateLimitExceededError: If rate limit exceeded
        """
        model_name = model or self.config.model_name

        try:
            # Check rate limit
            if self._rate_limiter and session_id:
                if not await self._rate_limiter.allow(session_id):
                    raise RateLimitExceededError(
                        f"Rate limit exceeded for session {session_id}"
                    )

            # Prepare options
            options = self.config.to_dict()
            options.update(kwargs)

            # Stream generation
            full_text = ""
            async for chunk in self._client.generate_stream(
                model=model_name,
                prompt=prompt,
                system=system_prompt,
                options=options,
                keep_alive=self.config.keep_alive,
            ):
                if "response" in chunk:
                    text = chunk["response"]
                    full_text += text
                    yield text

            # Add to context if session provided
            if session_id:
                session = await self._session_manager.get_session(session_id)
                if session:
                    session.context.add_message(MessageRole.USER, prompt)
                    session.context.add_message(MessageRole.ASSISTANT, full_text)

        except Exception as e:
            if settings.enable_telemetry:
                self.logger.log_error(
                    component="generate_stream",
                    error=e,
                    session_id=session_id,
                    model_name=model_name,
                )
            raise

    async def embed(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate embeddings using Ollama embedding models.

        Args:
            text: Text to embed
            model: Optional embedding model (defaults to nomic-embed-text)

        Returns:
            List of embedding values

        Raises:
            OllamaADKException: If embedding fails
        """
        model_name = model or "nomic-embed-text"

        try:
            return await self._client.embed(model_name, text)
        except Exception as e:
            if settings.enable_telemetry:
                self.logger.log_error(
                    component="embed",
                    error=e,
                    model_name=model_name,
                )
            raise

    async def list_models(self) -> List[Dict]:
        """List available Ollama models.

        Returns:
            List of model metadata dictionaries

        Raises:
            OllamaConnectionError: If connection fails
        """
        try:
            models = await self._model_registry.discover()
            return [model.to_dict() for model in models]
        except Exception as e:
            if settings.enable_telemetry:
                self.logger.log_error(
                    component="list_models",
                    error=e,
                )
            raise

    async def health_check(self) -> bool:
        """Check Ollama service health.

        Returns:
            True if service is healthy
        """
        return await self._client.health_check()

    async def create_session(
        self,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Create a new conversation session.

        Args:
            model: Optional model to use
            session_id: Optional session ID

        Returns:
            Session ID

        Raises:
            ValueError: If max sessions exceeded
        """
        model_name = model or self.config.model_name

        session = await self._session_manager.create_session(
            model_name=model_name,
            context_window=self.config.context_window,
            session_id=session_id,
        )

        if settings.enable_telemetry:
            self.logger.log_session_create(
                session_id=session.session_id,
                model_name=model_name,
            )

        return session.session_id

    async def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session.

        Args:
            session_id: Session ID to delete

        Returns:
            True if deleted, False if not found
        """
        session = await self._session_manager.get_session(session_id)
        if session:
            duration = (session.last_activity - session.created_at).total_seconds()
            deleted = await self._session_manager.delete_session(session_id)

            if deleted and settings.enable_telemetry:
                self.logger.log_session_delete(
                    session_id=session_id,
                    duration_s=duration,
                )

            return deleted

        return False

    async def get_stats(self) -> Dict[str, Any]:
        """Get provider statistics.

        Returns:
            Dictionary with various statistics
        """
        stats = {
            "config": {
                "model": self.config.model_name,
                "base_url": self.config.base_url,
                "context_window": self.config.context_window,
            },
            "sessions": await self._session_manager.get_stats(),
            "models": self._model_registry.get_stats(),
        }

        if self._rate_limiter:
            stats["rate_limiter"] = self._rate_limiter.get_stats()

        if self._circuit_breaker:
            stats["circuit_breaker"] = {
                "state": self._circuit_breaker.get_state(),
                "failure_count": self._circuit_breaker.failure_count,
            }

        return stats

    async def close(self):
        """Clean up resources."""
        await self._client.close()
        await self._session_manager.cleanup_all()
