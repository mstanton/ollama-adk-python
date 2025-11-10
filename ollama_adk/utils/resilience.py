"""Resilience utilities including CircuitBreaker and RateLimiter."""

import asyncio
import time
from collections import defaultdict
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, Callable, Any, Optional

from ..core.exceptions import CircuitBreakerOpenError, RateLimitExceededError


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing recovery


class CircuitBreaker:
    """Circuit breaker for Ollama service calls.

    Implements the circuit breaker pattern to prevent cascading failures
    by failing fast when a service is experiencing issues.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: type = Exception,
    ):
        """Initialize circuit breaker.

        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before attempting recovery
            expected_exception: Exception type to catch
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception

        self.failure_count = 0
        self.success_count = 0
        self.state = CircuitState.CLOSED
        self.last_failure_time: Optional[datetime] = None
        self._lock = asyncio.Lock()

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection.

        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            CircuitBreakerOpenError: If circuit is open
            Exception: Original exception if call fails
        """
        async with self._lock:
            # Check if we should attempt recovery
            if self.state == CircuitState.OPEN:
                if self._should_attempt_recovery():
                    self.state = CircuitState.HALF_OPEN
                else:
                    raise CircuitBreakerOpenError(
                        f"Circuit breaker is OPEN. Last failure: {self.last_failure_time}"
                    )

        # Execute function
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            await self._on_success()
            return result

        except self.expected_exception as e:
            await self._on_failure()
            raise

    async def _on_success(self):
        """Handle successful call."""
        async with self._lock:
            self.failure_count = 0

            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                # Require 2 successes to close circuit
                if self.success_count >= 2:
                    self.state = CircuitState.CLOSED
                    self.success_count = 0

    async def _on_failure(self):
        """Handle failed call."""
        async with self._lock:
            self.failure_count += 1
            self.last_failure_time = datetime.utcnow()

            if self.state == CircuitState.HALF_OPEN:
                # Failure during recovery, reopen circuit
                self.state = CircuitState.OPEN
                self.success_count = 0

            elif self.failure_count >= self.failure_threshold:
                # Threshold reached, open circuit
                self.state = CircuitState.OPEN

    def _should_attempt_recovery(self) -> bool:
        """Check if we should attempt recovery.

        Returns:
            True if recovery should be attempted
        """
        if self.last_failure_time is None:
            return True

        elapsed = (datetime.utcnow() - self.last_failure_time).total_seconds()
        return elapsed >= self.recovery_timeout

    def get_state(self) -> str:
        """Get current circuit state.

        Returns:
            Circuit state as string
        """
        return self.state.value

    def reset(self):
        """Reset circuit breaker to closed state."""
        self.failure_count = 0
        self.success_count = 0
        self.state = CircuitState.CLOSED
        self.last_failure_time = None


class RateLimiter:
    """Token bucket rate limiter for API requests.

    Implements the token bucket algorithm to limit request rates
    per session or globally.
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        burst_size: Optional[int] = None,
    ):
        """Initialize rate limiter.

        Args:
            requests_per_minute: Maximum requests per minute
            burst_size: Maximum burst size (defaults to requests_per_minute)
        """
        self.rate = requests_per_minute / 60.0  # Tokens per second
        self.burst_size = burst_size or requests_per_minute

        # Per-session buckets: session_id -> bucket state
        self.buckets: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "tokens": self.burst_size,
                "last_update": time.time(),
            }
        )
        self._lock = asyncio.Lock()

    async def allow(self, session_id: str) -> bool:
        """Check if request is allowed for session.

        Args:
            session_id: Session identifier

        Returns:
            True if request is allowed, False otherwise
        """
        async with self._lock:
            return self._check_and_consume(session_id)

    def _check_and_consume(self, session_id: str) -> bool:
        """Check if request is allowed and consume token.

        Args:
            session_id: Session identifier

        Returns:
            True if allowed, False otherwise
        """
        bucket = self.buckets[session_id]
        now = time.time()

        # Refill tokens based on elapsed time
        elapsed = now - bucket["last_update"]
        bucket["tokens"] = min(
            self.burst_size,
            bucket["tokens"] + elapsed * self.rate,
        )
        bucket["last_update"] = now

        # Check if we have tokens available
        if bucket["tokens"] >= 1.0:
            bucket["tokens"] -= 1.0
            return True

        return False

    async def wait_if_needed(self, session_id: str, timeout: float = 10.0):
        """Wait until request is allowed or timeout.

        Args:
            session_id: Session identifier
            timeout: Maximum time to wait in seconds

        Raises:
            RateLimitExceededError: If timeout is reached
        """
        start_time = time.time()

        while True:
            if await self.allow(session_id):
                return

            # Check timeout
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                raise RateLimitExceededError(
                    f"Rate limit exceeded for session {session_id}. "
                    f"Max {self.rate * 60} requests per minute."
                )

            # Wait a bit before retrying
            await asyncio.sleep(0.1)

    def get_remaining(self, session_id: str) -> int:
        """Get remaining tokens for session.

        Args:
            session_id: Session identifier

        Returns:
            Number of remaining tokens (approximate)
        """
        bucket = self.buckets.get(session_id)
        if bucket is None:
            return self.burst_size

        # Update tokens
        now = time.time()
        elapsed = now - bucket["last_update"]
        tokens = min(
            self.burst_size,
            bucket["tokens"] + elapsed * self.rate,
        )

        return int(tokens)

    def reset(self, session_id: Optional[str] = None):
        """Reset rate limiter.

        Args:
            session_id: Session to reset (None for all)
        """
        if session_id is None:
            self.buckets.clear()
        elif session_id in self.buckets:
            del self.buckets[session_id]

    def get_stats(self) -> Dict[str, Any]:
        """Get rate limiter statistics.

        Returns:
            Dictionary with statistics
        """
        return {
            "rate_per_second": self.rate,
            "requests_per_minute": self.rate * 60,
            "burst_size": self.burst_size,
            "active_sessions": len(self.buckets),
        }
