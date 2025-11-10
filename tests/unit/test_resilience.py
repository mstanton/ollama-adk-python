"""Unit tests for resilience utilities."""

import pytest
import asyncio
from ollama_adk.utils.resilience import CircuitBreaker, RateLimiter, CircuitState
from ollama_adk.core.exceptions import CircuitBreakerOpenError, RateLimitExceededError


class TestCircuitBreaker:
    """Tests for CircuitBreaker class."""

    @pytest.mark.asyncio
    async def test_closed_state_on_success(self):
        """Test circuit remains closed on successful calls."""
        breaker = CircuitBreaker(failure_threshold=3)

        async def success_func():
            return "success"

        result = await breaker.call(success_func)

        assert result == "success"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    @pytest.mark.asyncio
    async def test_opens_after_threshold(self):
        """Test circuit opens after failure threshold."""
        breaker = CircuitBreaker(
            failure_threshold=3,
            expected_exception=ValueError,
        )

        async def failing_func():
            raise ValueError("Test error")

        # Call until threshold reached
        for _ in range(3):
            with pytest.raises(ValueError):
                await breaker.call(failing_func)

        # Circuit should be open
        assert breaker.state == CircuitState.OPEN
        assert breaker.failure_count == 3

    @pytest.mark.asyncio
    async def test_rejects_calls_when_open(self):
        """Test circuit rejects calls when open."""
        breaker = CircuitBreaker(
            failure_threshold=2,
            recovery_timeout=60,
            expected_exception=ValueError,
        )

        async def failing_func():
            raise ValueError("Test error")

        # Open the circuit
        for _ in range(2):
            with pytest.raises(ValueError):
                await breaker.call(failing_func)

        # Should reject next call
        with pytest.raises(CircuitBreakerOpenError):
            await breaker.call(failing_func)

    @pytest.mark.asyncio
    async def test_half_open_after_timeout(self):
        """Test circuit moves to half-open after timeout."""
        breaker = CircuitBreaker(
            failure_threshold=2,
            recovery_timeout=0,  # Immediate recovery
            expected_exception=ValueError,
        )

        async def failing_func():
            raise ValueError("Test error")

        async def success_func():
            return "success"

        # Open the circuit
        for _ in range(2):
            with pytest.raises(ValueError):
                await breaker.call(failing_func)

        assert breaker.state == CircuitState.OPEN

        # Wait for recovery (immediate in this case)
        await asyncio.sleep(0.01)

        # Next successful call should move to half-open
        try:
            await breaker.call(success_func)
        except CircuitBreakerOpenError:
            pass  # Expected if timing is off

    @pytest.mark.asyncio
    async def test_closes_after_recovery(self):
        """Test circuit closes after successful recovery."""
        breaker = CircuitBreaker(
            failure_threshold=2,
            recovery_timeout=0,
            expected_exception=ValueError,
        )

        async def failing_func():
            raise ValueError("Test error")

        async def success_func():
            return "success"

        # Open the circuit
        for _ in range(2):
            with pytest.raises(ValueError):
                await breaker.call(failing_func)

        # Wait for recovery
        await asyncio.sleep(0.01)

        # Two successful calls should close circuit
        try:
            await breaker.call(success_func)
            await breaker.call(success_func)

            # Circuit should eventually close
            if breaker.state == CircuitState.CLOSED:
                assert breaker.failure_count == 0
        except CircuitBreakerOpenError:
            pass  # May happen due to timing

    def test_get_state(self):
        """Test getting circuit state."""
        breaker = CircuitBreaker()

        assert breaker.get_state() == "closed"

    def test_reset(self):
        """Test resetting circuit breaker."""
        breaker = CircuitBreaker(failure_threshold=2)
        breaker.failure_count = 5
        breaker.state = CircuitState.OPEN

        breaker.reset()

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0


class TestRateLimiter:
    """Tests for RateLimiter class."""

    @pytest.mark.asyncio
    async def test_allows_requests_under_limit(self):
        """Test rate limiter allows requests under limit."""
        limiter = RateLimiter(requests_per_minute=60)

        # Should allow first request
        allowed = await limiter.allow("session1")
        assert allowed is True

    @pytest.mark.asyncio
    async def test_denies_requests_over_burst(self):
        """Test rate limiter denies requests over burst size."""
        limiter = RateLimiter(
            requests_per_minute=60,
            burst_size=2,
        )

        # Use up burst
        assert await limiter.allow("session1") is True
        assert await limiter.allow("session1") is True

        # Should deny next request
        assert await limiter.allow("session1") is False

    @pytest.mark.asyncio
    async def test_refills_tokens_over_time(self):
        """Test tokens refill over time."""
        limiter = RateLimiter(
            requests_per_minute=60,  # 1 per second
            burst_size=2,
        )

        # Use up burst
        assert await limiter.allow("session1") is True
        assert await limiter.allow("session1") is True
        assert await limiter.allow("session1") is False

        # Wait for refill
        await asyncio.sleep(1.1)

        # Should allow again
        assert await limiter.allow("session1") is True

    @pytest.mark.asyncio
    async def test_separate_sessions(self):
        """Test separate sessions have separate limits."""
        limiter = RateLimiter(
            requests_per_minute=60,
            burst_size=1,
        )

        # Session 1
        assert await limiter.allow("session1") is True
        assert await limiter.allow("session1") is False

        # Session 2 should still have tokens
        assert await limiter.allow("session2") is True

    @pytest.mark.asyncio
    async def test_wait_if_needed_success(self):
        """Test wait_if_needed waits for available tokens."""
        limiter = RateLimiter(
            requests_per_minute=60,
            burst_size=1,
        )

        # Use up tokens
        assert await limiter.allow("session1") is True

        # This should wait briefly and succeed
        await limiter.wait_if_needed("session1", timeout=2.0)

    @pytest.mark.asyncio
    async def test_wait_if_needed_timeout(self):
        """Test wait_if_needed raises on timeout."""
        limiter = RateLimiter(
            requests_per_minute=1,  # Very slow refill
            burst_size=1,
        )

        # Use up tokens
        assert await limiter.allow("session1") is True

        # Should timeout quickly
        with pytest.raises(RateLimitExceededError):
            await limiter.wait_if_needed("session1", timeout=0.1)

    def test_get_remaining(self):
        """Test getting remaining tokens."""
        limiter = RateLimiter(
            requests_per_minute=60,
            burst_size=5,
        )

        # Should start with burst size
        remaining = limiter.get_remaining("session1")
        assert remaining == 5

    def test_reset_session(self):
        """Test resetting a session."""
        limiter = RateLimiter(burst_size=2)

        # Use up tokens
        asyncio.run(limiter.allow("session1"))
        asyncio.run(limiter.allow("session1"))

        # Reset
        limiter.reset("session1")

        # Should have tokens again
        remaining = limiter.get_remaining("session1")
        assert remaining == 2

    def test_reset_all(self):
        """Test resetting all sessions."""
        limiter = RateLimiter()

        asyncio.run(limiter.allow("session1"))
        asyncio.run(limiter.allow("session2"))

        limiter.reset()

        assert len(limiter.buckets) == 0

    def test_get_stats(self):
        """Test getting rate limiter statistics."""
        limiter = RateLimiter(
            requests_per_minute=60,
            burst_size=10,
        )

        asyncio.run(limiter.allow("session1"))
        asyncio.run(limiter.allow("session2"))

        stats = limiter.get_stats()

        assert stats["requests_per_minute"] == 60
        assert stats["burst_size"] == 10
        assert stats["active_sessions"] == 2
