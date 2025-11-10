"""Structured logging utilities."""

import json
import logging
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Dict, Optional, Any


@dataclass
class LogEntry:
    """Structured log entry.

    Attributes:
        timestamp: Log timestamp
        level: Log level (INFO, WARNING, ERROR, etc.)
        component: Component name
        event: Event type
        session_id: Optional session identifier
        model_name: Optional model name
        duration_ms: Optional duration in milliseconds
        tokens_used: Optional token count
        error: Optional error message
        metadata: Additional metadata
    """

    timestamp: datetime
    level: str
    component: str
    event: str
    session_id: Optional[str] = None
    model_name: Optional[str] = None
    duration_ms: Optional[float] = None
    tokens_used: Optional[int] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        # Format timestamp as ISO string
        data["timestamp"] = self.timestamp.isoformat()
        return data

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())


class StructuredLogger:
    """Logger with structured output for better observability.

    This logger outputs structured JSON logs that can be easily
    parsed and analyzed by log aggregation systems.
    """

    def __init__(self, name: str, level: str = "INFO"):
        """Initialize structured logger.

        Args:
            name: Logger name
            level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))

        # Add handler if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
            )
            self.logger.addHandler(handler)

    def log_request(
        self,
        session_id: str,
        model_name: str,
        prompt_tokens: int,
        **kwargs,
    ):
        """Log an LLM request.

        Args:
            session_id: Session identifier
            model_name: Model name
            prompt_tokens: Number of prompt tokens
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="INFO",
            component="request",
            event="llm_request",
            session_id=session_id,
            model_name=model_name,
            tokens_used=prompt_tokens,
            metadata=kwargs,
        )
        self._log(entry)

    def log_response(
        self,
        session_id: str,
        model_name: str,
        completion_tokens: int,
        duration_ms: float,
        **kwargs,
    ):
        """Log an LLM response.

        Args:
            session_id: Session identifier
            model_name: Model name
            completion_tokens: Number of completion tokens
            duration_ms: Request duration in milliseconds
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="INFO",
            component="response",
            event="llm_response",
            session_id=session_id,
            model_name=model_name,
            tokens_used=completion_tokens,
            duration_ms=duration_ms,
            metadata=kwargs,
        )
        self._log(entry)

    def log_error(
        self,
        component: str,
        error: Exception,
        session_id: Optional[str] = None,
        model_name: Optional[str] = None,
        **kwargs,
    ):
        """Log an error.

        Args:
            component: Component where error occurred
            error: Exception instance
            session_id: Optional session identifier
            model_name: Optional model name
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="ERROR",
            component=component,
            event="error",
            session_id=session_id,
            model_name=model_name,
            error=str(error),
            metadata=kwargs,
        )
        self._log(entry)

    def log_model_load(
        self,
        model_name: str,
        duration_ms: float,
        **kwargs,
    ):
        """Log model loading event.

        Args:
            model_name: Model name
            duration_ms: Load duration in milliseconds
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="INFO",
            component="model",
            event="model_load",
            model_name=model_name,
            duration_ms=duration_ms,
            metadata=kwargs,
        )
        self._log(entry)

    def log_circuit_breaker(
        self,
        state: str,
        failure_count: int = 0,
        **kwargs,
    ):
        """Log circuit breaker state change.

        Args:
            state: Circuit breaker state
            failure_count: Number of failures
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="WARNING" if state == "open" else "INFO",
            component="circuit_breaker",
            event="state_change",
            metadata={
                "state": state,
                "failure_count": failure_count,
                **kwargs,
            },
        )
        self._log(entry)

    def log_rate_limit(
        self,
        session_id: str,
        action: str,
        **kwargs,
    ):
        """Log rate limiting event.

        Args:
            session_id: Session identifier
            action: Action taken (allowed/denied)
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="WARNING" if action == "denied" else "DEBUG",
            component="rate_limiter",
            event="rate_limit",
            session_id=session_id,
            metadata={"action": action, **kwargs},
        )
        self._log(entry)

    def log_session_create(
        self,
        session_id: str,
        model_name: str,
        **kwargs,
    ):
        """Log session creation.

        Args:
            session_id: Session identifier
            model_name: Model name
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="INFO",
            component="session",
            event="session_create",
            session_id=session_id,
            model_name=model_name,
            metadata=kwargs,
        )
        self._log(entry)

    def log_session_delete(
        self,
        session_id: str,
        duration_s: float,
        **kwargs,
    ):
        """Log session deletion.

        Args:
            session_id: Session identifier
            duration_s: Session duration in seconds
            **kwargs: Additional metadata
        """
        entry = LogEntry(
            timestamp=datetime.utcnow(),
            level="INFO",
            component="session",
            event="session_delete",
            session_id=session_id,
            duration_ms=duration_s * 1000,
            metadata=kwargs,
        )
        self._log(entry)

    def info(self, message: str, **kwargs):
        """Log info message.

        Args:
            message: Log message
            **kwargs: Additional fields
        """
        self.logger.info(message, extra=kwargs)

    def warning(self, message: str, **kwargs):
        """Log warning message.

        Args:
            message: Log message
            **kwargs: Additional fields
        """
        self.logger.warning(message, extra=kwargs)

    def error(self, message: str, **kwargs):
        """Log error message.

        Args:
            message: Log message
            **kwargs: Additional fields
        """
        self.logger.error(message, extra=kwargs)

    def debug(self, message: str, **kwargs):
        """Log debug message.

        Args:
            message: Log message
            **kwargs: Additional fields
        """
        self.logger.debug(message, extra=kwargs)

    def _log(self, entry: LogEntry):
        """Internal method to log entry.

        Args:
            entry: Log entry to log
        """
        level = getattr(logging, entry.level.upper())
        self.logger.log(level, entry.to_json())


# Global logger instance
logger = StructuredLogger("ollama_adk")
