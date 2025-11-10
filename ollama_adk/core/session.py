"""Session management for concurrent agent sessions."""

import asyncio
import uuid
from datetime import datetime
from typing import Dict, Optional, Any
from dataclasses import dataclass, field

from .context import ContextHandler


@dataclass
class Session:
    """Represents an agent session.

    Attributes:
        session_id: Unique session identifier
        model_name: Name of model used in this session
        context: Context handler for conversation
        created_at: Session creation timestamp
        last_activity: Last activity timestamp
        metadata: Additional session metadata
    """

    session_id: str
    model_name: str
    context: ContextHandler
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_activity: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def touch(self):
        """Update last activity timestamp."""
        self.last_activity = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize session to dictionary.

        Returns:
            Dictionary representation
        """
        return {
            "session_id": self.session_id,
            "model_name": self.model_name,
            "context": self.context.to_dict(),
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "metadata": self.metadata,
        }


class SessionManager:
    """Manages concurrent agent sessions and model allocations.

    This class handles:
    - Session lifecycle management
    - Concurrent request handling
    - Session state persistence
    - Session cleanup
    """

    def __init__(
        self,
        max_sessions: int = 100,
        session_timeout: int = 3600,  # 1 hour
    ):
        """Initialize session manager.

        Args:
            max_sessions: Maximum number of concurrent sessions
            max_sessions: Maximum number of concurrent sessions
            session_timeout: Session timeout in seconds
        """
        self.max_sessions = max_sessions
        self.session_timeout = session_timeout
        self._sessions: Dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def create_session(
        self,
        model_name: str,
        context_window: int = 4096,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Session:
        """Create a new session.

        Args:
            model_name: Name of model to use
            context_window: Context window size
            session_id: Optional session ID (generated if not provided)
            metadata: Optional session metadata

        Returns:
            Created session

        Raises:
            ValueError: If max sessions exceeded
        """
        async with self._lock:
            if len(self._sessions) >= self.max_sessions:
                # Try to clean up expired sessions
                await self._cleanup_expired_sessions()

                if len(self._sessions) >= self.max_sessions:
                    raise ValueError(
                        f"Maximum number of sessions ({self.max_sessions}) reached"
                    )

            # Generate session ID if not provided
            if session_id is None:
                session_id = str(uuid.uuid4())

            # Create context handler
            context = ContextHandler(context_window=context_window)

            # Create session
            session = Session(
                session_id=session_id,
                model_name=model_name,
                context=context,
                metadata=metadata or {},
            )

            self._sessions[session_id] = session
            return session

    async def get_session(self, session_id: str) -> Optional[Session]:
        """Get session by ID.

        Args:
            session_id: Session identifier

        Returns:
            Session if found, None otherwise
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.touch()
            return session

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was deleted, False if not found
        """
        async with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False

    async def list_sessions(self) -> Dict[str, Session]:
        """List all active sessions.

        Returns:
            Dictionary of session_id -> Session
        """
        async with self._lock:
            return self._sessions.copy()

    async def get_or_create_session(
        self,
        session_id: str,
        model_name: str,
        context_window: int = 4096,
    ) -> Session:
        """Get existing session or create new one.

        Args:
            session_id: Session identifier
            model_name: Model name for new session
            context_window: Context window for new session

        Returns:
            Session instance
        """
        session = await self.get_session(session_id)
        if session is None:
            session = await self.create_session(
                model_name=model_name,
                context_window=context_window,
                session_id=session_id,
            )
        return session

    async def _cleanup_expired_sessions(self):
        """Remove expired sessions."""
        now = datetime.utcnow()
        expired = []

        for session_id, session in self._sessions.items():
            age = (now - session.last_activity).total_seconds()
            if age > self.session_timeout:
                expired.append(session_id)

        for session_id in expired:
            del self._sessions[session_id]

    async def get_stats(self) -> Dict[str, Any]:
        """Get session manager statistics.

        Returns:
            Dictionary with statistics
        """
        async with self._lock:
            return {
                "total_sessions": len(self._sessions),
                "max_sessions": self.max_sessions,
                "session_timeout": self.session_timeout,
                "sessions_by_model": self._get_sessions_by_model(),
            }

    def _get_sessions_by_model(self) -> Dict[str, int]:
        """Get session count by model.

        Returns:
            Dictionary of model_name -> count
        """
        counts: Dict[str, int] = {}
        for session in self._sessions.values():
            counts[session.model_name] = counts.get(session.model_name, 0) + 1
        return counts

    async def cleanup_all(self):
        """Clean up all sessions."""
        async with self._lock:
            self._sessions.clear()
