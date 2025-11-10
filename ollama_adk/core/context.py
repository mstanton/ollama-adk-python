"""Context management for conversation history and token budgets."""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum


class MessageRole(Enum):
    """Message roles in conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """A single message in conversation history."""
    role: MessageRole
    content: str
    tokens: int = 0

    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary format for API."""
        return {
            "role": self.role.value,
            "content": self.content,
        }


@dataclass
class ContextBudget:
    """Manage token allocation within context window.

    Attributes:
        total_tokens: Total available tokens in context window
        system_tokens: Tokens used by system prompt
        tool_tokens: Tokens used by tool definitions
        history_tokens: Tokens used by conversation history
        completion_tokens: Reserved tokens for completion
    """

    total_tokens: int
    system_tokens: int = 0
    tool_tokens: int = 0
    history_tokens: int = 0
    completion_tokens: int = 0

    def __post_init__(self):
        """Initialize completion token budget."""
        # Reserve 20% for completion
        self.completion_tokens = int(self.total_tokens * 0.2)

    @property
    def available_for_history(self) -> int:
        """Calculate available tokens for history."""
        used = self.system_tokens + self.tool_tokens + self.completion_tokens
        return max(0, self.total_tokens - used)

    @property
    def utilization(self) -> float:
        """Calculate context window utilization (0.0 to 1.0)."""
        used = (
            self.system_tokens +
            self.tool_tokens +
            self.history_tokens +
            self.completion_tokens
        )
        return min(1.0, used / self.total_tokens)


class ContextHandler:
    """Manages conversation context and history within ADK workflows.

    This class handles:
    - Context window optimization
    - History truncation strategies
    - Token counting and budget management
    - Multi-turn conversation state
    """

    def __init__(
        self,
        context_window: int = 4096,
        max_history_messages: int = 20,
        compression_threshold: float = 0.8,
    ):
        """Initialize context handler.

        Args:
            context_window: Maximum context window size in tokens
            max_history_messages: Maximum number of history messages to keep
            compression_threshold: Utilization threshold to trigger compression
        """
        self.context_window = context_window
        self.max_history_messages = max_history_messages
        self.compression_threshold = compression_threshold
        self.messages: List[Message] = []
        self.system_prompt: Optional[str] = None
        self.budget = ContextBudget(total_tokens=context_window)

    def set_system_prompt(self, prompt: str):
        """Set system prompt and update budget.

        Args:
            prompt: System prompt text
        """
        self.system_prompt = prompt
        self.budget.system_tokens = self._estimate_tokens(prompt)

    def add_message(self, role: MessageRole, content: str):
        """Add a message to conversation history.

        Args:
            role: Message role (user/assistant)
            content: Message content
        """
        tokens = self._estimate_tokens(content)
        message = Message(role=role, content=content, tokens=tokens)
        self.messages.append(message)
        self.budget.history_tokens += tokens

        # Check if we need to truncate
        if self.budget.utilization > self.compression_threshold:
            self._truncate_history()

    def get_messages(self, include_system: bool = True) -> List[Dict[str, str]]:
        """Get formatted messages for API request.

        Args:
            include_system: Whether to include system prompt

        Returns:
            List of message dictionaries
        """
        messages = []

        if include_system and self.system_prompt:
            messages.append({
                "role": MessageRole.SYSTEM.value,
                "content": self.system_prompt,
            })

        messages.extend([msg.to_dict() for msg in self.messages])
        return messages

    def get_history(self) -> List[Message]:
        """Get conversation history.

        Returns:
            List of messages
        """
        return self.messages.copy()

    def clear_history(self):
        """Clear conversation history."""
        self.messages = []
        self.budget.history_tokens = 0

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.

        Uses a simple heuristic: ~4 characters per token.
        For production, consider using tiktoken or similar.

        Args:
            text: Text to estimate

        Returns:
            Estimated token count
        """
        return max(1, len(text) // 4)

    def _truncate_history(self):
        """Truncate conversation history to fit within budget.

        Strategy:
        1. Keep most recent messages
        2. Preserve message pairs (user + assistant)
        3. Drop oldest messages first
        """
        if len(self.messages) <= 2:
            return

        # Calculate how many tokens we need to free
        available = self.budget.available_for_history
        current_history_tokens = sum(msg.tokens for msg in self.messages)
        tokens_to_free = current_history_tokens - available

        if tokens_to_free <= 0:
            return

        # Remove oldest messages until we're under budget
        tokens_freed = 0
        messages_to_remove = 0

        for i, msg in enumerate(self.messages):
            if tokens_freed >= tokens_to_free:
                break
            tokens_freed += msg.tokens
            messages_to_remove += 1

            # Try to remove in pairs
            if i + 1 < len(self.messages):
                tokens_freed += self.messages[i + 1].tokens
                messages_to_remove += 1

        # Remove messages
        if messages_to_remove > 0:
            removed = self.messages[:messages_to_remove]
            self.messages = self.messages[messages_to_remove:]
            self.budget.history_tokens -= sum(msg.tokens for msg in removed)

    def _compress_history(self) -> str:
        """Compress old messages into a summary.

        This is a placeholder for future implementation.
        Could use summarization model or semantic clustering.

        Returns:
            Compressed history summary
        """
        # TODO: Implement compression using summarization
        # For now, just return a simple summary
        if not self.messages:
            return ""

        return f"Previous conversation: {len(self.messages)} messages exchanged."

    def get_stats(self) -> Dict[str, Any]:
        """Get context statistics.

        Returns:
            Dictionary with context statistics
        """
        return {
            "total_messages": len(self.messages),
            "total_tokens": self.budget.total_tokens,
            "system_tokens": self.budget.system_tokens,
            "history_tokens": self.budget.history_tokens,
            "completion_tokens": self.budget.completion_tokens,
            "available_tokens": self.budget.available_for_history,
            "utilization": self.budget.utilization,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize context to dictionary.

        Returns:
            Dictionary representation of context
        """
        return {
            "system_prompt": self.system_prompt,
            "messages": [
                {
                    "role": msg.role.value,
                    "content": msg.content,
                    "tokens": msg.tokens,
                }
                for msg in self.messages
            ],
            "stats": self.get_stats(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        context_window: int = 4096,
    ) -> "ContextHandler":
        """Deserialize context from dictionary.

        Args:
            data: Dictionary representation
            context_window: Context window size

        Returns:
            ContextHandler instance
        """
        handler = cls(context_window=context_window)

        if "system_prompt" in data and data["system_prompt"]:
            handler.set_system_prompt(data["system_prompt"])

        if "messages" in data:
            for msg_data in data["messages"]:
                role = MessageRole(msg_data["role"])
                content = msg_data["content"]
                handler.add_message(role, content)

        return handler
