"""Unit tests for context management."""

import pytest
from ollama_adk.core.context import (
    ContextHandler,
    ContextBudget,
    Message,
    MessageRole,
)


class TestContextBudget:
    """Tests for ContextBudget class."""

    def test_budget_initialization(self):
        """Test budget initialization."""
        budget = ContextBudget(total_tokens=4096)

        assert budget.total_tokens == 4096
        assert budget.system_tokens == 0
        assert budget.tool_tokens == 0
        assert budget.history_tokens == 0
        # 20% reserved for completion
        assert budget.completion_tokens == 819

    def test_available_for_history(self):
        """Test available tokens calculation."""
        budget = ContextBudget(total_tokens=4096)
        budget.system_tokens = 100
        budget.tool_tokens = 200

        available = budget.available_for_history
        # 4096 - 100 - 200 - 819 = 2977
        assert available == 2977

    def test_utilization(self):
        """Test context utilization calculation."""
        budget = ContextBudget(total_tokens=4096)
        budget.system_tokens = 100
        budget.history_tokens = 1000

        utilization = budget.utilization
        # (100 + 1000 + 819) / 4096 = 0.468
        assert 0.46 < utilization < 0.47


class TestMessage:
    """Tests for Message class."""

    def test_message_creation(self):
        """Test message creation."""
        msg = Message(
            role=MessageRole.USER,
            content="Hello, world!",
            tokens=3,
        )

        assert msg.role == MessageRole.USER
        assert msg.content == "Hello, world!"
        assert msg.tokens == 3

    def test_message_to_dict(self):
        """Test message conversion to dictionary."""
        msg = Message(
            role=MessageRole.ASSISTANT,
            content="Hi there!",
        )

        msg_dict = msg.to_dict()

        assert msg_dict["role"] == "assistant"
        assert msg_dict["content"] == "Hi there!"


class TestContextHandler:
    """Tests for ContextHandler class."""

    def test_initialization(self):
        """Test context handler initialization."""
        handler = ContextHandler(
            context_window=4096,
            max_history_messages=20,
        )

        assert handler.context_window == 4096
        assert handler.max_history_messages == 20
        assert len(handler.messages) == 0
        assert handler.system_prompt is None

    def test_set_system_prompt(self):
        """Test setting system prompt."""
        handler = ContextHandler()
        handler.set_system_prompt("You are a helpful assistant.")

        assert handler.system_prompt == "You are a helpful assistant."
        assert handler.budget.system_tokens > 0

    def test_add_message(self):
        """Test adding messages."""
        handler = ContextHandler()
        handler.add_message(MessageRole.USER, "Hello!")

        assert len(handler.messages) == 1
        assert handler.messages[0].role == MessageRole.USER
        assert handler.messages[0].content == "Hello!"
        assert handler.budget.history_tokens > 0

    def test_get_messages_without_system(self):
        """Test getting messages without system prompt."""
        handler = ContextHandler()
        handler.add_message(MessageRole.USER, "Hello!")
        handler.add_message(MessageRole.ASSISTANT, "Hi there!")

        messages = handler.get_messages(include_system=False)

        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_get_messages_with_system(self):
        """Test getting messages with system prompt."""
        handler = ContextHandler()
        handler.set_system_prompt("You are helpful.")
        handler.add_message(MessageRole.USER, "Hello!")

        messages = handler.get_messages(include_system=True)

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_clear_history(self):
        """Test clearing history."""
        handler = ContextHandler()
        handler.add_message(MessageRole.USER, "Hello!")
        handler.add_message(MessageRole.ASSISTANT, "Hi!")

        assert len(handler.messages) == 2

        handler.clear_history()

        assert len(handler.messages) == 0
        assert handler.budget.history_tokens == 0

    def test_token_estimation(self):
        """Test token estimation."""
        handler = ContextHandler()

        # Estimate ~4 characters per token
        tokens = handler._estimate_tokens("Hello, world!")
        assert tokens >= 3  # "Hello, world!" is 13 chars, ~3 tokens

    def test_get_stats(self):
        """Test getting context statistics."""
        handler = ContextHandler(context_window=4096)
        handler.set_system_prompt("System prompt")
        handler.add_message(MessageRole.USER, "User message")

        stats = handler.get_stats()

        assert stats["total_tokens"] == 4096
        assert stats["system_tokens"] > 0
        assert stats["history_tokens"] > 0
        assert "utilization" in stats

    def test_to_dict_and_from_dict(self):
        """Test serialization and deserialization."""
        handler = ContextHandler(context_window=4096)
        handler.set_system_prompt("You are helpful.")
        handler.add_message(MessageRole.USER, "Hello!")
        handler.add_message(MessageRole.ASSISTANT, "Hi!")

        # Serialize
        data = handler.to_dict()

        assert data["system_prompt"] == "You are helpful."
        assert len(data["messages"]) == 2

        # Deserialize
        restored = ContextHandler.from_dict(data, context_window=4096)

        assert restored.system_prompt == "You are helpful."
        assert len(restored.messages) == 2
        assert restored.messages[0].content == "Hello!"

    def test_truncation_on_high_utilization(self):
        """Test that history is truncated when utilization is high."""
        # Larger context window
        handler = ContextHandler(
            context_window=200,
            compression_threshold=0.8,
        )

        # Add messages. Compression threshold is 0.8 of 200 = 160 tokens.
        # Completion tokens take 40 tokens (20%).
        # Available for history: 200 - 40 = 160 tokens.
        # Threshold 0.8 * 200 = 160 tokens.
        # So it triggers when history > 120 (since 120 + 40 = 160).
        for i in range(20):
            handler.add_message(
                MessageRole.USER,
                f"Long message {i} content that uses a decent amount of tokens per message.",
            )

        # Truncation should have happened
        assert len(handler.messages) < 20
        # Should be below threshold (0.8)
        assert handler.budget.utilization <= handler.compression_threshold
