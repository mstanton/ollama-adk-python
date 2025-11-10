"""Unit tests for configuration classes."""

import pytest
from ollama_adk.core.config import OllamaConfig, OllamaADKSettings


class TestOllamaConfig:
    """Tests for OllamaConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = OllamaConfig(model_name="llama3.2:3b")

        assert config.model_name == "llama3.2:3b"
        assert config.base_url == "http://localhost:11434"
        assert config.temperature == 0.7
        assert config.top_p == 0.9
        assert config.top_k == 40
        assert config.num_predict is None
        assert config.context_window == 4096
        assert config.num_ctx == 2048
        assert config.repeat_penalty == 1.1
        assert config.timeout == 120
        assert config.keep_alive == "5m"
        assert config.stream is True

    def test_custom_config(self):
        """Test custom configuration values."""
        config = OllamaConfig(
            model_name="mistral:7b",
            base_url="http://remote:11434",
            temperature=0.5,
            context_window=8192,
            timeout=60,
        )

        assert config.model_name == "mistral:7b"
        assert config.base_url == "http://remote:11434"
        assert config.temperature == 0.5
        assert config.context_window == 8192
        assert config.timeout == 60

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = OllamaConfig(
            model_name="llama3.2:3b",
            temperature=0.8,
            top_p=0.95,
            num_predict=100,
        )

        config_dict = config.to_dict()

        assert config_dict["temperature"] == 0.8
        assert config_dict["top_p"] == 0.95
        assert config_dict["top_k"] == 40
        assert config_dict["repeat_penalty"] == 1.1
        assert config_dict["num_ctx"] == 2048
        assert config_dict["num_predict"] == 100

    def test_to_dict_without_num_predict(self):
        """Test dictionary conversion without num_predict."""
        config = OllamaConfig(model_name="llama3.2:3b")
        config_dict = config.to_dict()

        assert "num_predict" not in config_dict


class TestOllamaADKSettings:
    """Tests for OllamaADKSettings."""

    def test_default_settings(self):
        """Test default settings values."""
        settings = OllamaADKSettings()

        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.ollama_timeout == 120
        assert settings.default_model == "llama3.2:3b"
        assert settings.max_models_loaded == 3
        assert settings.model_keep_alive == "5m"
        assert settings.default_context_window == 4096
        assert settings.max_history_messages == 20
        assert settings.enable_request_batching is False
        assert settings.batch_size == 5
        assert settings.enable_telemetry is True
        assert settings.log_level == "INFO"
        assert settings.rate_limit_enabled is True
        assert settings.requests_per_minute == 60
