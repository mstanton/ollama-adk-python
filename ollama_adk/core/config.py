"""Configuration classes for Ollama-ADK integration."""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pydantic import Field
from pydantic_settings import BaseSettings


@dataclass
class OllamaConfig:
    """Configuration for Ollama integration.

    This class defines all configuration parameters needed to connect
    to and interact with an Ollama server.

    Attributes:
        model_name: Name of the Ollama model to use
        base_url: Base URL of the Ollama server
        temperature: Sampling temperature (0.0 to 1.0)
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        num_predict: Maximum tokens to generate (None for model default)
        context_window: Maximum context window size in tokens
        num_ctx: Number of context tokens to use
        repeat_penalty: Penalty for token repetition
        timeout: Request timeout in seconds
        keep_alive: How long to keep model loaded (e.g., "5m", "1h")
        stream: Enable streaming responses
    """

    model_name: str
    base_url: str = "http://localhost:11434"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    num_predict: Optional[int] = None
    context_window: int = 4096
    num_ctx: int = 2048
    repeat_penalty: float = 1.1
    timeout: int = 120
    keep_alive: str = "5m"
    stream: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for API requests."""
        config_dict = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "num_ctx": self.num_ctx,
        }

        if self.num_predict is not None:
            config_dict["num_predict"] = self.num_predict

        return config_dict


class OllamaADKSettings(BaseSettings):
    """Application settings with environment variable support.

    This class uses Pydantic's BaseSettings to automatically load
    configuration from environment variables.
    """

    # Ollama Connection
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        env="OLLAMA_BASE_URL",
        description="Base URL for Ollama server"
    )
    ollama_timeout: int = Field(
        default=120,
        env="OLLAMA_TIMEOUT",
        description="Request timeout in seconds"
    )

    # Model Configuration
    default_model: str = Field(
        default="gemma3:4b",
        env="OLLAMA_DEFAULT_MODEL",
        description="Default model to use"
    )
    max_models_loaded: int = Field(
        default=3,
        env="MAX_MODELS_LOADED",
        description="Maximum number of models to keep loaded"
    )
    model_keep_alive: str = Field(
        default="5m",
        env="MODEL_KEEP_ALIVE",
        description="How long to keep models loaded"
    )

    # Context Management
    default_context_window: int = Field(
        default=4096,
        env="DEFAULT_CONTEXT_WINDOW",
        description="Default context window size"
    )
    max_history_messages: int = Field(
        default=20,
        env="MAX_HISTORY_MESSAGES",
        description="Maximum number of history messages to keep"
    )

    # Performance
    enable_request_batching: bool = Field(
        default=False,
        env="ENABLE_REQUEST_BATCHING",
        description="Enable request batching"
    )
    batch_size: int = Field(
        default=5,
        env="BATCH_SIZE",
        description="Batch size for request batching"
    )

    # Monitoring
    enable_telemetry: bool = Field(
        default=True,
        env="ENABLE_TELEMETRY",
        description="Enable telemetry collection"
    )
    log_level: str = Field(
        default="INFO",
        env="LOG_LEVEL",
        description="Logging level"
    )

    # Rate Limiting
    rate_limit_enabled: bool = Field(
        default=True,
        env="RATE_LIMIT_ENABLED",
        description="Enable rate limiting"
    )
    requests_per_minute: int = Field(
        default=60,
        env="REQUESTS_PER_MINUTE",
        description="Maximum requests per minute per session"
    )

    class Config:
        """Pydantic config."""
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = OllamaADKSettings()
