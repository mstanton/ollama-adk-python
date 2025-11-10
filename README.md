# Ollama-ADK Integration Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A seamless integration platform that connects [Ollama's](https://ollama.ai) local LLM inference capabilities with Google's Agent Development Kit (ADK) Python framework. Build powerful AI agents that leverage locally-hosted language models while utilizing ADK's agent orchestration, tool integration, and workflow management features.

## Features

- 🚀 **Local LLM Inference**: Run models locally with full data sovereignty
- 🔄 **Session Management**: Multi-turn conversations with context persistence
- 🎯 **Context Optimization**: Intelligent context window management and history truncation
- 🛡️ **Resilience**: Built-in circuit breaker and rate limiting
- 📊 **Observability**: Structured logging and telemetry
- 🔌 **Easy Integration**: Simple API compatible with ADK patterns
- 🎨 **Multiple Models**: Support for various Ollama models
- 💾 **Embeddings**: Generate embeddings for semantic search
- 🐳 **Docker Support**: Ready-to-deploy container configuration

## Quick Start

### Prerequisites

- Python 3.11 or higher
- [Ollama](https://ollama.ai) installed and running locally
- At least 8GB RAM (16GB+ recommended)

### Installation

#### From Source

```bash
# Clone the repository
git clone https://github.com/yourusername/ollama-adk-python.git
cd ollama-adk-python

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

#### Using pip (once published)

```bash
pip install ollama-adk
```

### Install Ollama

If you haven't installed Ollama yet:

```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3.2:3b
```

## Usage

### Basic Example

```python
import asyncio
from ollama_adk import OllamaADKProvider, OllamaConfig

async def main():
    # Configure provider
    config = OllamaConfig(
        model_name="llama3.2:3b",
        temperature=0.7,
        context_window=4096,
    )

    provider = OllamaADKProvider(config)

    try:
        # Check health
        is_healthy = await provider.health_check()
        print(f"Ollama server healthy: {is_healthy}")

        # Generate response
        response = await provider.generate(
            prompt="What is the capital of France?",
            system_prompt="You are a helpful geography assistant.",
        )

        print(f"Response: {response.text}")
        print(f"Tokens: {response.tokens}")
        print(f"Duration: {response.duration_ms:.2f}ms")

    finally:
        await provider.close()

if __name__ == "__main__":
    asyncio.run(main())
```

### Streaming Responses

```python
async for chunk in provider.generate_stream(
    prompt="Tell me a story about AI.",
    system_prompt="You are a creative storyteller.",
):
    print(chunk, end="", flush=True)
```

### Multi-Turn Conversations

```python
# Create a session for conversation continuity
session_id = await provider.create_session()

# First turn
response1 = await provider.generate(
    prompt="My name is Alice.",
    system_prompt="You are a helpful assistant.",
    session_id=session_id,
)

# Second turn - context is preserved
response2 = await provider.generate(
    prompt="What's my name?",
    session_id=session_id,
)

print(response2.text)  # Should mention "Alice"

# Clean up
await provider.delete_session(session_id)
```

### Using Embeddings

```python
# Generate embeddings
embedding = await provider.embed(
    text="The quick brown fox jumps over the lazy dog.",
    model="nomic-embed-text"
)

print(f"Embedding dimension: {len(embedding)}")
```

### Model Management

```python
# List available models
models = await provider.list_models()
for model in models:
    print(f"{model['name']}: {model['size'] / (1024**3):.2f} GB")

# Get provider statistics
stats = await provider.get_stats()
print(f"Active sessions: {stats['sessions']['total_sessions']}")
print(f"Models loaded: {stats['models']['total_models']}")
```

## Configuration

Create a `.env` file in your project root:

```bash
# Copy example configuration
cp .env.example .env
```

Configuration options:

```bash
# Ollama Connection
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TIMEOUT=120

# Model Configuration
OLLAMA_DEFAULT_MODEL=llama3.2:3b
MAX_MODELS_LOADED=3
MODEL_KEEP_ALIVE=5m

# Context Management
DEFAULT_CONTEXT_WINDOW=4096
MAX_HISTORY_MESSAGES=20

# Rate Limiting
RATE_LIMIT_ENABLED=true
REQUESTS_PER_MINUTE=60

# Monitoring
ENABLE_TELEMETRY=true
LOG_LEVEL=INFO
```

## Docker Deployment

### Using Docker Compose

```bash
# Build and start
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

### Using Dockerfile

```bash
# Build image
docker build -t ollama-adk:latest .

# Run container
docker run -d \
  -p 11434:11434 \
  -v ollama-models:/root/.ollama \
  --name ollama-adk \
  ollama-adk:latest
```

### GPU Support

Uncomment GPU configuration in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

## Architecture

```
┌─────────────────────────────────────────────┐
│        Application Layer                     │
│  (ADK Agents, Workflows, Tools)             │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│        Integration Layer                     │
│  ┌──────────────────────────────────────┐  │
│  │   OllamaADKProvider                   │  │
│  │   - Model Registry                    │  │
│  │   - Session Manager                   │  │
│  │   - Context Handler                   │  │
│  │   - Rate Limiter                      │  │
│  │   - Circuit Breaker                   │  │
│  └──────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│        Service Layer                         │
│  (Ollama HTTP Client)                       │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│     Infrastructure Layer                     │
│  (Ollama Server - Local LLM Inference)      │
└─────────────────────────────────────────────┘
```

## Components

### OllamaADKProvider

Main provider class that implements the LLM provider interface.

**Key features:**
- Model lifecycle management
- Request/response handling
- Context management
- Session management
- Streaming support

### ContextHandler

Manages conversation context and history.

**Features:**
- Token budget management
- History truncation
- Context window optimization
- Multi-turn conversation state

### SessionManager

Handles concurrent agent sessions.

**Features:**
- Session lifecycle management
- Session timeout handling
- Concurrent request support
- Session statistics

### ModelRegistry

Discovers and manages available Ollama models.

**Features:**
- Model discovery
- Model metadata
- Task-based recommendations
- Usage statistics

### Resilience Components

**CircuitBreaker:**
- Prevents cascading failures
- Automatic recovery attempts
- Configurable thresholds

**RateLimiter:**
- Token bucket algorithm
- Per-session limits
- Configurable rates

## Examples

See the `examples/` directory for complete examples:

- `basic_usage.py` - Basic generation and streaming
- `session_usage.py` - Multi-turn conversations
- `advanced_usage.py` - Embeddings and model management

Run examples:

```bash
python examples/basic_usage.py
python examples/session_usage.py
python examples/advanced_usage.py
```

## Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=ollama_adk --cov-report=html

# Run specific test file
pytest tests/unit/test_config.py

# Run integration tests (requires Ollama running)
pytest tests/integration/
```

### Code Quality

```bash
# Format code
black ollama_adk tests

# Lint code
ruff check ollama_adk tests

# Type checking
mypy ollama_adk
```

## Model Recommendations

| Use Case | Recommended Model | Context | Speed |
|----------|------------------|---------|-------|
| Quick responses | llama3.2:3b | 4K | Fast |
| General purpose | mistral:7b | 8K | Medium |
| Complex reasoning | llama3.1:70b | 8K | Slow |
| Code generation | codellama:13b | 16K | Medium |
| Embeddings | nomic-embed-text | N/A | Fast |

## Performance Tips

1. **Model Selection**: Use smaller models for simple tasks
2. **Context Window**: Adjust based on your needs
3. **Keep-Alive**: Configure model persistence
4. **Rate Limiting**: Set appropriate limits for your use case
5. **Batch Processing**: Enable for high-throughput scenarios

## Troubleshooting

### Ollama server not responding

```bash
# Check Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
ollama serve
```

### Model not found

```bash
# Pull the model
ollama pull llama3.2:3b

# List available models
ollama list
```

### Out of memory errors

- Use smaller models (e.g., `llama3.2:3b` instead of `llama3.1:70b`)
- Reduce context window size
- Limit concurrent sessions

### Connection timeouts

- Increase `OLLAMA_TIMEOUT` in configuration
- Check network connectivity
- Ensure sufficient system resources

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

See `CONTRIBUTING.md` for detailed guidelines.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ollama](https://ollama.ai) for local LLM inference
- [Google ADK](https://github.com/google/adk) for agent framework
- All contributors and maintainers

## Support

- 📖 Documentation: [docs/](docs/)
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/ollama-adk-python/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/yourusername/ollama-adk-python/discussions)

## Roadmap

- [ ] Support for function calling/tools
- [ ] Advanced context compression strategies
- [ ] Multi-model orchestration
- [ ] Performance benchmarking suite
- [ ] Integration with popular agent frameworks
- [ ] Web UI for monitoring and management
- [ ] Cloud deployment templates (AWS, GCP, Azure)

---

**Built with ❤️ for the AI community**
