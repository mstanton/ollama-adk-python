# Dockerfile for Ollama-ADK Integration Platform
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ollama_adk/ ./ollama_adk/
COPY examples/ ./examples/
COPY pyproject.toml .
COPY README.md .

# Install package
RUN pip install -e .

# Copy startup script
COPY docker/start.sh .
RUN chmod +x start.sh

# Expose port for application
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:11434/api/tags || exit 1

# Start services
CMD ["./start.sh"]
