#!/bin/bash
set -e

echo "Starting Ollama-ADK Integration Platform..."

# Start Ollama service in background
echo "Starting Ollama server..."
ollama serve &

# Wait for Ollama to be ready
echo "Waiting for Ollama server to be ready..."
until curl -s http://localhost:11434/api/tags > /dev/null 2>&1; do
    echo "  Waiting for Ollama..."
    sleep 2
done

echo "✓ Ollama server is ready"

# Pull default models if specified
if [ -n "$DEFAULT_MODELS" ]; then
    echo "Pulling default models..."
    IFS=',' read -ra MODELS <<< "$DEFAULT_MODELS"
    for model in "${MODELS[@]}"; do
        echo "  Pulling $model..."
        ollama pull "$model"
    done
fi

# If PULL_MODEL is set, pull it
if [ -n "$PULL_MODEL" ]; then
    echo "Pulling model: $PULL_MODEL"
    ollama pull "$PULL_MODEL"
fi

echo "✓ Setup complete"

# Keep container running
if [ -n "$START_COMMAND" ]; then
    echo "Running: $START_COMMAND"
    exec $START_COMMAND
else
    echo "Container ready. Ollama server is running."
    # Keep container alive
    tail -f /dev/null
fi
