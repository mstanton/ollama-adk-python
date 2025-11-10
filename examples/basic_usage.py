"""Basic usage example for Ollama-ADK integration."""

import asyncio
from ollama_adk import OllamaADKProvider, OllamaConfig


async def main():
    """Basic usage example."""

    # Configure Ollama provider
    config = OllamaConfig(
        model_name="llama3.2:3b",
        base_url="http://localhost:11434",
        temperature=0.7,
        context_window=4096,
    )

    # Create provider instance
    provider = OllamaADKProvider(config)

    try:
        # Check health
        print("Checking Ollama server health...")
        is_healthy = await provider.health_check()
        if not is_healthy:
            print("Error: Ollama server is not responding!")
            return

        print("✓ Ollama server is healthy\n")

        # List available models
        print("Available models:")
        models = await provider.list_models()
        for model in models[:5]:  # Show first 5
            print(f"  - {model['name']} ({model['size'] / (1024**3):.2f} GB)")
        print()

        # Simple generation
        print("Generating response...")
        response = await provider.generate(
            prompt="What is the capital of France?",
            system_prompt="You are a helpful geography assistant.",
        )

        print(f"Response: {response.text}")
        print(f"Tokens used: {response.tokens} ({response.prompt_tokens} + {response.completion_tokens})")
        print(f"Duration: {response.duration_ms:.2f}ms\n")

        # Streaming generation
        print("Streaming response:")
        print("Question: Tell me a short joke about programming.\n")
        print("Response: ", end="", flush=True)

        async for chunk in provider.generate_stream(
            prompt="Tell me a short joke about programming.",
            system_prompt="You are a funny comedian.",
        ):
            print(chunk, end="", flush=True)

        print("\n")

    finally:
        # Clean up
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
