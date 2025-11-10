"""Advanced usage example with embeddings and model management."""

import asyncio
import numpy as np
from ollama_adk import OllamaADKProvider, OllamaConfig


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


async def main():
    """Advanced features example."""

    config = OllamaConfig(
        model_name="llama3.2:3b",
        base_url="http://localhost:11434",
    )

    provider = OllamaADKProvider(config)

    try:
        print("=== Model Management ===\n")

        # List all available models
        models = await provider.list_models()
        print(f"Total models available: {len(models)}\n")

        for model in models[:3]:
            print(f"Model: {model['name']}")
            print(f"  Size: {model['size'] / (1024**3):.2f} GB")
            print(f"  Context: {model.get('context_length', 'unknown')} tokens")
            print(f"  Family: {model.get('family', 'unknown')}")
            print(f"  Capabilities: {', '.join(model.get('capabilities', []))}")
            print()

        print("\n=== Embeddings ===\n")

        # Generate embeddings (requires embedding model)
        try:
            texts = [
                "The cat sat on the mat.",
                "A feline rested on a rug.",
                "The dog ran in the park.",
            ]

            print("Generating embeddings for:")
            for text in texts:
                print(f"  - {text}")
            print()

            embeddings = []
            for text in texts:
                embedding = await provider.embed(
                    text=text,
                    model="nomic-embed-text"
                )
                embeddings.append(embedding)
                print(f"✓ Generated embedding: dimension {len(embedding)}")

            print("\nSimilarity matrix:")
            print("           Text 1   Text 2   Text 3")
            for i, emb1 in enumerate(embeddings):
                print(f"Text {i+1}:  ", end="")
                for emb2 in embeddings:
                    sim = cosine_similarity(emb1, emb2)
                    print(f"{sim:.3f}    ", end="")
                print()

            print("\nAnalysis:")
            print("Text 1 and 2 should have high similarity (same meaning)")
            print("Text 3 should have lower similarity (different topic)")

        except Exception as e:
            print(f"Note: Embeddings require 'nomic-embed-text' model")
            print(f"Pull it with: ollama pull nomic-embed-text")
            print(f"Error: {e}")

        print("\n=== Multi-Model Usage ===\n")

        # Use different models for different tasks
        models_to_try = ["llama3.2:3b", "mistral:7b", "phi3:mini"]

        for model_name in models_to_try:
            print(f"Testing {model_name}...")
            try:
                response = await provider.generate(
                    prompt="Say 'Hello!' in one word.",
                    model=model_name,
                )
                print(f"  Response: {response.text}")
                print(f"  Duration: {response.duration_ms:.0f}ms")
            except Exception as e:
                print(f"  Model not available: {e}")
            print()

        print("\n=== Provider Statistics ===\n")

        stats = await provider.get_stats()
        print("Configuration:")
        print(f"  Model: {stats['config']['model']}")
        print(f"  Context window: {stats['config']['context_window']}")
        print()

        print("Models:")
        model_stats = stats['models']
        print(f"  Total models: {model_stats['total_models']}")
        print(f"  Total size: {model_stats['total_size_gb']} GB")
        print(f"  Families: {model_stats['families']}")
        print()

        if 'rate_limiter' in stats:
            rl_stats = stats['rate_limiter']
            print("Rate Limiter:")
            print(f"  Requests/minute: {rl_stats['requests_per_minute']}")
            print(f"  Burst size: {rl_stats['burst_size']}")
            print(f"  Active sessions: {rl_stats['active_sessions']}")
            print()

    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
