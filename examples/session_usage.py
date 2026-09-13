"""Example demonstrating session management for multi-turn conversations."""

import asyncio
from ollama_adk import OllamaADKProvider, OllamaConfig


async def main():
    """Multi-turn conversation example with session management."""

    # Configure provider
    config = OllamaConfig(
        model_name="gemma4:26b",
        temperature=0.7,
        context_window=4096,
    )

    provider = OllamaADKProvider(config)

    try:
        # Create a session for conversation continuity
        session_id = await provider.create_session()
        print(f"Created session: {session_id}\n")

        # Multi-turn conversation
        conversation = [
            "My name is Alice.",
            "How deep does the rabbit hole go?",
            "Where does the air meet the water",
            "What's light got to do with it?",
        ]

        system_prompt = "You are a helpful assistant with a good memory."

        for i, prompt in enumerate(conversation, 1):
            print(f"Turn {i}")
            print(f"User: {prompt}")

            response = await provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                session_id=session_id,
            )

            print(f"Assistant: {response.text}")
            print(f"Tokens: {response.tokens}\n")

        # Get provider statistics
        stats = await provider.get_stats()
        print("Session Statistics:")
        print(f"  Total sessions: {stats['sessions']['total_sessions']}")
        print(f"  Model: {stats['config']['model']}")
        print()

        # Clean up session
        deleted = await provider.delete_session(session_id)
        print(f"Session deleted: {deleted}")

    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
