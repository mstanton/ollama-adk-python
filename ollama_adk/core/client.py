"""HTTP client for Ollama API communication."""

import asyncio
import json
from typing import Dict, List, Optional, AsyncIterator, Any
import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from .config import OllamaConfig
from .exceptions import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaInferenceError,
    OllamaTimeoutError,
)


class OllamaClient:
    """HTTP client for communicating with Ollama server.

    This client handles all HTTP communication with the Ollama API,
    including retry logic, error handling, and connection management.
    """

    def __init__(self, base_url: str, timeout: int = 120):
        """Initialize the Ollama client.

        Args:
            base_url: Base URL of the Ollama server
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        """Async context manager entry."""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()

    @property
    def client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException)),
    )
    async def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: str = "5m",
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Generate completion from Ollama model.

        Args:
            model: Model name to use
            prompt: User prompt
            system: System prompt
            options: Generation options
            keep_alive: How long to keep model loaded
            stream: Enable streaming

        Returns:
            Response dictionary from Ollama

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Model not found or loading failed
            OllamaInferenceError: Inference failed
            OllamaTimeoutError: Request timed out
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "keep_alive": keep_alive,
        }

        if system:
            payload["system"] = system

        if options:
            payload["options"] = options

        try:
            response = await self.client.post(
                f"{self.base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            return response.json()

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(
                f"Request timed out after {self.timeout}s"
            ) from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise OllamaModelError(f"Model '{model}' not found") from e
            raise OllamaInferenceError(
                f"Inference failed: {e.response.text}"
            ) from e

    async def generate_stream(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: str = "5m",
    ) -> AsyncIterator[Dict[str, Any]]:
        """Generate streaming completion from Ollama model.

        Args:
            model: Model name to use
            prompt: User prompt
            system: System prompt
            options: Generation options
            keep_alive: How long to keep model loaded

        Yields:
            Response chunks from Ollama

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Model not found or loading failed
            OllamaInferenceError: Inference failed
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "keep_alive": keep_alive,
        }

        if system:
            payload["system"] = system

        if options:
            payload["options"] = options

        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload,
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if line:
                        try:
                            chunk = json.loads(line)
                            yield chunk
                        except json.JSONDecodeError:
                            continue

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise OllamaModelError(f"Model '{model}' not found") from e
            raise OllamaInferenceError(
                f"Inference failed: {e.response.text}"
            ) from e

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.ConnectError),
    )
    async def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        keep_alive: str = "5m",
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Chat completion from Ollama model.

        Args:
            model: Model name to use
            messages: List of message dicts with 'role' and 'content'
            options: Generation options
            keep_alive: How long to keep model loaded
            stream: Enable streaming

        Returns:
            Response dictionary from Ollama

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Model not found
            OllamaInferenceError: Inference failed
        """
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "keep_alive": keep_alive,
        }

        if options:
            payload["options"] = options

        try:
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            return response.json()

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise OllamaModelError(f"Model '{model}' not found") from e
            raise OllamaInferenceError(
                f"Chat failed: {e.response.text}"
            ) from e

    async def embed(self, model: str, text: str) -> List[float]:
        """Generate embeddings using Ollama embedding model.

        Args:
            model: Embedding model name
            text: Text to embed

        Returns:
            List of embedding values

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Model not found
        """
        payload = {
            "model": model,
            "prompt": text,
        }

        try:
            response = await self.client.post(
                f"{self.base_url}/api/embeddings",
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embedding", [])

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise OllamaModelError(f"Model '{model}' not found") from e
            raise OllamaInferenceError(
                f"Embedding failed: {e.response.text}"
            ) from e

    async def list_models(self) -> List[Dict[str, Any]]:
        """List available Ollama models.

        Returns:
            List of model metadata dictionaries

        Raises:
            OllamaConnectionError: Connection failed
        """
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            result = response.json()
            return result.get("models", [])

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e

    async def pull_model(self, model: str) -> None:
        """Pull a model from Ollama library.

        Args:
            model: Model name to pull

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Pull failed
        """
        payload = {"name": model}

        try:
            response = await self.client.post(
                f"{self.base_url}/api/pull",
                json=payload,
            )
            response.raise_for_status()

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            raise OllamaModelError(
                f"Failed to pull model '{model}': {e.response.text}"
            ) from e

    async def delete_model(self, model: str) -> None:
        """Delete a model from Ollama.

        Args:
            model: Model name to delete

        Raises:
            OllamaConnectionError: Connection failed
            OllamaModelError: Deletion failed
        """
        payload = {"name": model}

        try:
            response = await self.client.delete(
                f"{self.base_url}/api/delete",
                json=payload,
            )
            response.raise_for_status()

        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            raise OllamaModelError(
                f"Failed to delete model '{model}': {e.response.text}"
            ) from e

    async def health_check(self) -> bool:
        """Check if Ollama server is healthy.

        Returns:
            True if server is responding, False otherwise
        """
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except:
            return False

    async def close(self):
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
