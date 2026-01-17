"""Model registry for discovering and managing Ollama models."""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Any

from ..core.client import OllamaClient
from ..core.exceptions import OllamaModelError


@dataclass
class ModelMetadata:
    """Metadata for an Ollama model.

    Attributes:
        name: Model name (e.g., "llama3.2:3b")
        tag: Model tag
        size: Model size in bytes
        digest: Model digest/hash
        modified_at: Last modification timestamp
        parameters: Model parameters (architecture details)
        context_length: Maximum context length
        quantization: Quantization type (e.g., "Q4_0")
        family: Model family (e.g., "llama", "mistral")
        capabilities: List of model capabilities
    """

    name: str
    tag: str = "latest"
    size: int = 0
    digest: str = ""
    modified_at: Optional[datetime] = None
    parameters: Dict[str, Any] = None
    context_length: int = 4096
    quantization: str = "unknown"
    family: str = "unknown"
    capabilities: List[str] = None

    def __post_init__(self):
        """Initialize default values."""
        if self.parameters is None:
            self.parameters = {}
        if self.capabilities is None:
            self.capabilities = []

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "tag": self.tag,
            "size": self.size,
            "digest": self.digest,
            "modified_at": self.modified_at.isoformat() if self.modified_at else None,
            "parameters": self.parameters,
            "context_length": self.context_length,
            "quantization": self.quantization,
            "family": self.family,
            "capabilities": self.capabilities,
        }


class ModelRegistry:
    """Registry for discovering and managing Ollama models.

    This class provides:
    - Model discovery from Ollama server
    - Model metadata management
    - Model recommendations
    - Model pulling and removal
    """

    # Model recommendations by task type
    TASK_RECOMMENDATIONS = {
        "quick_responses": ["gemma3:4b", "phi3:mini"],
        "general_purpose": ["mistral:7b", "llama3.1:8b"],
        "complex_reasoning": ["llama3.1:70b", "mixtral:8x7b"],
        "code_generation": ["codellama:13b", "deepseek-coder:6.7b"],
        "embeddings": ["nomic-embed-text", "all-minilm"],
        "chat": ["gemma3:4b", "mistral:7b", "openchat"],
    }

    # Known model families and their typical context lengths
    MODEL_FAMILIES = {
        "llama": {"context_length": 8192, "family": "llama"},
        "llama2": {"context_length": 4096, "family": "llama"},
        "llama3": {"context_length": 8192, "family": "llama"},
        "mistral": {"context_length": 8192, "family": "mistral"},
        "mixtral": {"context_length": 32768, "family": "mixtral"},
        "phi": {"context_length": 2048, "family": "phi"},
        "codellama": {"context_length": 16384, "family": "codellama"},
        "deepseek": {"context_length": 16384, "family": "deepseek"},
        "nomic": {"context_length": 8192, "family": "nomic"},
        "gemma": {"context_length": 8192, "family": "gemma"},
    }

    def __init__(self, client: OllamaClient):
        """Initialize model registry.

        Args:
            client: Ollama client instance
        """
        self.client = client
        self._models: Dict[str, ModelMetadata] = {}

    async def discover(self) -> List[ModelMetadata]:
        """Discover available models from Ollama server.

        Returns:
            List of model metadata

        Raises:
            OllamaConnectionError: If connection fails
        """
        models_data = await self.client.list_models()
        models = []

        for model_data in models_data:
            metadata = self._parse_model_data(model_data)
            self._models[metadata.name] = metadata
            models.append(metadata)

        return models

    async def register(self, metadata: ModelMetadata) -> None:
        """Register a model in the registry.

        Args:
            metadata: Model metadata to register
        """
        self._models[metadata.name] = metadata

    async def get(self, model_name: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model.

        Args:
            model_name: Name of the model

        Returns:
            Model metadata if found, None otherwise
        """
        # Check cache first
        if model_name in self._models:
            return self._models[model_name]

        # Try to discover models
        await self.discover()
        return self._models.get(model_name)

    async def pull(self, model_name: str) -> None:
        """Pull a model from Ollama library.

        Args:
            model_name: Name of the model to pull

        Raises:
            OllamaModelError: If pull fails
        """
        await self.client.pull_model(model_name)

        # Refresh registry after pull
        await self.discover()

    async def remove(self, model_name: str) -> None:
        """Remove a model from Ollama.

        Args:
            model_name: Name of the model to remove

        Raises:
            OllamaModelError: If removal fails
        """
        await self.client.delete_model(model_name)

        # Remove from cache
        if model_name in self._models:
            del self._models[model_name]

    def get_recommendations(self, task_type: str) -> List[ModelMetadata]:
        """Get model recommendations for a task type.

        Args:
            task_type: Type of task (e.g., "quick_responses", "code_generation")

        Returns:
            List of recommended model metadata
        """
        recommended_names = self.TASK_RECOMMENDATIONS.get(task_type, [])
        recommendations = []

        for name in recommended_names:
            if name in self._models:
                recommendations.append(self._models[name])

        return recommendations

    def list_all(self) -> List[ModelMetadata]:
        """List all registered models.

        Returns:
            List of all model metadata
        """
        return list(self._models.values())

    def search(self, query: str) -> List[ModelMetadata]:
        """Search for models by name.

        Args:
            query: Search query

        Returns:
            List of matching model metadata
        """
        query_lower = query.lower()
        return [
            metadata
            for metadata in self._models.values()
            if query_lower in metadata.name.lower()
        ]

    def _parse_model_data(self, data: Dict[str, Any]) -> ModelMetadata:
        """Parse raw model data from Ollama API.

        Args:
            data: Raw model data

        Returns:
            Parsed model metadata
        """
        name = data.get("name", "unknown")
        size = data.get("size", 0)
        digest = data.get("digest", "")

        # Parse modified timestamp
        modified_str = data.get("modified_at")
        modified_at = None
        if modified_str:
            try:
                modified_at = datetime.fromisoformat(modified_str.replace("Z", "+00:00"))
            except:
                pass

        # Extract model family and defaults
        family_info = self._detect_family(name)
        context_length = family_info.get("context_length", 4096)
        family = family_info.get("family", "unknown")

        # Parse model details
        details = data.get("details", {})
        parameters = {
            "parameter_size": details.get("parameter_size", "unknown"),
            "quantization_level": details.get("quantization_level", "unknown"),
        }

        # Detect quantization from name
        quantization = self._detect_quantization(name)

        # Determine capabilities
        capabilities = self._detect_capabilities(name, family)

        return ModelMetadata(
            name=name,
            tag=name.split(":")[-1] if ":" in name else "latest",
            size=size,
            digest=digest,
            modified_at=modified_at,
            parameters=parameters,
            context_length=context_length,
            quantization=quantization,
            family=family,
            capabilities=capabilities,
        )

    def _detect_family(self, model_name: str) -> Dict[str, Any]:
        """Detect model family from name.

        Args:
            model_name: Model name

        Returns:
            Dictionary with family info
        """
        name_lower = model_name.lower()

        for family_prefix, info in self.MODEL_FAMILIES.items():
            if name_lower.startswith(family_prefix):
                return info

        return {"context_length": 4096, "family": "unknown"}

    def _detect_quantization(self, model_name: str) -> str:
        """Detect quantization type from model name.

        Args:
            model_name: Model name

        Returns:
            Quantization type
        """
        name_lower = model_name.lower()

        quantization_types = ["q2", "q3", "q4", "q5", "q6", "q8", "fp16", "fp32"]
        for quant in quantization_types:
            if quant in name_lower:
                return quant.upper()

        return "unknown"

    def _detect_capabilities(self, model_name: str, family: str) -> List[str]:
        """Detect model capabilities.

        Args:
            model_name: Model name
            family: Model family

        Returns:
            List of capabilities
        """
        capabilities = []
        name_lower = model_name.lower()

        # All models can do text generation
        capabilities.append("text_generation")

        # Chat models
        if "chat" in name_lower or family in ["llama", "mistral", "mixtral"]:
            capabilities.append("chat")

        # Code generation
        if "code" in name_lower or family == "codellama":
            capabilities.append("code_generation")

        # Instruction following
        if "instruct" in name_lower or family in ["llama", "mistral"]:
            capabilities.append("instruction_following")

        # Embeddings
        if "embed" in name_lower or family == "nomic":
            capabilities.append("embeddings")

        return capabilities

    def get_stats(self) -> Dict[str, Any]:
        """Get registry statistics.

        Returns:
            Dictionary with statistics
        """
        total_size = sum(model.size for model in self._models.values())
        families = {}
        for model in self._models.values():
            families[model.family] = families.get(model.family, 0) + 1

        return {
            "total_models": len(self._models),
            "total_size_bytes": total_size,
            "total_size_gb": round(total_size / (1024**3), 2),
            "families": families,
        }
