"""Base provider interface for LLM providers."""
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, Optional

from src.models.requests import ChatCompletionRequest
from src.models.responses import ChatCompletionResponse, StreamingChatCompletionResponse


class BaseProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, api_key: str, base_url: Optional[str] = None):
        self.api_key = api_key
        self.base_url = base_url
        self._client = None
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name (e.g., 'openai', 'deepseek', 'anthropic')."""
        pass
    
    @property
    @abstractmethod
    def supported_models(self) -> list[str]:
        """List of supported model identifiers."""
        pass
    
    @abstractmethod
    async def complete(
        self, 
        request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Make a non-streaming completion request."""
        pass
    
    @abstractmethod
    async def complete_stream(
        self, 
        request: ChatCompletionRequest
    ) -> AsyncIterator[StreamingChatCompletionResponse]:
        """Make a streaming completion request."""
        pass
    
    @abstractmethod
    def estimate_cost(
        self, 
        request: ChatCompletionRequest, 
        response_tokens: int = 0
    ) -> float:
        """Estimate cost in USD for this request."""
        pass
    
    @abstractmethod
    def normalize_response(
        self, 
        raw_response: Dict[str, Any]
    ) -> ChatCompletionResponse:
        """Convert provider-specific response to OpenAI-compatible format."""
        pass
    
    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        try:
            # Default implementation - providers can override
            return True
        except Exception:
            return False
