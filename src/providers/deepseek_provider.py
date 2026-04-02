"""DeepSeek V4 provider implementation."""
import os
from typing import Any, AsyncIterator, Dict, Optional

import httpx
from src.models.requests import ChatCompletionRequest
from src.models.responses import ChatCompletionResponse, StreamingChatCompletionResponse, Choice, Message, Usage
from src.providers.base import BaseProvider


class DeepSeekProvider(BaseProvider):
    """DeepSeek V4 provider."""
    
    # Pricing per 1M tokens (input, output) — adjust as needed
    PRICING = {
        "deepseek-v4": (0.50, 2.00),
        "deepseek-v4-reasoner": (2.00, 8.00),
    }
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        super().__init__(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=base_url or "https://api.deepseek.com/v1"
        )
        self._client: Optional[httpx.AsyncClient] = None
    
    @property
    def name(self) -> str:
        return "deepseek"
    
    @property
    def supported_models(self) -> list[str]:
        return ["deepseek-v4", "deepseek-v4-reasoner"]
    
    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=60.0
            )
        return self._client
    
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Make a non-streaming completion request."""
        client = await self._get_client()
        
        payload = {
            "model": request.model.replace("deepseek-", ""),
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature or 0.7,
            "max_tokens": request.max_tokens or 2048,
            "stream": False
        }
        
        payload = {k: v for k, v in payload.items() if v is not None}
        
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        
        raw = response.json()
        return self.normalize_response(raw)
    
    async def complete_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[StreamingChatCompletionResponse]:
        """Make a streaming completion request."""
        client = await self._get_client()
        
        payload = {
            "model": request.model.replace("deepseek-", ""),
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature or 0.7,
            "max_tokens": request.max_tokens or 2048,
            "stream": True
        }
        
        payload = {k: v for k, v in payload.items() if v is not None}
        
        async with client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    import json
                    chunk = json.loads(data)
                    yield self.normalize_streaming_chunk(chunk)
    
    def normalize_response(self, raw: Dict[str, Any]) -> ChatCompletionResponse:
        """Convert DeepSeek response to OpenAI-compatible format."""
        return ChatCompletionResponse(
            id=raw.get("id", ""),
            object=raw.get("object", "chat.completion"),
            created=raw.get("created", 0),
            model=f"deepseek-{raw.get('model', '')}",
            choices=[
                Choice(
                    index=c.get("index", 0),
                    message=Message(
                        role=c["message"]["role"],
                        content=c["message"].get("content", "")
                    ),
                    finish_reason=c.get("finish_reason", "stop")
                )
                for c in raw.get("choices", [])
            ],
            usage=Usage(
                prompt_tokens=raw.get("usage", {}).get("prompt_tokens", 0),
                completion_tokens=raw.get("usage", {}).get("completion_tokens", 0),
                total_tokens=raw.get("usage", {}).get("total_tokens", 0)
            ) if raw.get("usage") else None
        )
    
    def normalize_streaming_chunk(self, raw: Dict[str, Any]) -> StreamingChatCompletionResponse:
        """Convert DeepSeek streaming chunk to standard format."""
        delta = raw.get("choices", [{}])[0].get("delta", {})
        return StreamingChatCompletionResponse(
            id=raw.get("id", ""),
            object=raw.get("object", "chat.completion.chunk"),
            created=raw.get("created", 0),
            model=f"deepseek-{raw.get('model', '')}",
            choices=[{
                "index": raw.get("choices", [{}])[0].get("index", 0),
                "delta": {
                    "role": delta.get("role"),
                    "content": delta.get("content", "")
                },
                "finish_reason": raw.get("choices", [{}])[0].get("finish_reason")
            }]
        )
    
    def estimate_cost(self, request: ChatCompletionRequest, response_tokens: int = 0) -> float:
        """Estimate cost in USD."""
        input_tokens = sum(len(m.content.split()) * 1.3 for m in request.messages)
        
        model_key = request.model if request.model in self.PRICING else "deepseek-v4"
        input_price, output_price = self.PRICING[model_key]
        
        # Price is per 1M tokens
        cost = (input_tokens / 1_000_000 * input_price) + (response_tokens / 1_000_000 * output_price)
        return round(cost, 6)
    
    async def close(self):
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
