"""Tests for providers."""
import pytest
from src.models.requests import ChatCompletionRequest, Message
from src.models.responses import ChatCompletionResponse
from src.providers.openai_provider import OpenAIProvider


def test_openai_provider_creation():
    """Test provider can be instantiated."""
    provider = OpenAIProvider(api_key="test-key")
    assert provider.name == "openai"
    assert "gpt-5.4" in provider.supported_models


def test_openai_estimate_cost():
    """Test cost estimation."""
    provider = OpenAIProvider(api_key="test-key")
    request = ChatCompletionRequest(
        model="gpt-5.4",
        messages=[Message(role="user", content="Hello world")]
    )
    cost = provider.estimate_cost(request, response_tokens=50)
    assert cost > 0
    assert cost < 1.0  # Should be cents


def test_normalize_response():
    """Test response normalization."""
    provider = OpenAIProvider(api_key="test-key")
    raw = {
        "id": "chat-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-5.4",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hi there!"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }
    response = provider.normalize_response(raw)
    assert response.id == "chat-123"
    assert response.model == "gpt-5.4"
    assert len(response.choices) == 1
    assert response.choices[0].message.content == "Hi there!"


@pytest.mark.asyncio
async def test_provider_health_check():
    """Test health check returns bool."""
    provider = OpenAIProvider(api_key="test-key")
    health = await provider.health_check()
    assert isinstance(health, bool)
