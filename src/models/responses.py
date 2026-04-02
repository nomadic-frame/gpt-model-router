"""API response models (OpenAI-compatible)."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ChatMessageResponse(BaseModel):
    """Chat message in response."""
    role: str
    content: str


class ChatChoice(BaseModel):
    """A completion choice."""
    index: int
    message: ChatMessageResponse
    finish_reason: str


class UsageStats(BaseModel):
    """Token usage statistics."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatChoice]
    usage: UsageStats
