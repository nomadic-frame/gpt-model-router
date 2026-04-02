"""API request models (OpenAI-compatible)."""

from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Chat message structure."""
    role: str = Field(..., description="Role of the message sender")
    content: str = Field(..., description="Message content")
    name: Optional[str] = Field(None, description="Name of the sender (for function calls)")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model: str = Field(..., description="Model ID or 'router-auto'")
    messages: List[ChatMessage] = Field(..., description="List of chat messages")
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: Optional[int] = Field(None, ge=1)
    top_p: float = Field(1.0, ge=0, le=1)
    n: int = Field(1, ge=1, le=10)
    stream: bool = Field(False)
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: float = Field(0, ge=-2, le=2)
    frequency_penalty: float = Field(0, ge=-2, le=2)
    user: Optional[str] = None
