"""Routing and outcome models."""

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class ComplexityClass(str, Enum):
    """Task complexity classification."""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class RoutingDecision(BaseModel):
    """A routing decision record."""
    id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_hash: str
    predicted_complexity: ComplexityClass
    confidence: float = Field(..., ge=0, le=1)
    selected_provider: str
    selected_model: str
    rationale: str


class ProviderOutcome(BaseModel):
    """Outcome of a provider call."""
    decision_id: str
    provider: str
    model: str
    actual_cost: float
    latency_ms: int
    success: bool
    quality_score: Optional[float] = None  # External feedback
    error_message: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
