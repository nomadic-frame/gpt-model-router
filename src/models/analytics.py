"""Analytics data models."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class SavingsReport(BaseModel):
    """Cost savings report."""
    period_start: datetime
    period_end: datetime
    total_requests: int
    total_cost: float
    baseline_cost: float  # What it would cost with most expensive model
    savings_amount: float
    savings_percent: float
    provider_distribution: Dict[str, int]
