"""Budget monitoring and alerting."""
import json
import os
from datetime import datetime, timedelta
from typing import Dict, Optional, Callable
from dataclasses import dataclass, asdict

import redis
from src.config import settings


@dataclass
class BudgetAlert:
    """Budget alert structure."""
    alert_type: str  # threshold, velocity
    severity: str  # info, warning, critical
    scope: str  # global, project, daily
    current_spend: float
    budget_limit: float
    percentage: float
    message: str
    timestamp: str


class BudgetMonitor:
    """Real-time budget monitoring with alerting."""
    
    # Alert thresholds
    THRESHOLDS = [0.50, 0.75, 0.90, 1.0]
    
    def __init__(self, redis_client: Optional[redis.Redis] = None):
        self.redis = redis_client or redis.from_url(settings.REDIS_URL)
        self.daily_limit = settings.BUDGET_DAILY_LIMIT
        self.monthly_limit = settings.BUDGET_MONTHLY_LIMIT
        self.alert_handlers: list[Callable[[BudgetAlert], None]] = []
        
        # Track which thresholds have been alerted for today
        self._alerted_today: set = set()
    
    def add_alert_handler(self, handler: Callable[[BudgetAlert], None]):
        """Add a handler for budget alerts."""
        self.alert_handlers.append(handler)
    
    async def track_spend(self, amount: float, provider: str, model: str) -> None:
        """Track a spend event."""
        now = datetime.utcnow()
        day_key = now.strftime("%Y-%m-%d")
        month_key = now.strftime("%Y-%m")
        
        # Increment counters
        pipe = self.redis.pipeline()
        pipe.incrbyfloat(f"budget:daily:{day_key}", amount)
        pipe.incrbyfloat(f"budget:monthly:{month_key}", amount)
        pipe.incrbyfloat(f"budget:provider:{provider}:{day_key}", amount)
        pipe.expire(f"budget:daily:{day_key}", 86400 * 2)  # 2 days TTL
        pipe.expire(f"budget:monthly:{month_key}", 86400 * 35)  # 35 days TTL
        pipe.execute()
        
        # Check thresholds
        await self._check_thresholds()
    
    async def _check_thresholds(self) -> None:
        """Check if any budget thresholds have been crossed."""
        now = datetime.utcnow()
        day_key = now.strftime("%Y-%m-%d")
        
        daily_spend = float(self.redis.get(f"budget:daily:{day_key}") or 0)
        
        for threshold in self.THRESHOLDS:
            if daily_spend >= self.daily_limit * threshold:
                alert_key = f"{day_key}:{threshold}"
                if alert_key not in self._alerted_today:
                    await self._fire_alert(
                        alert_type="threshold",
                        severity=self._severity_for_threshold(threshold),
                        scope="daily",
                        current_spend=daily_spend,
                        budget_limit=self.daily_limit,
                        percentage=threshold
                    )
                    self._alerted_today.add(alert_key)
    
    def _severity_for_threshold(self, threshold: float) -> str:
        """Determine alert severity based on threshold."""
        if threshold >= 1.0:
            return "critical"
        elif threshold >= 0.90:
            return "warning"
        elif threshold >= 0.75:
            return "info"
        return "info"
    
    async def _fire_alert(self, **kwargs) -> None:
        """Fire a budget alert to all handlers."""
        alert = BudgetAlert(
            timestamp=datetime.utcnow().isoformat(),
            **kwargs
        )
        
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                print(f"Alert handler failed: {e}")
    
    def get_daily_spend(self) -> float:
        """Get today's spend."""
        day_key = datetime.utcnow().strftime("%Y-%m-%d")
        return float(self.redis.get(f"budget:daily:{day_key}") or 0)
    
    def get_monthly_spend(self) -> float:
        """Get this month's spend."""
        month_key = datetime.utcnow().strftime("%Y-%m")
        return float(self.redis.get(f"budget:monthly:{month_key}") or 0)
    
    def get_remaining_daily_budget(self) -> float:
        """Get remaining daily budget."""
        return max(0, self.daily_limit - self.get_daily_spend())
    
    def get_projected_monthly_spend(self) -> float:
        """Project monthly spend based on current daily burn rate."""
        day_of_month = datetime.utcnow().day
        daily_spend = self.get_daily_spend()
        
        if day_of_month == 0:
            return 0
        
        avg_daily = daily_spend / day_of_month
        days_in_month = 30  # Approximation
        return avg_daily * days_in_month
    
    async def check_budget_available(self, estimated_cost: float) -> bool:
        """Check if there's budget available for a request."""
        remaining = self.get_remaining_daily_budget()
        return remaining >= estimated_cost
    
    def get_stats(self) -> Dict:
        """Get budget statistics."""
        daily = self.get_daily_spend()
        monthly = self.get_monthly_spend()
        
        return {
            "daily": {
                "spent": round(daily, 4),
                "limit": self.daily_limit,
                "remaining": round(self.daily_limit - daily, 4),
                "percentage": round(daily / self.daily_limit * 100, 2) if self.daily_limit > 0 else 0
            },
            "monthly": {
                "spent": round(monthly, 4),
                "limit": self.monthly_limit,
                "remaining": round(self.monthly_limit - monthly, 4),
                "projected": round(self.get_projected_monthly_spend(), 4)
            }
        }
