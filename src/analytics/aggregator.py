"""Analytics aggregation."""
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import redis

from src.config import settings


class AnalyticsAggregator:
    """Aggregate routing analytics."""
    
    def __init__(self, redis_client: Optional[redis.Redis] = None):
        self.redis = redis_client or redis.from_url(settings.REDIS_URL)
    
    def record_decision(
        self,
        request_id: str,
        provider: str,
        model: str,
        complexity: str,
        confidence: float,
        cost: float,
        latency_ms: int,
        success: bool
    ) -> None:
        """Record a routing decision."""
        now = datetime.utcnow()
        hour_key = now.strftime("%Y-%m-%d-%H")
        
        pipe = self.redis.pipeline()
        
        # Provider stats
        pipe.hincrby(f"analytics:provider:{provider}:{hour_key}", "requests", 1)
        pipe.hincrbyfloat(f"analytics:provider:{provider}:{hour_key}", "cost", cost)
        pipe.hincrby(f"analytics:provider:{provider}:{hour_key}", "latency_total", latency_ms)
        if not success:
            pipe.hincrby(f"analytics:provider:{provider}:{hour_key}", "errors", 1)
        
        # Complexity stats
        pipe.hincrby(f"analytics:complexity:{complexity}:{hour_key}", "requests", 1)
        
        pipe.expire(f"analytics:provider:{provider}:{hour_key}", 86400 * 7)  # 7 days
        pipe.expire(f"analytics:complexity:{complexity}:{hour_key}", 86400 * 7)
        
        pipe.execute()
    
    def get_provider_stats(self, hours: int = 24) -> Dict:
        """Get provider statistics."""
        stats = {}
        now = datetime.utcnow()
        
        for provider in ["openai", "deepseek", "anthropic"]:
            total_requests = 0
            total_cost = 0.0
            total_latency = 0
            total_errors = 0
            
            for i in range(hours):
                hour_key = (now - timedelta(hours=i)).strftime("%Y-%m-%d-%H")
                data = self.redis.hgetall(f"analytics:provider:{provider}:{hour_key}")
                
                if data:
                    total_requests += int(data.get(b"requests", 0))
                    total_cost += float(data.get(b"cost", 0))
                    total_latency += int(data.get(b"latency_total", 0))
                    total_errors += int(data.get(b"errors", 0))
            
            if total_requests > 0:
                stats[provider] = {
                    "requests": total_requests,
                    "cost": round(total_cost, 4),
                    "avg_latency_ms": round(total_latency / total_requests, 2),
                    "error_rate": round(total_errors / total_requests * 100, 2)
                }
        
        return stats
    
    def get_savings_vs_baseline(self, baseline_provider: str = "openai", baseline_model: str = "gpt-5.4-pro") -> Dict:
        """Calculate savings vs using most expensive model always."""
        # This is a simplified calculation
        actual_cost = self.redis.get("analytics:total_cost") or 0
        # Would need actual request counts to calculate baseline
        return {
            "actual_cost": float(actual_cost),
            "baseline_estimate": None,  # TODO: Implement
            "savings_percent": None
        }
