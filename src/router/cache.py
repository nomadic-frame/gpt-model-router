"""
Redis Caching Layer
"""

import json
import hashlib
from typing import Optional, Any
import redis.asyncio as redis

from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RouterCache:
    """Redis-based caching for router."""
    
    DEFAULT_TTL = 300  # 5 minutes
    
    def __init__(self):
        self.redis: redis.Redis | None = None
        self.enabled = settings.ENABLE_CACHE
    
    async def initialize(self):
        """Initialize Redis connection."""
        if not self.enabled:
            return
        
        try:
            self.redis = redis.from_url(settings.REDIS_URL, decode_responses=True)
            await self.redis.ping()
            logger.info("Redis cache connected")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}. Caching disabled.")
            self.enabled = False
            self.redis = None
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if not self.enabled or not self.redis:
            return None
        
        try:
            value = await self.redis.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
            return None
    
    async def set(
        self,
        key: str,
        value: Any,
        ttl: int = DEFAULT_TTL
    ) -> bool:
        """Set value in cache."""
        if not self.enabled or not self.redis:
            return False
        
        try:
            serialized = json.dumps(value)
            await self.redis.setex(key, ttl, serialized)
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False
    
    async def delete(self, key: str) -> bool:
        """Delete value from cache."""
        if not self.enabled or not self.redis:
            return False
        
        try:
            await self.redis.delete(key)
            return True
        except Exception as e:
            logger.warning(f"Cache delete error: {e}")
            return False
    
    async def clear(self) -> bool:
        """Clear all cache."""
        if not self.enabled or not self.redis:
            return False
        
        try:
            await self.redis.flushdb()
            logger.info("Cache cleared")
            return True
        except Exception as e:
            logger.warning(f"Cache clear error: {e}")
            return False
    
    async def close(self):
        """Close Redis connection."""
        if self.redis:
            await self.redis.close()
            logger.info("Redis connection closed")
    
    def make_key(self, prefix: str, data: dict) -> str:
        """Generate cache key from data."""
        content = json.dumps(data, sort_keys=True)
        hash_val = hashlib.md5(content.encode()).hexdigest()[:16]
        return f"{prefix}:{hash_val}"
    
    # Budget-specific cache methods
    
    async def get_budget(self, scope: str = "global") -> Optional[dict]:
        """Get cached budget data."""
        return await self.get(f"budget:{scope}")
    
    async def set_budget(self, scope: str, data: dict, ttl: int = 60) -> bool:
        """Cache budget data."""
        return await self.set(f"budget:{scope}", data, ttl)
    
    # Classification cache
    
    async def get_classification(self, request_hash: str) -> Optional[dict]:
        """Get cached classification."""
        return await self.get(f"classification:{request_hash}")
    
    async def set_classification(self, request_hash: str, data: dict, ttl: int = 600) -> bool:
        """Cache classification result."""
        return await self.set(f"classification:{request_hash}", data, ttl)
