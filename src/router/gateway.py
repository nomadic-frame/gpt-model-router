"""
Main Routing Gateway - Orchestrates the entire routing pipeline
"""

import time
import uuid
from typing import Dict, Any, Optional

from src.models.requests import ChatCompletionRequest, ChatMessage
from src.models.responses import ChatCompletionResponse, ChatChoice, Usage
from src.models.routing import RoutingDecision, ComplexityClass, RoutingPreference
from src.router.selector import ProviderSelector
from src.router.cache import RouterCache
from src.providers.factory import ProviderFactory
from src.providers.base import BaseProvider
from src.classifier.embedding import EmbeddingModel
from src.classifier.predictor import TaskClassifier
from src.router.bandit import ContextualBandit
from src.budget.monitor import BudgetMonitor
from src.analytics.aggregator import AnalyticsAggregator
from src.utils.logging import get_logger
from src.config import settings

logger = get_logger(__name__)


class RouterGateway:
    """Main gateway for routing requests to optimal providers."""
    
    def __init__(
        self,
        provider_factory: ProviderFactory,
        classifier: TaskClassifier,
        bandit: ContextualBandit,
        budget_monitor: BudgetMonitor,
        analytics: AnalyticsAggregator,
        embedding_model: EmbeddingModel
    ):
        self.provider_factory = provider_factory
        self.classifier = classifier
        self.bandit = bandit
        self.budget_monitor = budget_monitor
        self.analytics = analytics
        self.embedding_model = embedding_model
        
        self.selector = ProviderSelector(bandit, provider_factory)
        self.cache = RouterCache() if settings.ENABLE_CACHE else None
        
        self._ready = False
    
    def is_ready(self) -> bool:
        """Check if gateway is ready."""
        return (
            self.classifier.is_ready() and
            self.embedding_model.is_ready() and
            self.bandit is not None
        )
    
    async def route_request(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        Main routing method - processes request and returns response.
        """
        start_time = time.time()
        decision_id = str(uuid.uuid4())
        
        try:
            # 1. Generate embedding for request
            messages_dict = [msg.model_dump() for msg in request.messages]
            embedding = self.embedding_model.embed_request(messages_dict)
            
            # 2. Classify task complexity
            complexity, confidence, rationale = self.classifier.classify(embedding, messages_dict)
            
            # 3. Determine preference
            preference = RoutingPreference(
                request.preference or settings.DEFAULT_PREFERENCE
            )
            
            # 4. Select provider
            if request.force_provider:
                provider_name = request.force_provider
                model = self._get_default_model_for_provider(provider_name)
            else:
                provider_name, model = await self.selector.select_provider(
                    complexity=complexity,
                    confidence=confidence,
                    embedding=embedding,
                    preference=preference
                )
            
            # 5. Create routing decision
            decision = RoutingDecision(
                id=decision_id,
                request_hash=self._hash_request(messages_dict),
                complexity_class=complexity,
                confidence=confidence,
                classification_rationale=rationale,
                provider=provider_name,
                model=model,
                embedding=embedding.tolist(),
                preference=preference,
                estimated_tokens=sum(len(m.content or '') // 4 for m in request.messages),
                has_code_blocks='```' in str(request.messages),
                has_questions='?' in str(request.messages)
            )
            
            # 6. Get provider instance
            provider = self.provider_factory.get_provider(provider_name)
            
            # 7. Call provider
            provider_start = time.time()
            fallback_used = False
            fallback_reason = None
            
            try:
                response = await provider.chat_completion(request, model)
            except Exception as e:
                logger.warning(f"Primary provider {provider_name} failed: {e}. Attempting fallback.")
                fallback_used = True
                fallback_reason = str(e)
                
                # Try fallback providers
                fallback_providers = self._get_fallback_providers(provider_name)
                for fallback_name in fallback_providers:
                    try:
                        fallback_provider = self.provider_factory.get_provider(fallback_name)
                        fallback_model = self._get_default_model_for_provider(fallback_name)
                        
                        # Update request with fallback model
                        request.model = fallback_model
                        response = await fallback_provider.chat_completion(request, fallback_model)
                        
                        provider_name = fallback_name
                        model = fallback_model
                        logger.info(f"Successfully fell back to {fallback_name}")
                        break
                    except Exception as fallback_error:
                        logger.warning(f"Fallback to {fallback_name} also failed: {fallback_error}")
                        continue
                else:
                    raise Exception("All providers failed")
            
            latency_ms = int((time.time() - provider_start) * 1000)
            
            # 8. Calculate cost
            cost = self._calculate_cost(provider_name, model, response.usage)
            
            # 9. Update decision with fallback info
            decision.fallback_used = fallback_used
            decision.fallback_reason = fallback_reason
            
            # 10. Log decision and outcome
            await self.analytics.log_decision(decision)
            await self.analytics.log_outcome(
                decision_id=decision_id,
                provider=provider_name,
                model=model,
                latency_ms=latency_ms,
                success=True,
                cost=cost,
                usage=response.usage
            )
            
            # 11. Update budget
            await self.budget_monitor.record_spend(cost)
            
            # 12. Update bandit with reward
            reward = self._calculate_reward(cost, latency_ms, success=True)
            await self.bandit.update(provider_name, reward)
            
            # 13. Add router metadata to response
            response.router_provider = provider_name
            response.router_model = model
            response.router_confidence = confidence
            response.router_cost = cost
            response.router_decision_id = decision_id
            
            total_latency = int((time.time() - start_time) * 1000)
            logger.info(
                f"Request routed: {provider_name}/{model}, "
                f"complexity={complexity.value}, confidence={confidence:.2f}, "
                f"cost=${cost:.4f}, latency={total_latency}ms"
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Routing error: {e}", exc_info=True)
            
            # Log failure
            await self.analytics.log_outcome(
                decision_id=decision_id,
                provider=provider_name if 'provider_name' in locals() else 'unknown',
                model=model if 'model' in locals() else 'unknown',
                latency_ms=int((time.time() - start_time) * 1000),
                success=False,
                cost=0,
                error=str(e)
            )
            
            raise
    
    async def submit_feedback(self, decision_id: str, quality_score: float) -> None:
        """Submit quality feedback for a decision."""
        await self.analytics.update_quality_score(decision_id, quality_score)
        logger.info(f"Feedback recorded for decision {decision_id}: {quality_score}")
    
    async def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down gateway...")
        if self.cache:
            await self.cache.close()
        if self.bandit:
            await self.bandit.save(settings.BANDIT_MODEL_PATH)
        logger.info("Gateway shutdown complete")
    
    def _hash_request(self, messages: list) -> str:
        """Create hash of request for deduplication."""
        import hashlib
        content = ''.join(str(m.get('content', '')) for m in messages)
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def _get_default_model_for_provider(self, provider: str) -> str:
        """Get default model for a provider."""
        defaults = {
            'openai': 'gpt-5.4-standard',
            'deepseek': 'deepseek-v4',
            'anthropic': 'claude-sonnet'
        }
        return defaults.get(provider, 'unknown')
    
    def _get_fallback_providers(self, primary: str) -> list:
        """Get ordered list of fallback providers."""
        all_providers = ['openai', 'deepseek', 'anthropic']
        return [p for p in all_providers if p != primary]
    
    def _calculate_cost(self, provider: str, model: str, usage: Usage) -> float:
        """Calculate cost in USD based on provider pricing."""
        # Pricing per 1K tokens (simplified)
        pricing = {
            'openai': {
                'gpt-5.4-standard': {'input': 0.002, 'output': 0.006},
                'gpt-5.4-thinking': {'input': 0.003, 'output': 0.009},
                'gpt-5.4-pro': {'input': 0.005, 'output': 0.015},
            },
            'deepseek': {
                'deepseek-v4': {'input': 0.001, 'output': 0.002},
                'deepseek-v4-reasoner': {'input': 0.002, 'output': 0.004},
            },
            'anthropic': {
                'claude-sonnet': {'input': 0.003, 'output': 0.015},
                'claude-opus': {'input': 0.015, 'output': 0.075},
            }
        }
        
        provider_pricing = pricing.get(provider, {})
        model_pricing = provider_pricing.get(model, {'input': 0.01, 'output': 0.03})
        
        input_cost = (usage.prompt_tokens / 1000) * model_pricing['input']
        output_cost = (usage.completion_tokens / 1000) * model_pricing['output']
        
        return input_cost + output_cost
    
    def _calculate_reward(self, cost: float, latency_ms: int, success: bool) -> float:
        """
        Calculate reward for bandit update.
        Higher is better. Based on cost efficiency and success.
        """
        if not success:
            return 0.0
        
        # Normalize cost (lower is better, invert)
        max_cost = 0.1  # $0.1 per request is expensive
        cost_score = 1.0 - min(cost / max_cost, 1.0)
        
        # Normalize latency (lower is better, invert)
        max_latency = 30000  # 30 seconds
        latency_score = 1.0 - min(latency_ms / max_latency, 1.0)
        
        # Combined reward (weighted)
        reward = (0.6 * cost_score) + (0.4 * latency_score)
        
        return max(0.0, reward)
