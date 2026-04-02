"""
Provider Selection Logic
"""

import numpy as np
from typing import Tuple

from src.router.bandit import ContextualBandit
from src.providers.factory import ProviderFactory
from src.models.routing import ComplexityClass, RoutingPreference
from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ProviderSelector:
    """Selects the optimal provider and model based on task characteristics."""
    
    # Provider capabilities mapping
    PROVIDER_CAPABILITIES = {
        'openai': {
            'models': ['gpt-5.4-standard', 'gpt-5.4-thinking', 'gpt-5.4-pro'],
            'strengths': ['general', 'reasoning', 'coding', 'creative'],
            'cost_tier': 'medium',
            'quality_tier': 'high'
        },
        'deepseek': {
            'models': ['deepseek-v4', 'deepseek-v4-reasoner'],
            'strengths': ['cost_efficient', 'reasoning', 'coding'],
            'cost_tier': 'low',
            'quality_tier': 'medium'
        },
        'anthropic': {
            'models': ['claude-sonnet', 'claude-opus'],
            'strengths': ['analysis', 'long_context', 'safety'],
            'cost_tier': 'high',
            'quality_tier': 'very_high'
        }
    }
    
    # Complexity to model mapping
    COMPLEXITY_MODEL_MAP = {
        ComplexityClass.SIMPLE: {
            'openai': 'gpt-5.4-standard',
            'deepseek': 'deepseek-v4',
            'anthropic': 'claude-sonnet'
        },
        ComplexityClass.MODERATE: {
            'openai': 'gpt-5.4-thinking',
            'deepseek': 'deepseek-v4',
            'anthropic': 'claude-sonnet'
        },
        ComplexityClass.COMPLEX: {
            'openai': 'gpt-5.4-pro',
            'deepseek': 'deepseek-v4-reasoner',
            'anthropic': 'claude-opus'
        }
    }
    
    def __init__(self, bandit: ContextualBandit, provider_factory: ProviderFactory):
        self.bandit = bandit
        self.provider_factory = provider_factory
    
    async def select_provider(
        self,
        complexity: ComplexityClass,
        confidence: float,
        embedding: np.ndarray,
        preference: RoutingPreference
    ) -> Tuple[str, str]:
        """
        Select the best provider and model.
        
        Returns:
            Tuple of (provider_name, model_name)
        """
        # Build context vector for bandit
        context = self._build_context(embedding, complexity, confidence)
        
        # Use bandit to select provider
        provider = await self.bandit.select(context)
        
        # Check if provider is available
        if not self.provider_factory.is_available(provider):
            logger.warning(f"Selected provider {provider} not available, using fallback")
            provider = self._get_fallback_provider(provider)
        
        # Select model based on complexity
        model = self._select_model(provider, complexity, preference, confidence)
        
        logger.info(
            f"Selected {provider}/{model} for {complexity.value} task "
            f"(confidence={confidence:.2f}, preference={preference.value})"
        )
        
        return provider, model
    
    def _build_context(
        self,
        embedding: np.ndarray,
        complexity: ComplexityClass,
        confidence: float
    ) -> np.ndarray:
        """Build context feature vector for bandit."""
        # Use embedding (reduced) + task features
        embedding_dim = min(len(embedding), 8)
        embedding_features = embedding[:embedding_dim]
        
        # Pad if needed
        if len(embedding_features) < 8:
            embedding_features = np.pad(embedding_features, (0, 8 - len(embedding_features)))
        
        # Add task features
        complexity_map = {
            ComplexityClass.SIMPLE: [1, 0, 0],
            ComplexityClass.MODERATE: [0, 1, 0],
            ComplexityClass.COMPLEX: [0, 0, 1]
        }
        complexity_features = np.array(complexity_map[complexity])
        
        # Add confidence
        confidence_feature = np.array([confidence])
        
        # Combine
        context = np.concatenate([embedding_features, complexity_features, confidence_feature])
        
        return context
    
    def _select_model(
        self,
        provider: str,
        complexity: ComplexityClass,
        preference: RoutingPreference,
        confidence: float
    ) -> str:
        """Select appropriate model for provider based on complexity and preference."""
        
        # Get available models for complexity
        complexity_map = self.COMPLEXITY_MODEL_MAP.get(complexity, {})
        model = complexity_map.get(provider)
        
        if not model:
            # Fallback to first available model
            capabilities = self.PROVIDER_CAPABILITIES.get(provider, {})
            models = capabilities.get('models', [])
            model = models[0] if models else 'unknown'
        
        # Adjust based on preference if confidence is high
        if confidence >= 0.8:
            if preference == RoutingPreference.COST:
                # Downgrade to cheaper model if possible
                model = self._downgrade_model(provider, model)
            elif preference == RoutingPreference.QUALITY and confidence >= 0.9:
                # Upgrade to better model if needed
                model = self._upgrade_model(provider, model)
        
        return model
    
    def _downgrade_model(self, provider: str, current_model: str) -> str:
        """Get a cheaper model from the same provider."""
        downgrades = {
            'gpt-5.4-pro': 'gpt-5.4-thinking',
            'gpt-5.4-thinking': 'gpt-5.4-standard',
            'deepseek-v4-reasoner': 'deepseek-v4',
            'claude-opus': 'claude-sonnet'
        }
        return downgrades.get(current_model, current_model)
    
    def _upgrade_model(self, provider: str, current_model: str) -> str:
        """Get a better model from the same provider."""
        upgrades = {
            'gpt-5.4-standard': 'gpt-5.4-thinking',
            'gpt-5.4-thinking': 'gpt-5.4-pro',
            'deepseek-v4': 'deepseek-v4-reasoner',
            'claude-sonnet': 'claude-opus'
        }
        return upgrades.get(current_model, current_model)
    
    def _get_fallback_provider(self, primary: str) -> str:
        """Get fallback provider if primary is unavailable."""
        fallbacks = {
            'openai': 'deepseek',
            'deepseek': 'openai',
            'anthropic': 'openai'
        }
        return fallbacks.get(primary, 'openai')
